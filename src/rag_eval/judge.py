"""Score answers with an LLM judge."""

import hashlib
import json
from collections.abc import Callable
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field

from rag_eval.cache import complete_structured
from rag_eval.chunking import Chunk
from rag_eval.config import ExperimentConfig, ModelPrice
from rag_eval.generation import (
    GenerationResult,
    chunk_ids_from_retrieval,
    render_context,
    retrieval_by_question,
)
from rag_eval.storage import (
    read_chunks_by_ids,
    read_generation_results,
    write_judge_results,
)
from rag_eval.testset import QuestionType, TestItem

ProgressFn = Callable[[int, int], None]
Score = Literal[0, 0.5, 1]
_MILLION = 1_000_000
_CORRECT_REFUSAL = "Unbeantwortbare Frage wurde korrekt abgelehnt."
_UNANSWERABLE_RELEVANCE = (
    "Die Frage ist unbeantwortbar, die Antwort hätte ablehnen müssen."
)
_UNANSWERABLE_CORRECTNESS = (
    "Die Antwort stimmt nicht mit der Ablehnung in der Ground Truth überein."
)
_ANSWERABLE_FAITHFULNESS = "Eine Ablehnung enthält keine unbelegten Aussagen."
_ANSWERABLE_RELEVANCE = "Die Frage ist beantwortbar, die Antwort hat sie abgelehnt."
_ANSWERABLE_CORRECTNESS = (
    "Die Ablehnung stimmt nicht mit der Ground-Truth-Antwort überein."
)


class MetricJudgement(BaseModel):
    """One metric: the reason first, then a discrete score."""

    model_config = ConfigDict(extra="forbid")

    reasoning: str = Field(min_length=1)
    score: Score


class JudgeScores(BaseModel):
    """Four scores for one generated answer."""

    model_config = ConfigDict(extra="forbid")

    faithfulness: MetricJudgement
    answer_relevance: MetricJudgement
    context_recall: MetricJudgement
    answer_correctness: MetricJudgement


class JudgeResult(BaseModel):
    """Judge scores and the cost of scoring one answer."""

    model_config = ConfigDict(extra="forbid")

    run_id: str
    variant_id: str
    question_id: str
    faithfulness: Score
    answer_relevance: Score
    context_recall: Score
    answer_correctness: Score
    judge_reasoning: str = Field(min_length=1)
    judge_tokens_in: int = Field(ge=0)
    judge_tokens_out: int = Field(ge=0)
    judge_cost_usd: float = Field(ge=0)
    judge_billed_usd: float = Field(ge=0)
    judge_latency_ms: float = Field(ge=0)
    judge_cached: bool


class ScoreSpread(BaseModel):
    """Largest max-minus-min gap across repeated judgements."""

    model_config = ConfigDict(extra="forbid")

    judged: int = Field(ge=1)
    repeats: int = Field(ge=1)
    faithfulness: float = Field(ge=0, le=1)
    answer_relevance: float = Field(ge=0, le=1)
    context_recall: float = Field(ge=0, le=1)
    answer_correctness: float = Field(ge=0, le=1)
    cost_usd: float = Field(ge=0)
    billed_usd: float = Field(ge=0)


class _MeasuredScores(BaseModel):
    """Raw or ruled scores plus the usage of the call that produced them."""

    model_config = ConfigDict(extra="forbid")

    scores: JudgeScores
    tokens_in: int = Field(ge=0)
    tokens_out: int = Field(ge=0)
    cost_usd: float = Field(ge=0)
    billed_usd: float = Field(ge=0)
    latency_ms: float = Field(ge=0)
    cached: bool


def judge_answers(
    config: ExperimentConfig,
    items: list[TestItem],
    *,
    variant_id: str,
    run_id: str,
    on_progress: ProgressFn | None = None,
) -> list[JudgeResult]:
    """Score every stored answer for one variant.

    ``cost_usd`` is the true token cost. ``billed_usd`` is zero when the
    completion was cached. A correct refusal of an unanswerable question is
    scored in code and does not call the judge.
    """
    rows, by_item, by_retrieval, _price = _prepare(config, items, variant_id, run_id)
    results: list[JudgeResult] = []
    total = len(rows)
    for index, row in enumerate(rows, start=1):
        result = judge_one(
            config,
            by_item[row.question_id],
            row,
            by_retrieval[row.question_id],
        )
        results.append(result)
        if on_progress is not None:
            on_progress(index, total)
    return results


def judge_consistency(
    config: ExperimentConfig,
    items: list[TestItem],
    *,
    variant_id: str,
    run_id: str,
    sample_size: int,
    on_progress: ProgressFn | None = None,
) -> ScoreSpread:
    """Judge the first answers several times and return the max score spread.

    Each repeat uses its own cache key, so the calls do not reuse the stored
    production judgement. Scores are the raw judge output, before refusal rules.
    Nothing is written to the database.
    """
    if sample_size < 1:
        raise ValueError("sample size must be >= 1")
    rows, by_item, by_retrieval, price = _prepare(config, items, variant_id, run_id)
    sample = rows[:sample_size]
    repeats = config.judge.consistency_repeats
    groups: list[list[JudgeScores]] = []
    cost_usd = 0.0
    billed_usd = 0.0
    total = len(sample) * repeats
    done = 0
    for row in sample:
        samples: list[JudgeScores] = []
        item = by_item[row.question_id]
        retrieval_row = by_retrieval[row.question_id]
        for repetition in range(repeats):
            measured = _measure(
                config,
                item,
                row,
                retrieval_row,
                price,
                repetition=repetition,
                apply_rules=False,
            )
            samples.append(measured.scores)
            cost_usd += measured.cost_usd
            billed_usd += measured.billed_usd
            done += 1
            if on_progress is not None:
                on_progress(done, total)
        groups.append(samples)
    return ScoreSpread(
        judged=len(sample),
        repeats=repeats,
        faithfulness=_max_spread(groups, "faithfulness"),
        answer_relevance=_max_spread(groups, "answer_relevance"),
        context_recall=_max_spread(groups, "context_recall"),
        answer_correctness=_max_spread(groups, "answer_correctness"),
        cost_usd=cost_usd,
        billed_usd=billed_usd,
    )


def judge_config_hash(config: ExperimentConfig) -> str:
    """Hash the settings that change a stored judgement."""
    payload = {
        "model": config.llm.judge.model,
        "temperature": config.llm.temperature,
        "max_tokens": config.judge.max_tokens,
        "thinking": config.judge.thinking,
        "system_prompt": config.judge.system_prompt,
        "user_prompt": config.judge.user_prompt,
        "context_block": config.generation.context_block,
        "refusal_answer": config.testset.refusal_answer,
    }
    raw = json.dumps(payload, sort_keys=True, ensure_ascii=False)
    return hashlib.sha256(raw.encode()).hexdigest()


def judge_prompt(
    config: ExperimentConfig,
    item: TestItem,
    answer: str,
    chunks: list[Chunk],
) -> tuple[str, str]:
    """Return the system text and user prompt for one judgement."""
    prompt = config.judge.user_prompt.format(
        question=item.question,
        ground_truth=item.ground_truth_answer,
        context=render_context(chunks, config.generation.context_block),
        answer=answer,
    )
    return config.judge.system_prompt, prompt


def judge_one(
    config: ExperimentConfig,
    item: TestItem,
    generation: GenerationResult,
    retrieval_row: dict[str, object],
) -> JudgeResult:
    """Score one stored answer and write the scores with the current config hash."""
    _require_judge(config)
    price = _require_price(config.pricing, config.llm.judge.model)
    measured = _measure(
        config,
        item,
        generation,
        retrieval_row,
        price,
        repetition=None,
        apply_rules=True,
    )
    result = _result(generation, measured)
    write_judge_results(
        config.paths.results_db,
        [result],
        judge_config_hash=judge_config_hash(config),
    )
    return result


def _prepare(
    config: ExperimentConfig,
    items: list[TestItem],
    variant_id: str,
    run_id: str,
) -> tuple[
    list[GenerationResult],
    dict[str, TestItem],
    dict[str, dict[str, object]],
    ModelPrice,
]:
    _require_judge(config)
    price = _require_price(config.pricing, config.llm.judge.model)
    rows = read_generation_results(config.paths.results_db, run_id, variant_id)
    if not rows:
        raise ValueError(f"no generation results for {variant_id} in run {run_id}")
    by_item = _items_by_id(rows, items)
    by_retrieval = retrieval_by_question(config, run_id, variant_id)
    missing = [row.question_id for row in rows if row.question_id not in by_retrieval]
    if missing:
        preview = ", ".join(missing[:5])
        raise ValueError(f"retrieval results missing for {preview}")
    return rows, by_item, by_retrieval, price


def _measure(
    config: ExperimentConfig,
    item: TestItem,
    generation: GenerationResult,
    retrieval_row: dict[str, object],
    price: ModelPrice,
    *,
    repetition: int | None,
    apply_rules: bool,
) -> _MeasuredScores:
    correct_refusal = item.question_type == "unanswerable" and generation.refused
    if apply_rules and correct_refusal:
        scores = _apply_rules(
            None,
            question_type=item.question_type,
            refused=True,
        )
        return _MeasuredScores(
            scores=scores,
            tokens_in=0,
            tokens_out=0,
            cost_usd=0.0,
            billed_usd=0.0,
            latency_ms=0.0,
            cached=False,
        )
    chunk_ids = chunk_ids_from_retrieval(retrieval_row, item.question_id)
    chunks = read_chunks_by_ids(config.paths.results_db, chunk_ids)
    system, prompt = judge_prompt(config, item, generation.answer, chunks)
    completion = complete_structured(
        model=config.llm.judge.model,
        system=system,
        prompt=prompt,
        temperature=config.llm.temperature,
        max_tokens=config.judge.max_tokens,
        output_type=JudgeScores,
        cache_dir=config.paths.cache_dir,
        repetition=repetition,
        thinking=config.judge.thinking,
    )
    scores = completion.output
    if apply_rules:
        scores = _apply_rules(
            scores,
            question_type=item.question_type,
            refused=generation.refused,
        )
    cost_usd = _true_cost(completion.tokens_in, completion.tokens_out, price)
    return _MeasuredScores(
        scores=scores,
        tokens_in=completion.tokens_in,
        tokens_out=completion.tokens_out,
        cost_usd=cost_usd,
        billed_usd=0.0 if completion.cached else cost_usd,
        latency_ms=completion.latency_ms,
        cached=completion.cached,
    )


def _apply_rules(
    scores: JudgeScores | None,
    *,
    question_type: QuestionType,
    refused: bool,
) -> JudgeScores:
    """Override the metrics a refusal rule decides, and keep the rest."""
    if question_type == "unanswerable" and refused:
        return _uniform(1, _CORRECT_REFUSAL)
    if scores is None:
        message = "judge scores are required unless the answer is a correct refusal"
        raise ValueError(message)
    if question_type == "unanswerable":
        return scores.model_copy(
            update={
                "answer_relevance": _judgement(0, _UNANSWERABLE_RELEVANCE),
                "answer_correctness": _judgement(0, _UNANSWERABLE_CORRECTNESS),
            }
        )
    if refused:
        return scores.model_copy(
            update={
                "faithfulness": _judgement(1, _ANSWERABLE_FAITHFULNESS),
                "answer_relevance": _judgement(0, _ANSWERABLE_RELEVANCE),
                "answer_correctness": _judgement(0, _ANSWERABLE_CORRECTNESS),
            }
        )
    return scores


def _uniform(score: Score, reasoning: str) -> JudgeScores:
    return JudgeScores(
        faithfulness=_judgement(score, reasoning),
        answer_relevance=_judgement(score, reasoning),
        context_recall=_judgement(score, reasoning),
        answer_correctness=_judgement(score, reasoning),
    )


def _judgement(score: Score, reasoning: str) -> MetricJudgement:
    return MetricJudgement(reasoning=reasoning, score=score)


def _result(generation: GenerationResult, measured: _MeasuredScores) -> JudgeResult:
    scores = measured.scores
    return JudgeResult(
        run_id=generation.run_id,
        variant_id=generation.variant_id,
        question_id=generation.question_id,
        faithfulness=scores.faithfulness.score,
        answer_relevance=scores.answer_relevance.score,
        context_recall=scores.context_recall.score,
        answer_correctness=scores.answer_correctness.score,
        judge_reasoning=_reasoning_json(scores),
        judge_tokens_in=measured.tokens_in,
        judge_tokens_out=measured.tokens_out,
        judge_cost_usd=measured.cost_usd,
        judge_billed_usd=measured.billed_usd,
        judge_latency_ms=measured.latency_ms,
        judge_cached=measured.cached,
    )


def _reasoning_json(scores: JudgeScores) -> str:
    payload = {
        "faithfulness": scores.faithfulness.reasoning,
        "answer_relevance": scores.answer_relevance.reasoning,
        "context_recall": scores.context_recall.reasoning,
        "answer_correctness": scores.answer_correctness.reasoning,
    }
    return json.dumps(payload, ensure_ascii=False)


def _max_spread(groups: list[list[JudgeScores]], metric: str) -> float:
    spreads = []
    for samples in groups:
        values = [float(getattr(sample, metric).score) for sample in samples]
        spreads.append(max(values) - min(values))
    return max(spreads)


def _items_by_id(
    rows: list[GenerationResult],
    items: list[TestItem],
) -> dict[str, TestItem]:
    by_id = {item.question_id: item for item in items}
    missing = [row.question_id for row in rows if row.question_id not in by_id]
    if missing:
        preview = ", ".join(missing[:5])
        raise ValueError(f"testset items missing for {preview}")
    return by_id


def _true_cost(tokens_in: int, tokens_out: int, price: ModelPrice) -> float:
    return (
        tokens_in * price.input_per_mtok + tokens_out * price.output_per_mtok
    ) / _MILLION


def _require_judge(config: ExperimentConfig) -> None:
    provider = config.llm.judge.provider
    if provider != "anthropic":
        raise ValueError(f"unsupported llm provider: {provider}")


def _require_price(pricing: dict[str, ModelPrice], model: str) -> ModelPrice:
    try:
        return pricing[model]
    except KeyError as exc:
        raise ValueError(f"no pricing for model {model}") from exc
