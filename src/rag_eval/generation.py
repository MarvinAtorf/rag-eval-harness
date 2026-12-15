"""Generate answers from retrieved context."""

import json
from collections.abc import Callable

from pydantic import BaseModel, ConfigDict, Field

from rag_eval.cache import complete_text
from rag_eval.chunking import Chunk
from rag_eval.config import ExperimentConfig, ModelPrice
from rag_eval.storage import (
    read_chunks_by_ids,
    read_retrieval_results,
    write_generation_results,
)
from rag_eval.testset import TestItem

ProgressFn = Callable[[int, int], None]
_TRAILING_MARKS = ".,;:!?\"'`„“”«»‚‘’"
_MILLION = 1_000_000


class GenerationResult(BaseModel):
    """One generated answer and what that call cost."""

    model_config = ConfigDict(extra="forbid")

    run_id: str
    variant_id: str
    question_id: str
    answer: str
    refused: bool
    tokens_in: int = Field(ge=0)
    tokens_out: int = Field(ge=0)
    cost_usd: float = Field(ge=0)
    billed_usd: float = Field(ge=0)
    latency_ms: float = Field(ge=0)
    cached: bool
    faithfulness: float | None = None
    answer_relevance: float | None = None
    context_recall: float | None = None
    answer_correctness: float | None = None
    judge_reasoning: str | None = None
    judge_tokens_in: int | None = Field(default=None, ge=0)
    judge_tokens_out: int | None = Field(default=None, ge=0)
    judge_cost_usd: float | None = Field(default=None, ge=0)
    judge_billed_usd: float | None = Field(default=None, ge=0)
    judge_latency_ms: float | None = Field(default=None, ge=0)
    judge_cached: bool | None = None
    judge_config_hash: str | None = None


def generate_answers(
    config: ExperimentConfig,
    items: list[TestItem],
    *,
    variant_id: str,
    run_id: str,
    on_progress: ProgressFn | None = None,
) -> list[GenerationResult]:
    """Answer every test item from chunks already stored for this run.

    Unanswerable questions are included. ``cost_usd`` is the true token cost.
    ``billed_usd`` is zero when the completion was cached. ``latency_ms`` is the
    latency of the original API call.
    """
    _require_generator(config)
    _require_price(config.pricing, config.llm.generator.model)
    if not items:
        return []
    by_question = retrieval_by_question(config, run_id, variant_id)
    missing = [
        item.question_id for item in items if item.question_id not in by_question
    ]
    if missing:
        preview = ", ".join(missing[:5])
        raise ValueError(f"retrieval results missing for {preview}")
    results: list[GenerationResult] = []
    total = len(items)
    for index, item in enumerate(items, start=1):
        result = generate_one(
            config,
            item,
            by_question[item.question_id],
            run_id=run_id,
        )
        results.append(result)
        if on_progress is not None:
            on_progress(index, total)
    return results


def generate_one(
    config: ExperimentConfig,
    item: TestItem,
    row: dict[str, object],
    *,
    run_id: str,
) -> GenerationResult:
    """Answer one question and store the row before returning."""
    _require_generator(config)
    price = _require_price(config.pricing, config.llm.generator.model)
    result = _answer_one(config, item, row, price, run_id)
    write_generation_results(config.paths.results_db, [result])
    return result


def _answer_one(
    config: ExperimentConfig,
    item: TestItem,
    row: dict[str, object],
    price: ModelPrice,
    run_id: str,
) -> GenerationResult:
    chunk_ids = chunk_ids_from_retrieval(row, item.question_id)
    chunks = read_chunks_by_ids(config.paths.results_db, chunk_ids)
    system, prompt = generation_prompt(config, item, chunks)
    completion = complete_text(
        model=config.llm.generator.model,
        system=system,
        prompt=prompt,
        temperature=config.llm.temperature,
        max_tokens=config.generation.max_tokens,
        cache_dir=config.paths.cache_dir,
    )
    answer = completion.text.strip()
    cost_usd = _true_cost(completion.tokens_in, completion.tokens_out, price)
    return GenerationResult(
        run_id=run_id,
        variant_id=str(row["variant_id"]),
        question_id=item.question_id,
        answer=answer,
        refused=is_refusal(answer, config.testset.refusal_answer),
        tokens_in=completion.tokens_in,
        tokens_out=completion.tokens_out,
        cost_usd=cost_usd,
        billed_usd=0.0 if completion.cached else cost_usd,
        latency_ms=completion.latency_ms,
        cached=completion.cached,
    )


def chunk_ids_from_retrieval(row: dict[str, object], question_id: str) -> list[str]:
    """Return retrieved chunk ids in rank order."""
    raw_ids = row["retrieved_chunk_ids"]
    if not isinstance(raw_ids, str):
        message = f"retrieved_chunk_ids for {question_id} is not text"
        raise ValueError(message)
    parsed = json.loads(raw_ids)
    if not isinstance(parsed, list):
        message = f"retrieved_chunk_ids for {question_id} must be a list of strings"
        raise ValueError(message)
    chunk_ids = [chunk_id for chunk_id in parsed if isinstance(chunk_id, str)]
    if len(chunk_ids) != len(parsed):
        message = f"retrieved_chunk_ids for {question_id} must be a list of strings"
        raise ValueError(message)
    return chunk_ids


def generation_prompt(
    config: ExperimentConfig,
    item: TestItem,
    chunks: list[Chunk],
) -> tuple[str, str]:
    """Return the system text and user prompt for one answer."""
    system = config.generation.system_prompt.format(
        refusal_answer=config.testset.refusal_answer
    )
    prompt = config.generation.user_prompt.format(
        question=item.question,
        context=render_context(chunks, config.generation.context_block),
    )
    return system, prompt


def render_context(chunks: list[Chunk], template: str) -> str:
    """Render numbered context blocks in the given order."""
    blocks = [
        template.format(index=index, doc=chunk.doc, text=chunk.text)
        for index, chunk in enumerate(chunks, start=1)
    ]
    return "\n\n".join(blocks)


def is_refusal(answer: str, refusal_answer: str) -> bool:
    """Match a refusal after casefold, strip, and trailing punctuation or quotes."""
    return _normalize_refusal(answer) == _normalize_refusal(refusal_answer)


def _normalize_refusal(text: str) -> str:
    return text.strip().casefold().rstrip(_TRAILING_MARKS).strip()


def _true_cost(tokens_in: int, tokens_out: int, price: ModelPrice) -> float:
    return (
        tokens_in * price.input_per_mtok + tokens_out * price.output_per_mtok
    ) / _MILLION


def _require_generator(config: ExperimentConfig) -> None:
    provider = config.llm.generator.provider
    if provider != "anthropic":
        raise ValueError(f"unsupported llm provider: {provider}")


def _require_price(pricing: dict[str, ModelPrice], model: str) -> ModelPrice:
    try:
        return pricing[model]
    except KeyError as exc:
        raise ValueError(f"no pricing for model {model}") from exc


def retrieval_by_question(
    config: ExperimentConfig,
    run_id: str,
    variant_id: str,
) -> dict[str, dict[str, object]]:
    """Load stored retrieval rows for one variant, keyed by question id."""
    rows = [
        row
        for row in read_retrieval_results(config.paths.results_db, run_id)
        if row["variant_id"] == variant_id
    ]
    if not rows:
        raise ValueError(f"no retrieval results for {variant_id} in run {run_id}")
    return {str(row["question_id"]): dict(row) for row in rows}
