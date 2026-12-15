"""Tests for the LLM judge, refusal rules, and score cache."""

import json
from pathlib import Path

import pytest
from pydantic import ValidationError

from rag_eval.chunking import Chunk
from rag_eval.config import ExperimentConfig, load_config
from rag_eval.generation import GenerationResult
from rag_eval.judge import MetricJudgement, judge_answers, judge_consistency
from rag_eval.metrics import RetrievalResult
from rag_eval.storage import (
    read_generation_results,
    start_run,
    write_chunks,
    write_generation_results,
    write_retrieval_results,
)
from rag_eval.testset import EvidenceSpan, QuestionType, TestItem

ROOT = Path(__file__).resolve().parents[1]
TOKENS_IN = 1000
TOKENS_OUT = 50
_REASONS = {
    "faithfulness": "faith-keep",
    "answer_relevance": "rel-keep",
    "context_recall": "recall-keep",
    "answer_correctness": "corr-keep",
}


def test_score_is_discrete_and_reasoning_comes_first() -> None:
    schema = MetricJudgement.model_json_schema()
    assert list(schema["properties"]) == ["reasoning", "score"]
    assert schema["properties"]["score"]["enum"] == [0, 0.5, 1]
    assert MetricJudgement(reasoning="passt", score=0).score == 0
    assert MetricJudgement(reasoning="passt", score=0.5).score == 0.5
    assert MetricJudgement(reasoning="passt", score=1).score == 1
    for bad in (-0.1, 0.25, 1.5, 2):
        with pytest.raises(ValidationError):
            MetricJudgement(reasoning="passt", score=bad)


def test_refusal_rules_override_the_judge(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    config, items, run_id = _prepare(tmp_path)
    calls = _install(monkeypatch, None)
    variant_id = _baseline_id(config)
    results = judge_answers(config, items, variant_id=variant_id, run_id=run_id)
    by_id = {row.question_id: row for row in results}
    assert [call["model"] for call in calls] == [config.llm.judge.model] * 3
    assert all(call["temperature"] == 0 for call in calls)
    assert all(call["thinking"] == "between_tools" for call in calls)
    assert all(call["max_tokens"] == config.judge.max_tokens for call in calls)
    assert all(call["system"] == config.judge.system_prompt for call in calls)
    prompts = [str(call["prompt"]) for call in calls]
    assert all("Frage korrekt abgelehnt" not in prompt for prompt in prompts)
    answered = next(prompt for prompt in prompts if "Frage beantwortet" in prompt)
    assert "Ground-Truth-Antwort:\nja" in answered
    assert "Die Module stehen zwei Meter hoch." in answered
    assert answered.index("[1]") < answered.index("[2]")
    assert answered.index("Inhalt Beta zuerst") < answered.index("Inhalt Alpha danach")

    kept = _reasons(by_id["q-ans-ok"])
    assert kept == _REASONS
    assert by_id["q-ans-ok"].faithfulness == 0.5
    assert by_id["q-ans-ok"].answer_relevance == 0.5
    assert by_id["q-ans-ok"].context_recall == 0.5
    assert by_id["q-ans-ok"].answer_correctness == 0.5

    refused = _reasons(by_id["q-ans-ref"])
    assert by_id["q-ans-ref"].faithfulness == 1
    assert by_id["q-ans-ref"].answer_relevance == 0
    assert by_id["q-ans-ref"].context_recall == 0.5
    assert by_id["q-ans-ref"].answer_correctness == 0
    assert refused["faithfulness"] != "faith-keep"
    assert refused["answer_relevance"] != "rel-keep"
    assert refused["context_recall"] == "recall-keep"
    assert refused["answer_correctness"] != "corr-keep"

    invented = _reasons(by_id["q-un-ans"])
    assert by_id["q-un-ans"].faithfulness == 0.5
    assert by_id["q-un-ans"].answer_relevance == 0
    assert by_id["q-un-ans"].context_recall == 0.5
    assert by_id["q-un-ans"].answer_correctness == 0
    assert invented["faithfulness"] == "faith-keep"
    assert invented["context_recall"] == "recall-keep"
    assert invented["answer_relevance"] != "rel-keep"
    assert invented["answer_correctness"] != "corr-keep"

    correct = _reasons(by_id["q-un-ref"])
    assert by_id["q-un-ref"].faithfulness == 1
    assert by_id["q-un-ref"].answer_relevance == 1
    assert by_id["q-un-ref"].context_recall == 1
    assert by_id["q-un-ref"].answer_correctness == 1
    assert by_id["q-un-ref"].judge_tokens_in == 0
    assert by_id["q-un-ref"].judge_billed_usd == 0
    assert set(correct.values()) == {"Unbeantwortbare Frage wurde korrekt abgelehnt."}

    stored = {
        row.question_id: row
        for row in read_generation_results(config.paths.results_db, run_id, variant_id)
    }
    assert stored["q-un-ref"].answer_correctness == 1
    assert stored["q-ans-ref"].answer_relevance == 0
    assert stored["q-ans-ok"].faithfulness == 0.5


def test_cache_hit_bills_zero_and_keeps_true_cost(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    config, items, run_id = _prepare(tmp_path)
    calls = _install(monkeypatch, None)
    variant_id = _baseline_id(config)
    price = config.pricing[config.llm.judge.model]
    expected = (
        TOKENS_IN * price.input_per_mtok + TOKENS_OUT * price.output_per_mtok
    ) / 1_000_000
    first = judge_answers(config, items, variant_id=variant_id, run_id=run_id)
    second = judge_answers(config, items, variant_id=variant_id, run_id=run_id)
    assert len(calls) == 3
    for left, right in zip(first, second, strict=True):
        assert right.judge_cost_usd == pytest.approx(left.judge_cost_usd)
        assert right.judge_latency_ms == pytest.approx(left.judge_latency_ms)
        assert right.faithfulness == left.faithfulness
        if left.question_id == "q-un-ref":
            assert left.judge_cached is False
            assert right.judge_cached is False
            assert left.judge_billed_usd == 0
            assert right.judge_billed_usd == 0
            continue
        assert left.judge_cached is False
        assert left.judge_billed_usd == pytest.approx(expected)
        assert left.judge_cost_usd == pytest.approx(expected)
        assert right.judge_cached is True
        assert right.judge_billed_usd == 0
        assert right.judge_tokens_in == TOKENS_IN
        assert right.judge_tokens_out == TOKENS_OUT
    stored = read_generation_results(config.paths.results_db, run_id, variant_id)
    called = [row for row in stored if row.question_id != "q-un-ref"]
    assert called
    assert all(row.judge_billed_usd == 0 and row.judge_cached for row in called)
    assert all(row.judge_cost_usd == pytest.approx(expected) for row in called)


def test_consistency_bypasses_the_production_cache(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    config, items, run_id = _prepare(tmp_path, answered_and_correct_refusal=True)
    levels = [0.5, 0, 0.5, 1, 0, 0.5, 1]
    calls = _install(monkeypatch, levels)
    variant_id = _baseline_id(config)
    judge_answers(config, items, variant_id=variant_id, run_id=run_id)
    assert len(calls) == 1
    spread = judge_consistency(
        config,
        items,
        variant_id=variant_id,
        run_id=run_id,
        sample_size=10,
    )
    assert len(calls) == 7
    assert spread.judged == 2
    assert spread.repeats == 3
    assert spread.faithfulness == 1
    assert spread.answer_relevance == 1
    assert spread.context_recall == 1
    assert spread.answer_correctness == 1
    again = judge_consistency(
        config,
        items,
        variant_id=variant_id,
        run_id=run_id,
        sample_size=10,
    )
    assert len(calls) == 7
    assert again.billed_usd == 0
    assert again.faithfulness == 1
    stored = {
        row.question_id: row
        for row in read_generation_results(config.paths.results_db, run_id, variant_id)
    }
    assert stored["q-ok"].faithfulness == 0.5
    assert stored["q-skip"].faithfulness == 1
    assert stored["q-skip"].judge_cost_usd == 0


def test_missing_pricing_raises(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    config = _config(tmp_path).model_copy(update={"pricing": {}})
    calls = _install(monkeypatch, None)
    with pytest.raises(ValueError, match="no pricing for model claude-sonnet-5-5"):
        judge_answers(
            config,
            [],
            variant_id="fixed_512__minilm__k5__off",
            run_id="unused",
        )
    assert calls == []


def test_missing_generation_raises(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    config = _config(tmp_path)
    _install(monkeypatch, None)
    with pytest.raises(ValueError, match="no generation results"):
        judge_answers(
            config,
            [],
            variant_id=_baseline_id(config),
            run_id="missing",
        )


def _reasons(row: object) -> dict[str, str]:
    raw = getattr(row, "judge_reasoning")
    parsed = json.loads(raw)
    assert isinstance(parsed, dict)
    return {str(key): str(value) for key, value in parsed.items()}


def _prepare(
    tmp_path: Path,
    *,
    answered_and_correct_refusal: bool = False,
) -> tuple[ExperimentConfig, list[TestItem], str]:
    config = _config(tmp_path)
    beta = _chunk("beta-id", "beta.txt", "Inhalt Beta zuerst")
    alpha = _chunk("alpha-id", "alpha.txt", "Inhalt Alpha danach")
    write_chunks(config.paths.results_db, "fixed_512", [alpha, beta])
    if answered_and_correct_refusal:
        specs = [
            ("q-ok", "Frage beantwortet", "factual", False, "Die Module stehen."),
            (
                "q-skip",
                "Frage korrekt abgelehnt",
                "unanswerable",
                True,
                "nicht im Kontext",
            ),
        ]
    else:
        specs = [
            (
                "q-ans-ok",
                "Frage beantwortet",
                "factual",
                False,
                "Die Module stehen zwei Meter hoch.",
            ),
            ("q-ans-ref", "Frage abgelehnt", "factual", True, "nicht im Kontext"),
            ("q-un-ans", "Frage ohne Beleg", "unanswerable", False, "eine Zahl"),
            (
                "q-un-ref",
                "Frage korrekt abgelehnt",
                "unanswerable",
                True,
                "nicht im Kontext",
            ),
        ]
    items = [
        _item(question_id, question, question_type)
        for question_id, question, question_type, _refused, _answer in specs
    ]
    variant_id = _baseline_id(config)
    rows = [
        RetrievalResult(
            variant_id=variant_id,
            question_id=item.question_id,
            retrieved_chunk_ids=[beta.chunk_id, alpha.chunk_id],
            scores=[0.2, 0.9],
            hit=None,
            rank_of_hit=None,
            evidence_recall=None,
            latency_ms=1.0,
            retrieval_latency_ms=1.0,
            rerank_latency_ms=0.0,
            context_chars=len(beta.text) + len(alpha.text),
        )
        for item in items
    ]
    run_id = start_run(config.paths.results_db, "hash", "retrieval")
    write_retrieval_results(config.paths.results_db, run_id, rows)
    write_generation_results(
        config.paths.results_db,
        [
            GenerationResult(
                run_id=run_id,
                variant_id=variant_id,
                question_id=question_id,
                answer=answer,
                refused=refused,
                tokens_in=10,
                tokens_out=5,
                cost_usd=0.01,
                billed_usd=0.01,
                latency_ms=4.0,
                cached=False,
            )
            for question_id, _question, _question_type, refused, answer in specs
        ],
    )
    return config, items, run_id


def _config(tmp_path: Path) -> ExperimentConfig:
    config = load_config(ROOT / "configs" / "experiment.yaml")
    paths = config.paths.model_copy(
        update={
            "results_db": tmp_path / "results.db",
            "cache_dir": tmp_path / "cache",
        }
    )
    return config.model_copy(update={"paths": paths})


def _baseline_id(config: ExperimentConfig) -> str:
    return next(
        variant.variant_id for variant in config.variants if variant.is_baseline
    )


def _chunk(chunk_id: str, doc: str, text: str) -> Chunk:
    return Chunk(
        index_id="fixed_512",
        chunk_id=chunk_id,
        doc=doc,
        start_char=0,
        end_char=len(text),
        text=text,
    )


def _item(question_id: str, question: str, question_type: QuestionType) -> TestItem:
    spans = [] if question_type == "unanswerable" else [EvidenceSpan(start=0, end=4)]
    ground_truth = "nicht im Kontext" if question_type == "unanswerable" else "ja"
    return TestItem(
        question_id=question_id,
        question=question,
        ground_truth_answer=ground_truth,
        source_doc="doc.txt",
        source_passage="text",
        passage_start=0,
        passage_end=4,
        question_type=question_type,
        evidence_spans=spans,
    )


def _install(
    monkeypatch: pytest.MonkeyPatch,
    levels: list[float] | None,
) -> list[dict[str, object]]:
    calls: list[dict[str, object]] = []

    def fake_call(
        *,
        model: str,
        system: str,
        prompt: str,
        temperature: float,
        max_tokens: int,
        output_type: type[MetricJudgement],
        thinking: str,
    ) -> tuple[object, int, int]:
        level = 0.5 if levels is None else levels[len(calls)]
        calls.append(
            {
                "model": model,
                "system": system,
                "prompt": prompt,
                "temperature": temperature,
                "max_tokens": max_tokens,
                "thinking": thinking,
            }
        )
        return _scores(output_type, level), TOKENS_IN, TOKENS_OUT

    monkeypatch.setattr("rag_eval.cache._call_anthropic", fake_call)
    return calls


def _scores(output_type: type[MetricJudgement], level: float) -> object:
    return output_type(
        faithfulness=MetricJudgement(reasoning="faith-keep", score=level),
        answer_relevance=MetricJudgement(reasoning="rel-keep", score=level),
        context_recall=MetricJudgement(reasoning="recall-keep", score=level),
        answer_correctness=MetricJudgement(reasoning="corr-keep", score=level),
    )
