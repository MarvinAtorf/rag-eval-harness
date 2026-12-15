"""Tests for answer generation from stored retrieval results."""

from pathlib import Path

import pytest

from rag_eval.chunking import Chunk
from rag_eval.config import ExperimentConfig, load_config
from rag_eval.generation import generate_answers
from rag_eval.metrics import RetrievalResult
from rag_eval.storage import (
    read_generation_results,
    start_run,
    write_chunks,
    write_retrieval_results,
)
from rag_eval.testset import EvidenceSpan, QuestionType, TestItem

ROOT = Path(__file__).resolve().parents[1]
TOKENS_IN = 1000
TOKENS_OUT = 50
_ANSWERS = {
    "Frage Alpha zur Reihenfolge": "Die Module stehen zwei Meter hoch.",
    "Frage Beta ohne Antwort": "nicht im Kontext",
    "Frage Gamma mit Punkt": "Nicht im Kontext.",
    "Frage Delta in Grossbuchstaben": "NICHT IM KONTEXT!",
}


def test_prompt_lists_chunks_in_rank_order(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    config, items, run_id = _prepare(tmp_path)
    calls = _install_client(monkeypatch)
    generate_answers(config, items, variant_id=_baseline_id(config), run_id=run_id)
    assert len(calls) == len(items)
    for call in calls:
        prompt = call["prompt"]
        assert prompt.index("[1]") < prompt.index("[2]")
        assert prompt.index("beta.txt") < prompt.index("alpha.txt")
        assert prompt.index("Inhalt Beta zuerst") < prompt.index("Inhalt Alpha danach")
        assert "nicht im Kontext" in call["system"]
    prompts = [call["prompt"] for call in calls]
    assert any("Frage Beta ohne Antwort" in prompt for prompt in prompts)


def test_refusal_variants_are_stored(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    config, items, run_id = _prepare(tmp_path)
    _install_client(monkeypatch)
    variant_id = _baseline_id(config)
    results = generate_answers(config, items, variant_id=variant_id, run_id=run_id)
    by_id = {row.question_id: row for row in results}
    assert by_id["q-plain"].answer == "nicht im Kontext"
    assert by_id["q-plain"].refused is True
    assert by_id["q-period"].answer == "Nicht im Kontext."
    assert by_id["q-period"].refused is True
    assert by_id["q-shout"].answer == "NICHT IM KONTEXT!"
    assert by_id["q-shout"].refused is True
    assert by_id["q-order"].refused is False
    stored = {
        row.question_id: row.refused
        for row in read_generation_results(config.paths.results_db, run_id, variant_id)
    }
    assert stored["q-plain"] is True
    assert stored["q-period"] is True
    assert stored["q-shout"] is True
    assert stored["q-order"] is False


def test_cache_hit_bills_zero_and_keeps_true_cost(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    config, items, run_id = _prepare(tmp_path)
    calls = _install_client(monkeypatch)
    variant_id = _baseline_id(config)
    price = config.pricing[config.llm.generator.model]
    expected = (
        TOKENS_IN * price.input_per_mtok + TOKENS_OUT * price.output_per_mtok
    ) / 1_000_000
    first = generate_answers(config, items, variant_id=variant_id, run_id=run_id)
    second = generate_answers(config, items, variant_id=variant_id, run_id=run_id)
    assert len(calls) == len(items)
    for left, right in zip(first, second, strict=True):
        assert left.cached is False
        assert left.billed_usd == pytest.approx(expected)
        assert left.cost_usd == pytest.approx(expected)
        assert left.latency_ms >= 0
        assert right.cached is True
        assert right.billed_usd == 0
        assert right.cost_usd == pytest.approx(expected)
        assert right.latency_ms == pytest.approx(left.latency_ms)
        assert right.tokens_in == TOKENS_IN
        assert right.tokens_out == TOKENS_OUT
    stored = read_generation_results(config.paths.results_db, run_id, variant_id)
    assert stored
    assert all(row.billed_usd == 0 and row.cached for row in stored)
    assert all(row.cost_usd == pytest.approx(expected) for row in stored)


def test_missing_pricing_raises(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    config = _config(tmp_path).model_copy(update={"pricing": {}})
    calls = _install_client(monkeypatch)
    with pytest.raises(ValueError, match="no pricing for model claude-haiku-5-5"):
        generate_answers(
            config,
            [],
            variant_id="fixed_512__minilm__k5__off",
            run_id="unused",
        )
    assert calls == []


def _prepare(tmp_path: Path) -> tuple[ExperimentConfig, list[TestItem], str]:
    config = _config(tmp_path)
    beta = _chunk("beta-id", "beta.txt", "Inhalt Beta zuerst")
    alpha = _chunk("alpha-id", "alpha.txt", "Inhalt Alpha danach")
    write_chunks(config.paths.results_db, "fixed_512", [alpha, beta])
    items = [
        _item("q-order", "Frage Alpha zur Reihenfolge", "factual"),
        _item("q-plain", "Frage Beta ohne Antwort", "unanswerable"),
        _item("q-period", "Frage Gamma mit Punkt", "factual"),
        _item("q-shout", "Frage Delta in Grossbuchstaben", "factual"),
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


def _install_client(monkeypatch: pytest.MonkeyPatch) -> list[dict[str, str]]:
    calls: list[dict[str, str]] = []

    def fake_call(
        *,
        model: str,
        system: str,
        prompt: str,
        temperature: float,
        max_tokens: int,
    ) -> tuple[str, int, int]:
        del model, temperature, max_tokens
        calls.append({"system": system, "prompt": prompt})
        for question, answer in _ANSWERS.items():
            if question in prompt:
                return answer, TOKENS_IN, TOKENS_OUT
        message = "unexpected prompt"
        raise AssertionError(message)

    monkeypatch.setattr("rag_eval.cache._call_anthropic_text", fake_call)
    return calls
