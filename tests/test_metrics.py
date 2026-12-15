"""Tests for retrieval hit, MRR, and evidence recall."""

from rag_eval.config import Variant
from rag_eval.metrics import (
    RetrievalResult,
    ScoredChunk,
    VariantSummary,
    evidence_recall_for,
    rank_of_hit,
    select_top_variants,
    summarize,
)
from rag_eval.testset import EvidenceSpan, QuestionType
from rag_eval.testset import TestItem as Item


def _item(
    question_id: str,
    question_type: QuestionType,
    spans: list[tuple[int, int]],
    doc: str = "a.txt",
) -> Item:
    return Item(
        question_id=question_id,
        question="Weshalb qualmt der Kessel gerade am Montagmorgen?",
        ground_truth_answer="nicht im Kontext"
        if question_type == "unanswerable"
        else "alpha",
        source_doc=doc,
        source_passage="x" * 40,
        passage_start=0,
        passage_end=40,
        question_type=question_type,
        evidence_spans=[EvidenceSpan(start=start, end=end) for start, end in spans],
    )


def _chunk(
    start: int,
    end: int,
    *,
    doc: str = "a.txt",
    chunk_id: str = "c",
) -> ScoredChunk:
    return ScoredChunk(
        chunk_id=chunk_id,
        doc=doc,
        start_char=start,
        end_char=end,
        text="y" * (end - start),
        score=0.2,
    )


def test_coverage_threshold_and_document_must_match() -> None:
    item = _item("q001", "factual", [(0, 10)])
    assert rank_of_hit([_chunk(0, 5)], item, 0.5) == 1
    assert rank_of_hit([_chunk(0, 4)], item, 0.5) is None
    assert rank_of_hit([_chunk(0, 10, doc="other.txt")], item, 0.5) is None


def test_mrr_uses_the_first_hit() -> None:
    item = _item("q001", "factual", [(0, 10)])
    chunks = [_chunk(0, 4, chunk_id="miss"), _chunk(0, 10, chunk_id="hit")]
    assert rank_of_hit(chunks, item, 0.5) == 2
    variant = Variant(
        variant_id="fixed__minilm__k5__off",
        chunking="fixed",
        embedding="minilm",
        top_k=5,
        reranker=False,
        is_baseline=True,
    )
    result = RetrievalResult(
        variant_id=variant.variant_id,
        question_id=item.question_id,
        retrieved_chunk_ids=["miss", "hit"],
        scores=[0.2, 0.1],
        hit=True,
        rank_of_hit=2,
        evidence_recall=None,
        latency_ms=4,
        retrieval_latency_ms=4,
        rerank_latency_ms=0,
        context_chars=14,
    )
    summary = summarize([result], [item], [variant])[0]
    assert summary.hit_rate == 1
    assert summary.mrr == 0.5


def test_evidence_recall_counts_each_span_once() -> None:
    item = _item("q002", "multi_hop", [(0, 10), (20, 30)])
    one_span = [_chunk(0, 10, chunk_id="a"), _chunk(0, 10, chunk_id="b")]
    both = [_chunk(0, 30, chunk_id="wide")]
    assert evidence_recall_for(one_span, item, 0.5) == 0.5
    assert evidence_recall_for(both, item, 0.5) == 1


def test_unanswerable_rows_are_excluded_from_means() -> None:
    factual = _item("q001", "factual", [(0, 10)])
    unanswered = _item("q009", "unanswerable", [])
    variant = Variant(
        variant_id="fixed__minilm__k5__off",
        chunking="fixed",
        embedding="minilm",
        top_k=5,
        reranker=False,
        is_baseline=False,
    )
    scored = RetrievalResult(
        variant_id=variant.variant_id,
        question_id=factual.question_id,
        retrieved_chunk_ids=["c"],
        scores=[0.2],
        hit=False,
        rank_of_hit=None,
        evidence_recall=None,
        latency_ms=10,
        retrieval_latency_ms=10,
        rerank_latency_ms=0,
        context_chars=8,
    )
    ignored = RetrievalResult(
        variant_id=variant.variant_id,
        question_id=unanswered.question_id,
        retrieved_chunk_ids=["c"],
        scores=[0.2],
        hit=None,
        rank_of_hit=None,
        evidence_recall=None,
        latency_ms=1000,
        retrieval_latency_ms=1000,
        rerank_latency_ms=0,
        context_chars=500,
    )
    summary = summarize([scored, ignored], [factual, unanswered], [variant])[0]
    assert summary.hit_rate == 0
    assert summary.mrr == 0
    assert summary.mean_latency_ms == 10
    assert summary.mean_context_chars == 8
    assert summary.evidence_recall == 0


def test_select_top_variants_keeps_the_best_per_k() -> None:
    def summary(variant_id: str, top_k: int, hit_rate: float) -> VariantSummary:
        return VariantSummary(
            variant_id=variant_id,
            top_k=top_k,
            is_baseline=False,
            hit_rate=hit_rate,
            mrr=0,
            evidence_recall=0,
            mean_latency_ms=0,
            mean_context_chars=0,
        )

    scores = [summary(f"k3-{index}", 3, index / 10) for index in range(6)]
    scores.extend(summary(f"k5-{index}", 5, 1 - index / 10) for index in range(3))
    chosen = select_top_variants(scores, n_per_k=4)
    k3 = [item.variant_id for item in chosen if item.top_k == 3]
    k5 = [item.variant_id for item in chosen if item.top_k == 5]
    assert k3 == ["k3-5", "k3-4", "k3-3", "k3-2"]
    assert k5 == ["k5-0", "k5-1", "k5-2"]
