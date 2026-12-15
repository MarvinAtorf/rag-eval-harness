"""Compute retrieval metrics."""

from pydantic import BaseModel, ConfigDict, Field

from rag_eval.config import Variant
from rag_eval.testset import EvidenceSpan, TestItem


class ScoredChunk(BaseModel):
    """One retrieved chunk and the score that placed it."""

    model_config = ConfigDict(extra="forbid")

    chunk_id: str
    doc: str
    start_char: int = Field(ge=0)
    end_char: int = Field(ge=0)
    text: str
    score: float


class RetrievalResult(BaseModel):
    """One question scored against one variant's top-k list."""

    model_config = ConfigDict(extra="forbid")

    variant_id: str
    question_id: str
    retrieved_chunk_ids: list[str]
    scores: list[float]
    hit: bool | None
    rank_of_hit: int | None
    evidence_recall: float | None
    latency_ms: float = Field(ge=0)
    retrieval_latency_ms: float = Field(ge=0)
    rerank_latency_ms: float = Field(ge=0)
    context_chars: int = Field(ge=0)


class VariantSummary(BaseModel):
    """Mean retrieval metrics for one variant, excluding unanswerable items."""

    model_config = ConfigDict(extra="forbid")

    variant_id: str
    top_k: int = Field(ge=1)
    is_baseline: bool
    hit_rate: float
    mrr: float
    evidence_recall: float
    mean_latency_ms: float
    mean_context_chars: float


def span_coverage(
    chunk_start: int,
    chunk_end: int,
    span_start: int,
    span_end: int,
) -> float:
    """Return the share of a span that a chunk covers."""
    length = span_end - span_start
    if length <= 0:
        return 0.0
    overlap = max(0, min(chunk_end, span_end) - max(chunk_start, span_start))
    return overlap / length


def chunk_covers(
    chunk: ScoredChunk,
    span: EvidenceSpan,
    threshold: float,
    doc: str,
) -> bool:
    """Return whether ``chunk`` covers at least ``threshold`` of ``span``."""
    if chunk.doc != doc:
        return False
    return span_coverage(chunk.start_char, chunk.end_char, span.start, span.end) >= (
        threshold
    )


def rank_of_hit(
    chunks: list[ScoredChunk],
    item: TestItem,
    threshold: float,
) -> int | None:
    """Return the 1-based rank of the first chunk that covers an evidence span."""
    if item.question_type == "unanswerable":
        return None
    for rank, chunk in enumerate(chunks, start=1):
        if any(
            chunk_covers(chunk, span, threshold, item.source_doc)
            for span in item.evidence_spans
        ):
            return rank
    return None


def evidence_recall_for(
    chunks: list[ScoredChunk],
    item: TestItem,
    threshold: float,
) -> float | None:
    """Return the share of evidence spans covered by ``chunks``.

    Only multi-hop questions have this score. A span counts once, however
    many chunks cover it.
    """
    if item.question_type != "multi_hop":
        return None
    spans = item.evidence_spans
    if not spans:
        return 0.0
    covered = sum(
        1
        for span in spans
        if any(
            chunk_covers(chunk, span, threshold, item.source_doc) for chunk in chunks
        )
    )
    return covered / len(spans)


def context_chars(chunks: list[ScoredChunk]) -> int:
    """Return the total character length of the retrieved chunks."""
    return sum(len(chunk.text) for chunk in chunks)


def score_question(
    chunks: list[ScoredChunk],
    item: TestItem,
    variant_id: str,
    threshold: float,
    *,
    retrieval_latency_ms: float,
    rerank_latency_ms: float,
) -> RetrievalResult:
    """Score one top-k list. Unanswerable questions stay out of the hit columns."""
    rank = rank_of_hit(chunks, item, threshold)
    unanswered = item.question_type == "unanswerable"
    return RetrievalResult(
        variant_id=variant_id,
        question_id=item.question_id,
        retrieved_chunk_ids=[chunk.chunk_id for chunk in chunks],
        scores=[chunk.score for chunk in chunks],
        hit=None if unanswered else rank is not None,
        rank_of_hit=rank,
        evidence_recall=evidence_recall_for(chunks, item, threshold),
        latency_ms=retrieval_latency_ms + rerank_latency_ms,
        retrieval_latency_ms=retrieval_latency_ms,
        rerank_latency_ms=rerank_latency_ms,
        context_chars=context_chars(chunks),
    )


def summarize(
    results: list[RetrievalResult],
    items: list[TestItem],
    variants: list[Variant],
) -> list[VariantSummary]:
    """Average retrieval metrics. Unanswerable rows are ignored."""
    by_question = {item.question_id: item for item in items}
    by_variant = {variant.variant_id: variant for variant in variants}
    grouped: dict[str, list[RetrievalResult]] = {}
    for result in results:
        grouped.setdefault(result.variant_id, []).append(result)
    summaries: list[VariantSummary] = []
    for variant_id, rows in grouped.items():
        variant = by_variant[variant_id]
        scored = [
            row
            for row in rows
            if by_question[row.question_id].question_type != "unanswerable"
        ]
        multi_hop = [
            row.evidence_recall
            for row in scored
            if by_question[row.question_id].question_type == "multi_hop"
            and row.evidence_recall is not None
        ]
        count = len(scored)
        hit_rate = sum(1 for row in scored if row.hit) / count if count else 0.0
        mrr = (
            sum((1 / row.rank_of_hit) if row.rank_of_hit else 0.0 for row in scored)
            / count
            if count
            else 0.0
        )
        recall = sum(multi_hop) / len(multi_hop) if multi_hop else 0.0
        latency = sum(row.latency_ms for row in scored) / count if count else 0.0
        context = sum(row.context_chars for row in scored) / count if count else 0.0
        summaries.append(
            VariantSummary(
                variant_id=variant_id,
                top_k=variant.top_k,
                is_baseline=variant.is_baseline,
                hit_rate=hit_rate,
                mrr=mrr,
                evidence_recall=recall,
                mean_latency_ms=latency,
                mean_context_chars=context,
            )
        )
    return summaries


def overall_order(summaries: list[VariantSummary]) -> list[VariantSummary]:
    """Sort variants for the full ranking table."""
    return sorted(summaries, key=_overall_key)


def order_within_k(summaries: list[VariantSummary]) -> dict[int, list[VariantSummary]]:
    """Group by top-k and sort each group by hit rate, then MRR."""
    grouped: dict[int, list[VariantSummary]] = {}
    for summary in summaries:
        grouped.setdefault(summary.top_k, []).append(summary)
    return {top_k: sorted(grouped[top_k], key=_bucket_key) for top_k in sorted(grouped)}


def select_top_variants(
    summaries: list[VariantSummary],
    n_per_k: int = 4,
) -> list[VariantSummary]:
    """Pick the best ``n_per_k`` variants inside each top-k bucket.

    Order inside a bucket is hit rate, then MRR. Later milestones use this
    shortlist, and add the baseline separately when it is not already included.
    """
    chosen: list[VariantSummary] = []
    for bucket in order_within_k(summaries).values():
        chosen.extend(bucket[:n_per_k])
    return chosen


def _overall_key(summary: VariantSummary) -> tuple[float, float, float, float, str]:
    return (
        -summary.hit_rate,
        -summary.mrr,
        -summary.evidence_recall,
        summary.mean_latency_ms,
        summary.variant_id,
    )


def _bucket_key(summary: VariantSummary) -> tuple[float, float, str]:
    return (-summary.hit_rate, -summary.mrr, summary.variant_id)
