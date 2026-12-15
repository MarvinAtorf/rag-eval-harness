"""Aggregate stored evaluation results for the dashboard.

Reads SQLite in read-only mode. Does not import document ingest or call a model.
"""

from __future__ import annotations

import json
import sqlite3
from collections import Counter
from collections.abc import Collection
from pathlib import Path
from typing import Literal

import numpy as np
from pydantic import BaseModel, ConfigDict, Field

from rag_eval.config import Variant

PairDimension = Literal["reranker", "top_k"]
JudgeMetric = Literal["correctness", "faithfulness", "relevance", "context_recall"]
RetrievalMetric = Literal["hit_rate", "mrr", "evidence_recall", "retrieval_latency"]
QualityMetric = Literal[
    "correctness",
    "faithfulness",
    "relevance",
    "context_recall",
    "hit_rate",
    "mrr",
]
ParetoAxis = Literal["latency", "production_cost"]

JUDGE_METRICS: frozenset[str] = frozenset(
    {"correctness", "faithfulness", "relevance", "context_recall"}
)
RETRIEVAL_METRICS: frozenset[str] = frozenset(
    {"hit_rate", "mrr", "evidence_recall", "retrieval_latency"}
)
_JUDGE_FIELDS = {
    "correctness": "correctness",
    "faithfulness": "faithfulness",
    "relevance": "relevance",
    "context_recall": "context_recall",
}


class EvidenceSpan(BaseModel):
    """One supporting span, as absolute offsets in the cleaned document."""

    model_config = ConfigDict(extra="forbid")

    start: int = Field(ge=0)
    end: int = Field(ge=0)


class QuestionRecord(BaseModel):
    """The testset fields the dashboard reads. Parsed without importing ingest."""

    model_config = ConfigDict(extra="forbid")

    question_id: str = Field(min_length=1)
    question: str
    ground_truth_answer: str
    source_doc: str
    source_passage: str
    passage_start: int = Field(ge=0)
    passage_end: int = Field(ge=0)
    question_type: Literal["factual", "multi_hop", "unanswerable"]
    evidence_spans: list[EvidenceSpan]


class ChunkSpan(BaseModel):
    """One stored chunk."""

    model_config = ConfigDict(extra="forbid")

    index_id: str
    chunk_id: str
    doc: str
    start_char: int = Field(ge=0)
    end_char: int = Field(ge=0)
    text: str


class RetrievalObservation(BaseModel):
    """One stored retrieval row."""

    model_config = ConfigDict(extra="forbid")

    variant_id: str
    question_id: str
    retrieved_chunk_ids: list[str]
    scores: list[float]
    hit: bool | None
    rank_of_hit: int | None
    latency_ms: float = Field(ge=0)
    retrieval_latency_ms: float = Field(ge=0)
    rerank_latency_ms: float = Field(ge=0)
    context_chars: int = Field(ge=0)


class GenerationObservation(BaseModel):
    """One stored answer and its judge scores."""

    model_config = ConfigDict(extra="forbid")

    variant_id: str
    question_id: str
    answer: str
    refused: bool
    cost_usd: float = Field(ge=0)
    latency_ms: float = Field(ge=0)
    faithfulness: float | None = None
    answer_relevance: float | None = None
    context_recall: float | None = None
    answer_correctness: float | None = None
    judge_reasoning: str | None = None
    judge_cost_usd: float | None = None


class RunRecord(BaseModel):
    """One row from the runs table."""

    model_config = ConfigDict(extra="forbid")

    run_id: str
    timestamp: str
    notes: str
    selected_variants: list[str]


class Interval(BaseModel):
    """A point estimate and its percentile bootstrap interval."""

    model_config = ConfigDict(extra="forbid")

    point: float
    low: float
    high: float


class VariantSummary(BaseModel):
    """Means for one variant. Judge fields are empty when it was not judged."""

    model_config = ConfigDict(extra="forbid")

    variant_id: str
    chunking: str
    embedding: str
    top_k: int
    reranker: bool
    is_baseline: bool
    judged: bool
    hit_rate: float
    hit_low: float
    hit_high: float
    mrr: float
    mrr_low: float
    mrr_high: float
    evidence_recall: float | None = None
    retrieval_latency_ms: float
    mean_context_chars: float
    faithfulness: float | None = None
    relevance: float | None = None
    context_recall: float | None = None
    correctness: float | None = None
    correctness_low: float | None = None
    correctness_high: float | None = None
    refusal_rate: float | None = None
    e2e_latency_ms: float | None = None
    production_cost_usd: float | None = None
    evaluation_cost_usd: float | None = None
    n_hit: int = Field(ge=0)
    n_judged: int = Field(ge=0)


class VariantSeries(BaseModel):
    """Per-question vectors aligned across variants, plus the summary."""

    model_config = ConfigDict(extra="forbid")

    summary: VariantSummary
    answerable_ids: list[str]
    hit: list[float]
    reciprocal_rank: list[float]
    retrieval_latency_ms: list[float]
    multi_hop_ids: list[str]
    evidence_recall: list[float]
    judged_ids: list[str]
    correctness: list[float]
    faithfulness: list[float]
    relevance: list[float]
    context_recall: list[float]


class EvalBundle(BaseModel):
    """Everything one run needs to draw the dashboard."""

    model_config = ConfigDict(extra="forbid")

    series: list[VariantSeries]
    questions: list[QuestionRecord]
    retrieval: list[RetrievalObservation]
    generation: list[GenerationObservation]
    chunks: list[ChunkSpan]


class GroupBar(BaseModel):
    """Mean of a retrieval metric inside one top-k and reranker cell."""

    model_config = ConfigDict(extra="forbid")

    top_k: int
    reranker: bool
    value: float
    low: float | None
    high: float | None
    n_variants: int = Field(ge=1)


class PairComparison(BaseModel):
    """Two judged variants that differ in exactly one requested dimension."""

    model_config = ConfigDict(extra="forbid")

    dimension: PairDimension
    left_id: str
    right_id: str
    left_label: str
    right_label: str
    label: str
    chunking: str
    embedding: str
    left_value: float
    right_value: float
    difference: float
    low: float
    high: float


class CrossTabRow(BaseModel):
    """Hit/miss by answered/refused for one variant, answerable questions only."""

    model_config = ConfigDict(extra="forbid")

    variant_id: str
    is_baseline: bool
    hit_answered: int = Field(ge=0)
    hit_refused: int = Field(ge=0)
    miss_answered: int = Field(ge=0)
    miss_refused: int = Field(ge=0)


class ParetoPoint(BaseModel):
    """One judged variant on the latency or production-cost plane."""

    model_config = ConfigDict(extra="forbid")

    variant_id: str
    x: float
    y: float
    is_baseline: bool


class HeatCell(BaseModel):
    """One chunking-embedding cell at a fixed top-k and reranker."""

    model_config = ConfigDict(extra="forbid")

    chunking: str
    embedding: str
    reranker: bool
    top_k: int
    value: float | None


class TextSegment(BaseModel):
    """A slice of rebuilt text and the chunks that cover it."""

    model_config = ConfigDict(extra="forbid")

    text: str
    chunk_ids: list[str]


class RetrievedChunkView(BaseModel):
    """One retrieved chunk prepared for the inspector."""

    model_config = ConfigDict(extra="forbid")

    chunk_id: str
    doc: str
    text: str
    score: float
    covers_evidence: bool
    missing: bool
    start_char: int = Field(ge=0)
    end_char: int = Field(ge=0)


class _Prepared(BaseModel):
    """Vectors for one variant before intervals are attached."""

    model_config = ConfigDict(extra="forbid")

    variant: Variant
    hit: list[float]
    reciprocal_rank: list[float]
    retrieval_latency_ms: list[float]
    context_chars: list[float]
    evidence_recall: list[float]
    judged: bool
    correctness: list[float]
    faithfulness: list[float]
    relevance: list[float]
    context_recall: list[float]
    refused: list[float]
    e2e_latency_ms: list[float]
    production_cost_usd: list[float]
    evaluation_cost_usd: list[float]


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


def connect_readonly(path: Path) -> sqlite3.Connection:
    """Open SQLite without creating journals or writing."""
    if not path.is_file():
        raise FileNotFoundError(path)
    uri = f"file:{path.resolve()}?mode=ro"
    connection = sqlite3.connect(uri, uri=True)
    connection.row_factory = sqlite3.Row
    connection.execute("PRAGMA query_only = ON")
    return connection


def read_questions(path: Path) -> list[QuestionRecord]:
    """Load the testset JSONL."""
    if not path.is_file():
        raise FileNotFoundError(path)
    questions: list[QuestionRecord] = []
    for line in path.read_text(encoding="utf-8").splitlines():
        if line.strip():
            questions.append(QuestionRecord.model_validate_json(line))
    if not questions:
        raise ValueError(f"no questions in {path}")
    return questions


def read_runs(path: Path) -> list[RunRecord]:
    """Return runs, newest first."""
    rows = _fetch(
        path,
        """
        SELECT run_id, timestamp, notes, selected_variants
        FROM runs
        ORDER BY timestamp DESC
        """,
    )
    return [
        RunRecord(
            run_id=row["run_id"],
            timestamp=row["timestamp"],
            notes=row["notes"],
            selected_variants=_variant_ids(row["selected_variants"]),
        )
        for row in rows
    ]


def read_retrieval(path: Path, run_id: str) -> list[RetrievalObservation]:
    """Load retrieval rows for one run."""
    rows = _fetch(
        path,
        """
        SELECT variant_id, question_id, retrieved_chunk_ids, scores, hit,
               rank_of_hit, latency_ms, retrieval_latency_ms, rerank_latency_ms,
               context_chars
        FROM retrieval_results
        WHERE run_id = ?
        ORDER BY variant_id, question_id
        """,
        (run_id,),
    )
    return [
        RetrievalObservation(
            variant_id=row["variant_id"],
            question_id=row["question_id"],
            retrieved_chunk_ids=_string_list(row["retrieved_chunk_ids"]),
            scores=_float_list(row["scores"]),
            hit=_optional_bool(row["hit"]),
            rank_of_hit=_optional_int(row["rank_of_hit"]),
            latency_ms=float(row["latency_ms"]),
            retrieval_latency_ms=float(row["retrieval_latency_ms"]),
            rerank_latency_ms=float(row["rerank_latency_ms"]),
            context_chars=int(row["context_chars"]),
        )
        for row in rows
    ]


def read_generation(path: Path, run_id: str) -> list[GenerationObservation]:
    """Load answers and judge scores for one run."""
    rows = _fetch(
        path,
        """
        SELECT variant_id, question_id, answer, refused, cost_usd, latency_ms,
               faithfulness, answer_relevance, context_recall, answer_correctness,
               judge_reasoning, judge_cost_usd
        FROM generation_results
        WHERE run_id = ?
        ORDER BY variant_id, question_id
        """,
        (run_id,),
    )
    return [
        GenerationObservation(
            variant_id=row["variant_id"],
            question_id=row["question_id"],
            answer=row["answer"],
            refused=bool(row["refused"]),
            cost_usd=float(row["cost_usd"]),
            latency_ms=float(row["latency_ms"]),
            faithfulness=_optional_float(row["faithfulness"]),
            answer_relevance=_optional_float(row["answer_relevance"]),
            context_recall=_optional_float(row["context_recall"]),
            answer_correctness=_optional_float(row["answer_correctness"]),
            judge_reasoning=row["judge_reasoning"],
            judge_cost_usd=_optional_float(row["judge_cost_usd"]),
        )
        for row in rows
    ]


def read_chunks(path: Path) -> list[ChunkSpan]:
    """Load every stored chunk."""
    rows = _fetch(
        path,
        """
        SELECT index_id, chunk_id, doc, start_char, end_char, text
        FROM chunks
        ORDER BY doc, index_id, start_char, end_char
        """,
    )
    return [ChunkSpan.model_validate(dict(row)) for row in rows]


def assemble(
    variants: list[Variant],
    questions: list[QuestionRecord],
    retrieval: list[RetrievalObservation],
    generation: list[GenerationObservation],
    chunks: list[ChunkSpan],
    *,
    hit_overlap_threshold: float,
    resamples: int,
    seed: int,
    level: float,
) -> EvalBundle:
    """Build paired bootstrap summaries for every variant present in retrieval."""
    _check_bootstrap(resamples, level)
    ordered = sorted(questions, key=lambda question: question.question_id)
    by_question = {question.question_id: question for question in ordered}
    answerable_ids = [
        question.question_id
        for question in ordered
        if question.question_type != "unanswerable"
    ]
    all_ids = [question.question_id for question in ordered]
    multi_hop_ids = [
        question.question_id
        for question in ordered
        if question.question_type == "multi_hop"
    ]
    if variants and not answerable_ids:
        raise ValueError("no answerable questions")
    retrieval_index = _index(retrieval, "retrieval")
    generation_index = _index(generation, "generation")
    chunks_by_id = {chunk.chunk_id: chunk for chunk in chunks}
    present = {row.variant_id for row in retrieval}
    prepared = [
        _prepare_variant(
            variant,
            answerable_ids=answerable_ids,
            all_ids=all_ids,
            multi_hop_ids=multi_hop_ids,
            by_question=by_question,
            retrieval_index=retrieval_index,
            generation_index=generation_index,
            chunks_by_id=chunks_by_id,
            threshold=hit_overlap_threshold,
        )
        for variant in variants
        if variant.variant_id in present
    ]
    series = _with_intervals(
        prepared,
        answerable_ids=answerable_ids,
        multi_hop_ids=multi_hop_ids,
        all_ids=all_ids,
        resamples=resamples,
        seed=seed,
        level=level,
    )
    return EvalBundle(
        series=series,
        questions=ordered,
        retrieval=retrieval,
        generation=generation,
        chunks=chunks,
    )


def bootstrap_mean_interval(
    values: np.ndarray,
    *,
    resamples: int,
    seed: int,
    level: float,
) -> Interval:
    """Percentile interval of the mean. One entry in ``values`` is one question."""
    _check_bootstrap(resamples, level)
    if values.size == 0:
        raise ValueError("bootstrap needs at least one question")
    point = float(values.mean())
    drawn = question_draws(values.size, resamples, seed)
    samples = values[drawn].mean(axis=1)
    return _quantile_interval(point, samples, level)


def bootstrap_matrix_intervals(
    matrix: np.ndarray,
    *,
    resamples: int,
    seed: int,
    level: float,
) -> list[Interval]:
    """Row-wise mean intervals. Every row shares one set of resampled columns."""
    _check_bootstrap(resamples, level)
    if matrix.ndim != 2 or matrix.shape[1] == 0:
        raise ValueError("bootstrap needs at least one question")
    drawn = question_draws(matrix.shape[1], resamples, seed)
    return _matrix_intervals(matrix, drawn, level)


def question_draws(n_questions: int, resamples: int, seed: int) -> np.ndarray:
    """Return resample indexes of shape ``(resamples, n_questions)``."""
    if n_questions < 1:
        raise ValueError("bootstrap needs at least one question")
    rng = np.random.default_rng(seed)
    return rng.integers(0, n_questions, size=(resamples, n_questions))


def filter_series(
    series: list[VariantSeries],
    *,
    chunking: Collection[str],
    embedding: Collection[str],
    reranker: Collection[bool],
) -> list[VariantSeries]:
    """Keep variants selected in the sidebar."""
    return [
        item
        for item in series
        if item.summary.chunking in chunking
        and item.summary.embedding in embedding
        and item.summary.reranker in reranker
    ]


def select_embedding_swap(variants: list[Variant], extra_ids: list[str]) -> Variant:
    """Return the extra variant that changes only the baseline embedding."""
    baselines = [variant for variant in variants if variant.is_baseline]
    if len(baselines) != 1:
        raise ValueError("expected one baseline")
    baseline = baselines[0]
    by_id = {variant.variant_id: variant for variant in variants}
    matches: list[Variant] = []
    for variant_id in extra_ids:
        variant = by_id.get(variant_id)
        if variant is None:
            raise ValueError(f"unknown extra variant {variant_id}")
        same_pipeline = (
            variant.chunking == baseline.chunking
            and variant.top_k == baseline.top_k
            and variant.reranker == baseline.reranker
            and variant.embedding != baseline.embedding
        )
        if same_pipeline:
            matches.append(variant)
    if len(matches) != 1:
        raise ValueError("expected exactly one embedding-only extra variant")
    return matches[0]


def best_summary(summaries: list[VariantSummary]) -> VariantSummary:
    """Pick the judged variant with the highest correctness, then lower latency."""
    judged = [summary for summary in summaries if _is_ranked(summary)]
    if not judged:
        raise ValueError("no judged variant")
    return min(judged, key=_best_key)


def correctness_is_tied(
    summaries: list[VariantSummary],
    best: VariantSummary,
) -> bool:
    """Return whether another judged variant matches ``best`` on correctness."""
    if best.correctness is None:
        return False
    tied = [
        summary
        for summary in summaries
        if summary.judged and summary.correctness == best.correctness
    ]
    return len(tied) > 1


def baseline_summary(summaries: list[VariantSummary]) -> VariantSummary:
    """Return the single baseline summary."""
    matches = [summary for summary in summaries if summary.is_baseline]
    if len(matches) != 1:
        raise ValueError("expected one baseline in the run")
    return matches[0]


def headline_sentence(
    template: str,
    *,
    baseline: VariantSummary,
    swap: VariantSummary,
    best: VariantSummary,
    tied: bool,
) -> str:
    """Fill the headline template. Numbers are already formatted."""
    _require_headline(baseline, "baseline")
    _require_headline(swap, "embedding swap")
    _require_headline(best, "best")
    assert baseline.correctness is not None
    assert swap.correctness is not None
    assert best.correctness is not None
    assert baseline.e2e_latency_ms is not None
    assert best.e2e_latency_ms is not None
    assert baseline.production_cost_usd is not None
    assert best.production_cost_usd is not None
    tie_note = ""
    if tied:
        tie_note = (
            " Bei gleicher Correctness ist die Variante mit der niedrigeren "
            "End-to-End-Latenz gezeigt."
        )
    return template.format(
        baseline_embedding=baseline.embedding,
        swap_embedding=swap.embedding,
        top_k=baseline.top_k,
        baseline_correctness=_de(baseline.correctness, 2),
        swap_correctness=_de(swap.correctness, 2),
        correctness_delta=_relative(swap.correctness, baseline.correctness),
        baseline_hit=_de(baseline.hit_rate, 2),
        swap_hit=_de(swap.hit_rate, 2),
        hit_delta=_relative(swap.hit_rate, baseline.hit_rate),
        best_id=best.variant_id,
        best_correctness=_de(best.correctness, 2),
        best_hit=_de(best.hit_rate, 2),
        latency_delta=_signed_ms(best.e2e_latency_ms - baseline.e2e_latency_ms),
        cost_delta=_signed_usd(best.production_cost_usd - baseline.production_cost_usd),
        tie_note=tie_note,
    )


def retrieval_group_bars(
    series: list[VariantSeries],
    metric: RetrievalMetric,
    *,
    resamples: int,
    seed: int,
    level: float,
) -> list[GroupBar]:
    """Average a retrieval metric over every variant in each top-k and reranker cell.

    Hit@k and MRR get a bootstrap interval of that group mean. The other
    retrieval metrics are points only. Unjudged variants stay in the average.
    """
    _check_bootstrap(resamples, level)
    if not series:
        return []
    vectors = [_retrieval_vector(item, metric) for item in series]
    width = len(vectors[0])
    if any(len(vector) != width for vector in vectors):
        raise ValueError("retrieval vectors are not aligned")
    if width == 0:
        return []
    drawn = (
        question_draws(width, resamples, seed)
        if metric in {"hit_rate", "mrr"}
        else None
    )
    grouped: dict[tuple[int, bool], list[np.ndarray]] = {}
    for item, vector in zip(series, vectors, strict=True):
        key = (item.summary.top_k, item.summary.reranker)
        grouped.setdefault(key, []).append(vector)
    bars: list[GroupBar] = []
    for top_k, reranker in sorted(grouped):
        matrix = np.vstack(grouped[(top_k, reranker)])
        low: float | None = None
        high: float | None = None
        if drawn is None:
            value = float(matrix.mean())
        else:
            interval = _grand_mean_interval(matrix, drawn, level)
            value = interval.point
            low = interval.low
            high = interval.high
        bars.append(
            GroupBar(
                top_k=top_k,
                reranker=reranker,
                value=value,
                low=low,
                high=high,
                n_variants=matrix.shape[0],
            )
        )
    return bars


def judge_pairs(
    series: list[VariantSeries],
    dimension: PairDimension,
    metric: JudgeMetric,
    *,
    resamples: int,
    seed: int,
    level: float,
) -> list[PairComparison]:
    """Pair judged variants that differ only in ``dimension``.

    The interval is the paired bootstrap of the right-minus-left difference.
    Reranker pairs put off on the left and on on the right. Top-k pairs put
    the lower k on the left.
    """
    _check_bootstrap(resamples, level)
    groups: dict[tuple[object, ...], list[VariantSeries]] = {}
    for item in series:
        if not item.summary.judged:
            continue
        summary = item.summary
        if dimension == "reranker":
            key = (summary.chunking, summary.embedding, summary.top_k)
        else:
            key = (summary.chunking, summary.embedding, summary.reranker)
        groups.setdefault(key, []).append(item)
    pairs: list[PairComparison] = []
    for group in groups.values():
        pairs.extend(
            _compare_pair(left, right, dimension, metric, resamples, seed, level)
            for left, right in _pair_sides(group, dimension)
        )
    return sorted(pairs, key=lambda pair: (pair.label, pair.left_id, pair.right_id))


def pareto_points(
    series: list[VariantSeries],
    *,
    y: QualityMetric,
    x: ParetoAxis,
) -> list[ParetoPoint]:
    """Judged variants only. X is end-to-end latency or production cost."""
    points: list[ParetoPoint] = []
    for item in series:
        summary = item.summary
        if not summary.judged:
            continue
        y_value = metric_value(summary, y)
        x_value = (
            summary.e2e_latency_ms if x == "latency" else summary.production_cost_usd
        )
        if y_value is None or x_value is None:
            continue
        points.append(
            ParetoPoint(
                variant_id=summary.variant_id,
                x=x_value,
                y=y_value,
                is_baseline=summary.is_baseline,
            )
        )
    return points


def pareto_front_ids(points: list[ParetoPoint]) -> list[str]:
    """Keep points that no other point weakly dominates on higher y and lower x."""
    chosen: list[str] = []
    for point in points:
        dominated = any(
            other.y >= point.y
            and other.x <= point.x
            and (other.y > point.y or other.x < point.x)
            for other in points
            if other.variant_id != point.variant_id
        )
        if not dominated:
            chosen.append(point.variant_id)
    return chosen


def heat_cells(
    series: list[VariantSeries],
    *,
    metric: str,
    top_k: int,
) -> list[HeatCell]:
    """One cell per variant at ``top_k``. Judge metrics are empty off the shortlist."""
    cells: list[HeatCell] = []
    for item in series:
        summary = item.summary
        if summary.top_k != top_k:
            continue
        value = metric_value(summary, metric)
        if metric in JUDGE_METRICS and not summary.judged:
            value = None
        cells.append(
            HeatCell(
                chunking=summary.chunking,
                embedding=summary.embedding,
                reranker=summary.reranker,
                top_k=summary.top_k,
                value=value,
            )
        )
    return cells


def metric_value(summary: VariantSummary, metric: str) -> float | None:
    """Return one summary field. Unknown names raise."""
    values = {
        "hit_rate": summary.hit_rate,
        "mrr": summary.mrr,
        "evidence_recall": summary.evidence_recall,
        "retrieval_latency": summary.retrieval_latency_ms,
        "correctness": summary.correctness,
        "faithfulness": summary.faithfulness,
        "relevance": summary.relevance,
        "context_recall": summary.context_recall,
    }
    if metric not in values:
        raise ValueError(f"unknown metric {metric}")
    return values[metric]


def cross_tabs(
    series: list[VariantSeries],
    questions: list[QuestionRecord],
    retrieval: list[RetrievalObservation],
    generation: list[GenerationObservation],
) -> list[CrossTabRow]:
    """Count hit/miss against answered/refused. Unanswerable questions are omitted."""
    answerable = {
        question.question_id
        for question in questions
        if question.question_type != "unanswerable"
    }
    retrieved = {(row.variant_id, row.question_id): row for row in retrieval}
    generated = {(row.variant_id, row.question_id): row for row in generation}
    rows: list[CrossTabRow] = []
    for item in series:
        if not item.summary.judged:
            continue
        counts: Counter[str] = Counter()
        variant_id = item.summary.variant_id
        for question_id in answerable:
            retrieval_row = retrieved.get((variant_id, question_id))
            generation_row = generated.get((variant_id, question_id))
            if (
                retrieval_row is None
                or generation_row is None
                or retrieval_row.hit is None
            ):
                continue
            hit_label = "hit" if retrieval_row.hit else "miss"
            answer_label = "refused" if generation_row.refused else "answered"
            counts[f"{hit_label}_{answer_label}"] += 1
        rows.append(
            CrossTabRow(
                variant_id=variant_id,
                is_baseline=item.summary.is_baseline,
                hit_answered=counts["hit_answered"],
                hit_refused=counts["hit_refused"],
                miss_answered=counts["miss_answered"],
                miss_refused=counts["miss_refused"],
            )
        )
    return rows


def worst_question_ids(series: list[VariantSeries]) -> list[str]:
    """Questions whose worst judged correctness is in the bottom quartile."""
    judged = [item for item in series if item.summary.judged and item.judged_ids]
    if not judged:
        return []
    question_ids = judged[0].judged_ids
    minima: list[tuple[str, float]] = []
    for index, question_id in enumerate(question_ids):
        values = [
            item.correctness[index] for item in judged if index < len(item.correctness)
        ]
        if values:
            minima.append((question_id, min(values)))
    if not minima:
        return []
    cutoff = float(np.quantile(np.asarray([value for _, value in minima]), 0.25))
    return [question_id for question_id, value in minima if value <= cutoff]


def chunk_views(
    question: QuestionRecord,
    observation: RetrievalObservation,
    chunks: dict[str, ChunkSpan],
    threshold: float,
) -> list[RetrievedChunkView]:
    """Join retrieved ids to chunk text and mark evidence hits."""
    views: list[RetrievedChunkView] = []
    for index, chunk_id in enumerate(observation.retrieved_chunk_ids):
        score = observation.scores[index] if index < len(observation.scores) else 0.0
        chunk = chunks.get(chunk_id)
        if chunk is None:
            views.append(
                RetrievedChunkView(
                    chunk_id=chunk_id,
                    doc="",
                    text="",
                    score=score,
                    covers_evidence=False,
                    missing=True,
                )
            )
            continue
        views.append(
            RetrievedChunkView(
                chunk_id=chunk.chunk_id,
                doc=chunk.doc,
                text=chunk.text,
                score=score,
                covers_evidence=_chunk_covers(chunk, question, threshold),
                missing=False,
                start_char=chunk.start_char,
                end_char=chunk.end_char,
            )
        )
    return views


def parse_reasoning(raw: str | None) -> dict[str, str]:
    """Parse the stored judge-reason JSON. Invalid payloads return an empty dict."""
    if not raw:
        return {}
    try:
        payload = json.loads(raw)
    except json.JSONDecodeError:
        return {}
    if not isinstance(payload, dict):
        return {}
    return {str(key): str(value) for key, value in payload.items()}


def rebuild_document(
    chunks: list[ChunkSpan],
    *,
    doc: str,
    reference_chunking: str,
) -> str:
    """Concatenate reference chunks that tile ``doc`` from offset 0 without gaps.

    A gap, an overlap, a non-zero start, or a text length that disagrees with
    the span raises ``ValueError``.
    """
    rows = [
        chunk
        for chunk in chunks
        if chunk.doc == doc and chunk.index_id == reference_chunking
    ]
    rows.sort(key=lambda chunk: (chunk.start_char, chunk.end_char, chunk.chunk_id))
    if not rows:
        raise ValueError(f"{doc}: no chunks for {reference_chunking}")
    if rows[0].start_char != 0:
        raise ValueError(
            f"{doc}: {reference_chunking} starts at {rows[0].start_char}, expected 0"
        )
    cursor = 0
    parts: list[str] = []
    for chunk in rows:
        width = chunk.end_char - chunk.start_char
        if chunk.start_char != cursor:
            raise ValueError(
                f"{doc}: {reference_chunking} does not abut at {cursor} "
                f"(next chunk starts at {chunk.start_char})"
            )
        if width <= 0 or len(chunk.text) != width:
            raise ValueError(
                f"{doc}: chunk {chunk.chunk_id} text length does not match its span"
            )
        parts.append(chunk.text)
        cursor = chunk.end_char
    return "".join(parts)


def document_ids(chunks: list[ChunkSpan], reference_chunking: str) -> list[str]:
    """Sorted document names that have at least one reference chunk."""
    return sorted(
        {chunk.doc for chunk in chunks if chunk.index_id == reference_chunking}
    )


def chunks_for(
    chunks: list[ChunkSpan],
    *,
    doc: str,
    index_id: str,
) -> list[ChunkSpan]:
    """Chunks of one strategy in one document, in offset order."""
    selected = [
        chunk for chunk in chunks if chunk.doc == doc and chunk.index_id == index_id
    ]
    return sorted(
        selected, key=lambda chunk: (chunk.start_char, chunk.end_char, chunk.chunk_id)
    )


def questions_for_document(
    questions: list[QuestionRecord],
    doc: str,
) -> list[QuestionRecord]:
    """Test items whose passage lies in ``doc``, in question-id order."""
    return [question for question in questions if question.source_doc == doc]


def window_segments(
    text: str,
    start: int,
    end: int,
    chunks: list[ChunkSpan],
) -> list[TextSegment]:
    """Split ``text[start:end]`` at every chunk boundary inside the window."""
    if start < 0 or end > len(text) or end < start:
        raise ValueError("window is outside the rebuilt document")
    if start == end:
        return []
    bounds = {start, end}
    relevant: list[ChunkSpan] = []
    for chunk in chunks:
        if chunk.end_char <= start or chunk.start_char >= end:
            continue
        relevant.append(chunk)
        bounds.add(max(chunk.start_char, start))
        bounds.add(min(chunk.end_char, end))
    points = sorted(bounds)
    segments: list[TextSegment] = []
    for left, right in zip(points, points[1:], strict=False):
        if right <= left:
            continue
        covering = [
            chunk.chunk_id
            for chunk in relevant
            if chunk.start_char <= left and chunk.end_char >= right
        ]
        segments.append(TextSegment(text=text[left:right], chunk_ids=covering))
    return segments


def _prepare_variant(
    variant: Variant,
    *,
    answerable_ids: list[str],
    all_ids: list[str],
    multi_hop_ids: list[str],
    by_question: dict[str, QuestionRecord],
    retrieval_index: dict[tuple[str, str], RetrievalObservation],
    generation_index: dict[tuple[str, str], GenerationObservation],
    chunks_by_id: dict[str, ChunkSpan],
    threshold: float,
) -> _Prepared:
    hit: list[float] = []
    reciprocal: list[float] = []
    latency: list[float] = []
    context: list[float] = []
    for question_id in answerable_ids:
        row = _require_retrieval(retrieval_index, variant.variant_id, question_id)
        if row.hit is None:
            raise ValueError(
                f"answerable question {question_id} has no hit for {variant.variant_id}"
            )
        hit.append(1.0 if row.hit else 0.0)
        reciprocal.append(0.0 if not row.rank_of_hit else 1.0 / row.rank_of_hit)
        latency.append(row.latency_ms)
        context.append(float(row.context_chars))
    recall = [
        _evidence_recall(
            by_question[question_id],
            _require_retrieval(retrieval_index, variant.variant_id, question_id),
            chunks_by_id,
            threshold,
        )
        for question_id in multi_hop_ids
    ]
    judged_rows = _complete_generation(generation_index, variant.variant_id, all_ids)
    if judged_rows is None:
        return _Prepared(
            variant=variant,
            hit=hit,
            reciprocal_rank=reciprocal,
            retrieval_latency_ms=latency,
            context_chars=context,
            evidence_recall=recall,
            judged=False,
            correctness=[],
            faithfulness=[],
            relevance=[],
            context_recall=[],
            refused=[],
            e2e_latency_ms=[],
            production_cost_usd=[],
            evaluation_cost_usd=[],
        )
    correctness: list[float] = []
    faithfulness: list[float] = []
    relevance: list[float] = []
    context_recall: list[float] = []
    refused: list[float] = []
    e2e: list[float] = []
    production: list[float] = []
    evaluation: list[float] = []
    for question_id, generated in zip(all_ids, judged_rows, strict=True):
        retrieved = _require_retrieval(retrieval_index, variant.variant_id, question_id)
        assert generated.answer_correctness is not None
        assert generated.faithfulness is not None
        assert generated.answer_relevance is not None
        assert generated.context_recall is not None
        correctness.append(generated.answer_correctness)
        faithfulness.append(generated.faithfulness)
        relevance.append(generated.answer_relevance)
        context_recall.append(generated.context_recall)
        refused.append(1.0 if generated.refused else 0.0)
        e2e.append(
            retrieved.retrieval_latency_ms
            + retrieved.rerank_latency_ms
            + generated.latency_ms
        )
        production.append(generated.cost_usd)
        evaluation.append(generated.judge_cost_usd or 0.0)
    return _Prepared(
        variant=variant,
        hit=hit,
        reciprocal_rank=reciprocal,
        retrieval_latency_ms=latency,
        context_chars=context,
        evidence_recall=recall,
        judged=True,
        correctness=correctness,
        faithfulness=faithfulness,
        relevance=relevance,
        context_recall=context_recall,
        refused=refused,
        e2e_latency_ms=e2e,
        production_cost_usd=production,
        evaluation_cost_usd=evaluation,
    )


def _with_intervals(
    prepared: list[_Prepared],
    *,
    answerable_ids: list[str],
    multi_hop_ids: list[str],
    all_ids: list[str],
    resamples: int,
    seed: int,
    level: float,
) -> list[VariantSeries]:
    if not prepared:
        return []
    hit_intervals = bootstrap_matrix_intervals(
        np.vstack([np.asarray(item.hit, dtype=float) for item in prepared]),
        resamples=resamples,
        seed=seed,
        level=level,
    )
    mrr_intervals = bootstrap_matrix_intervals(
        np.vstack([np.asarray(item.reciprocal_rank, dtype=float) for item in prepared]),
        resamples=resamples,
        seed=seed,
        level=level,
    )
    judged = [item for item in prepared if item.judged]
    correctness_intervals: list[Interval] = []
    if judged:
        correctness_intervals = bootstrap_matrix_intervals(
            np.vstack([np.asarray(item.correctness, dtype=float) for item in judged]),
            resamples=resamples,
            seed=seed,
            level=level,
        )
    judged_cursor = 0
    series: list[VariantSeries] = []
    for item, hit_interval, mrr_interval in zip(
        prepared, hit_intervals, mrr_intervals, strict=True
    ):
        correctness_interval: Interval | None = None
        if item.judged:
            correctness_interval = correctness_intervals[judged_cursor]
            judged_cursor += 1
        summary = _summary(item, hit_interval, mrr_interval, correctness_interval)
        series.append(
            VariantSeries(
                summary=summary,
                answerable_ids=list(answerable_ids),
                hit=item.hit,
                reciprocal_rank=item.reciprocal_rank,
                retrieval_latency_ms=item.retrieval_latency_ms,
                multi_hop_ids=list(multi_hop_ids),
                evidence_recall=item.evidence_recall,
                judged_ids=list(all_ids) if item.judged else [],
                correctness=item.correctness,
                faithfulness=item.faithfulness,
                relevance=item.relevance,
                context_recall=item.context_recall,
            )
        )
    return series


def _summary(
    item: _Prepared,
    hit_interval: Interval,
    mrr_interval: Interval,
    correctness_interval: Interval | None,
) -> VariantSummary:
    variant = item.variant
    evidence = _mean(item.evidence_recall) if item.evidence_recall else None
    summary = VariantSummary(
        variant_id=variant.variant_id,
        chunking=variant.chunking,
        embedding=variant.embedding,
        top_k=variant.top_k,
        reranker=variant.reranker,
        is_baseline=variant.is_baseline,
        judged=item.judged,
        hit_rate=hit_interval.point,
        hit_low=hit_interval.low,
        hit_high=hit_interval.high,
        mrr=mrr_interval.point,
        mrr_low=mrr_interval.low,
        mrr_high=mrr_interval.high,
        evidence_recall=evidence,
        retrieval_latency_ms=_mean(item.retrieval_latency_ms),
        mean_context_chars=_mean(item.context_chars),
        n_hit=len(item.hit),
        n_judged=len(item.correctness) if item.judged else 0,
    )
    if not item.judged or correctness_interval is None:
        return summary
    return summary.model_copy(
        update={
            "faithfulness": _mean(item.faithfulness),
            "relevance": _mean(item.relevance),
            "context_recall": _mean(item.context_recall),
            "correctness": correctness_interval.point,
            "correctness_low": correctness_interval.low,
            "correctness_high": correctness_interval.high,
            "refusal_rate": _mean(item.refused),
            "e2e_latency_ms": _mean(item.e2e_latency_ms),
            "production_cost_usd": _mean(item.production_cost_usd),
            "evaluation_cost_usd": _mean(item.evaluation_cost_usd),
        }
    )


def _complete_generation(
    generation_index: dict[tuple[str, str], GenerationObservation],
    variant_id: str,
    question_ids: list[str],
) -> list[GenerationObservation] | None:
    rows: list[GenerationObservation] = []
    for question_id in question_ids:
        row = generation_index.get((variant_id, question_id))
        if row is None or not _scores_present(row):
            return None
        rows.append(row)
    return rows


def _scores_present(row: GenerationObservation) -> bool:
    return (
        row.faithfulness is not None
        and row.answer_relevance is not None
        and row.context_recall is not None
        and row.answer_correctness is not None
    )


def _require_retrieval(
    retrieval_index: dict[tuple[str, str], RetrievalObservation],
    variant_id: str,
    question_id: str,
) -> RetrievalObservation:
    row = retrieval_index.get((variant_id, question_id))
    if row is None:
        raise ValueError(f"missing retrieval for {variant_id} {question_id}")
    return row


def _evidence_recall(
    question: QuestionRecord,
    observation: RetrievalObservation,
    chunks_by_id: dict[str, ChunkSpan],
    threshold: float,
) -> float:
    spans = question.evidence_spans
    if not spans:
        return 0.0
    covered = 0
    for span in spans:
        if any(
            _span_covered(
                chunks_by_id.get(chunk_id), question.source_doc, span, threshold
            )
            for chunk_id in observation.retrieved_chunk_ids
        ):
            covered += 1
    return covered / len(spans)


def _span_covered(
    chunk: ChunkSpan | None,
    doc: str,
    span: EvidenceSpan,
    threshold: float,
) -> bool:
    if chunk is None or chunk.doc != doc:
        return False
    return (
        span_coverage(chunk.start_char, chunk.end_char, span.start, span.end)
        >= threshold
    )


def _chunk_covers(chunk: ChunkSpan, question: QuestionRecord, threshold: float) -> bool:
    if chunk.doc != question.source_doc:
        return False
    return any(
        span_coverage(chunk.start_char, chunk.end_char, span.start, span.end)
        >= threshold
        for span in question.evidence_spans
    )


def _retrieval_vector(item: VariantSeries, metric: RetrievalMetric) -> np.ndarray:
    if metric == "hit_rate":
        return np.asarray(item.hit, dtype=float)
    if metric == "mrr":
        return np.asarray(item.reciprocal_rank, dtype=float)
    if metric == "evidence_recall":
        return np.asarray(item.evidence_recall, dtype=float)
    return np.asarray(item.retrieval_latency_ms, dtype=float)


def _pair_sides(
    group: list[VariantSeries],
    dimension: PairDimension,
) -> list[tuple[VariantSeries, VariantSeries]]:
    if dimension == "reranker":
        lefts = [item for item in group if not item.summary.reranker]
        rights = [item for item in group if item.summary.reranker]
        return [(left, right) for left in lefts for right in rights]
    ordered = sorted(
        group, key=lambda item: (item.summary.top_k, item.summary.variant_id)
    )
    pairs: list[tuple[VariantSeries, VariantSeries]] = []
    for index, left in enumerate(ordered):
        for right in ordered[index + 1 :]:
            if left.summary.top_k != right.summary.top_k:
                pairs.append((left, right))
    return pairs


def _compare_pair(
    left: VariantSeries,
    right: VariantSeries,
    dimension: PairDimension,
    metric: JudgeMetric,
    resamples: int,
    seed: int,
    level: float,
) -> PairComparison:
    left_values, right_values = _aligned(left, right, metric)
    interval = bootstrap_mean_interval(
        right_values - left_values,
        resamples=resamples,
        seed=seed,
        level=level,
    )
    return PairComparison(
        dimension=dimension,
        left_id=left.summary.variant_id,
        right_id=right.summary.variant_id,
        left_label=_side_label(left, dimension),
        right_label=_side_label(right, dimension),
        label=_pair_label(left, right, dimension),
        chunking=left.summary.chunking,
        embedding=left.summary.embedding,
        left_value=float(left_values.mean()),
        right_value=float(right_values.mean()),
        difference=interval.point,
        low=interval.low,
        high=interval.high,
    )


def _aligned(
    left: VariantSeries,
    right: VariantSeries,
    metric: JudgeMetric,
) -> tuple[np.ndarray, np.ndarray]:
    field = _JUDGE_FIELDS[metric]
    right_by_id = dict(zip(right.judged_ids, getattr(right, field), strict=True))
    left_values: list[float] = []
    right_values: list[float] = []
    for question_id, value in zip(left.judged_ids, getattr(left, field), strict=True):
        other = right_by_id.get(question_id)
        if other is None:
            continue
        left_values.append(float(value))
        right_values.append(float(other))
    if not left_values:
        raise ValueError(
            "no shared questions for "
            f"{left.summary.variant_id} and {right.summary.variant_id}"
        )
    return np.asarray(left_values, dtype=float), np.asarray(right_values, dtype=float)


def _pair_label(
    left: VariantSeries,
    right: VariantSeries,
    dimension: PairDimension,
) -> str:
    summary = left.summary
    if dimension == "reranker":
        return f"{summary.chunking} · {summary.embedding} · k={summary.top_k}"
    state = "an" if summary.reranker else "aus"
    return (
        f"{summary.chunking} · {summary.embedding} · Reranker {state} · "
        f"k={summary.top_k}→{right.summary.top_k}"
    )


def _side_label(item: VariantSeries, dimension: PairDimension) -> str:
    if dimension == "reranker":
        return "an" if item.summary.reranker else "aus"
    return f"k={item.summary.top_k}"


def _matrix_intervals(
    matrix: np.ndarray,
    drawn: np.ndarray,
    level: float,
) -> list[Interval]:
    points = matrix.mean(axis=1)
    samples = np.empty((matrix.shape[0], drawn.shape[0]), dtype=float)
    for draw_index, columns in enumerate(drawn):
        samples[:, draw_index] = matrix[:, columns].mean(axis=1)
    return [
        _quantile_interval(float(point), samples[row], level)
        for row, point in enumerate(points)
    ]


def _grand_mean_interval(
    matrix: np.ndarray,
    drawn: np.ndarray,
    level: float,
) -> Interval:
    point = float(matrix.mean())
    samples = np.empty(drawn.shape[0], dtype=float)
    for draw_index, columns in enumerate(drawn):
        samples[draw_index] = float(matrix[:, columns].mean())
    return _quantile_interval(point, samples, level)


def _quantile_interval(point: float, samples: np.ndarray, level: float) -> Interval:
    alpha = (1.0 - level) / 2.0
    low, high = np.quantile(samples, [alpha, 1.0 - alpha])
    return Interval(point=point, low=float(low), high=float(high))


def _check_bootstrap(resamples: int, level: float) -> None:
    if resamples < 1:
        raise ValueError("bootstrap resamples must be >= 1")
    if not 0.0 < level < 1.0:
        raise ValueError("bootstrap level must be between 0 and 1")


def _is_ranked(summary: VariantSummary) -> bool:
    return (
        summary.judged
        and summary.correctness is not None
        and summary.e2e_latency_ms is not None
        and summary.production_cost_usd is not None
    )


def _best_key(summary: VariantSummary) -> tuple[float, float, float, str]:
    assert summary.correctness is not None
    assert summary.e2e_latency_ms is not None
    assert summary.production_cost_usd is not None
    return (
        -summary.correctness,
        summary.e2e_latency_ms,
        summary.production_cost_usd,
        summary.variant_id,
    )


def _require_headline(summary: VariantSummary, label: str) -> None:
    if (
        summary.correctness is None
        or summary.e2e_latency_ms is None
        or summary.production_cost_usd is None
    ):
        raise ValueError(f"{label} has no judged scores")


def _mean(values: list[float]) -> float:
    if not values:
        return 0.0
    return float(np.asarray(values, dtype=float).mean())


def _de(value: float, digits: int) -> str:
    return f"{value:.{digits}f}".replace(".", ",")


def _relative(new: float, old: float) -> str:
    if old == 0:
        return _de(new - old, 2)
    percent = (new - old) / old * 100
    return f"{percent:+.0f} %".replace(".", ",")


def _signed_ms(delta: float) -> str:
    return f"{delta:+.0f} ms"


def _signed_usd(delta: float) -> str:
    return f"{delta:+.6f} USD".replace(".", ",")


def _index[RowT: RetrievalObservation | GenerationObservation](
    rows: list[RowT],
    label: str,
) -> dict[tuple[str, str], RowT]:
    indexed: dict[tuple[str, str], RowT] = {}
    for row in rows:
        key = (row.variant_id, row.question_id)
        if key in indexed:
            raise ValueError(
                f"duplicate {label} for {row.variant_id} {row.question_id}"
            )
        indexed[key] = row
    return indexed


def _fetch(
    path: Path,
    query: str,
    params: tuple[object, ...] = (),
) -> list[sqlite3.Row]:
    connection = connect_readonly(path)
    try:
        return list(connection.execute(query, params))
    finally:
        connection.close()


def _variant_ids(raw: object) -> list[str]:
    if not isinstance(raw, str) or not raw:
        return []
    parsed = json.loads(raw)
    if not isinstance(parsed, list):
        return []
    return [str(item) for item in parsed]


def _string_list(raw: object) -> list[str]:
    parsed = json.loads(str(raw))
    if not isinstance(parsed, list):
        raise ValueError("expected a JSON list")
    return [str(item) for item in parsed]


def _float_list(raw: object) -> list[float]:
    return [float(item) for item in _string_list(raw)]


def _optional_bool(value: object) -> bool | None:
    if value is None:
        return None
    return bool(value)


def _optional_int(value: object) -> int | None:
    if value is None:
        return None
    if isinstance(value, bool) or not isinstance(value, int | float | str):
        raise TypeError(f"not an int: {value!r}")
    return int(value)


def _optional_float(value: object) -> float | None:
    if value is None:
        return None
    if isinstance(value, bool) or not isinstance(value, int | float | str):
        raise TypeError(f"not a float: {value!r}")
    return float(value)
