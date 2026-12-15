"""Tests for dashboard aggregates, intervals, and document rebuild."""

import sqlite3
from pathlib import Path

import numpy as np
import pytest

from rag_eval.config import Variant
from rag_eval.dashboard import (
    ChunkSpan,
    EvidenceSpan,
    GenerationObservation,
    QuestionRecord,
    RetrievalObservation,
    VariantSummary,
    assemble,
    best_summary,
    bootstrap_matrix_intervals,
    bootstrap_mean_interval,
    connect_readonly,
    correctness_is_tied,
    cross_tabs,
    document_ids,
    filter_series,
    headline_sentence,
    judge_pairs,
    pareto_front_ids,
    pareto_points,
    question_draws,
    read_generation,
    read_retrieval,
    rebuild_document,
    retrieval_group_bars,
    select_embedding_swap,
    span_coverage,
    window_segments,
)
from rag_eval.metrics import span_coverage as metrics_span_coverage

ROOT = Path(__file__).resolve().parents[1]


def test_span_coverage_matches_retrieval_metrics() -> None:
    assert span_coverage(0, 10, 5, 15) == metrics_span_coverage(0, 10, 5, 15)
    assert span_coverage(0, 4, 0, 4) == metrics_span_coverage(0, 4, 0, 4)
    assert span_coverage(2, 2, 0, 5) == metrics_span_coverage(2, 2, 0, 5)


def test_bootstrap_is_seeded_and_paired_across_rows() -> None:
    matrix = np.asarray([[0.0, 1.0, 0.0, 1.0], [0.0, 1.0, 0.0, 1.0]], dtype=float)
    first = bootstrap_matrix_intervals(matrix, resamples=40, seed=7, level=0.95)
    again = bootstrap_matrix_intervals(matrix, resamples=40, seed=7, level=0.95)
    other = bootstrap_matrix_intervals(matrix, resamples=40, seed=8, level=0.95)
    assert first == again
    assert first[0] == first[1]
    assert first != other
    assert np.array_equal(question_draws(4, 10, 7), question_draws(4, 10, 7))
    constant = bootstrap_mean_interval(
        np.ones(6),
        resamples=20,
        seed=1,
        level=0.95,
    )
    assert constant.point == constant.low == constant.high == 1.0


def test_rebuild_document_concatenates_abutting_chunks() -> None:
    chunks = [
        _chunk("fixed", "doc", 2, 4, "cd"),
        _chunk("fixed", "doc", 0, 2, "ab"),
        _chunk("other", "doc", 0, 3, "xyz"),
    ]
    assert rebuild_document(chunks, doc="doc", reference_chunking="fixed") == "abcd"
    assert document_ids(chunks, "fixed") == ["doc"]


def test_rebuild_document_rejects_gaps_overlaps_and_a_late_start() -> None:
    gap = [_chunk("fixed", "doc", 0, 2, "ab"), _chunk("fixed", "doc", 3, 5, "de")]
    overlap = [
        _chunk("fixed", "doc", 0, 4, "abcd"),
        _chunk("fixed", "doc", 2, 6, "cdef"),
    ]
    late = [_chunk("fixed", "doc", 1, 3, "bc")]
    short = [_chunk("fixed", "doc", 0, 2, "a")]
    with pytest.raises(ValueError, match="does not abut"):
        rebuild_document(gap, doc="doc", reference_chunking="fixed")
    with pytest.raises(ValueError, match="does not abut"):
        rebuild_document(overlap, doc="doc", reference_chunking="fixed")
    with pytest.raises(ValueError, match="expected 0"):
        rebuild_document(late, doc="doc", reference_chunking="fixed")
    with pytest.raises(ValueError, match="text length"):
        rebuild_document(short, doc="doc", reference_chunking="fixed")


def test_window_segments_mark_overlap_and_gaps() -> None:
    text = "abcdef"
    overlap = [
        _chunk("recursive", "doc", 0, 4, "abcd"),
        _chunk("recursive", "doc", 2, 6, "cdef"),
    ]
    segments = window_segments(text, 0, 6, overlap)
    assert [(segment.text, segment.chunk_ids) for segment in segments] == [
        ("ab", [overlap[0].chunk_id]),
        ("cd", [overlap[0].chunk_id, overlap[1].chunk_id]),
        ("ef", [overlap[1].chunk_id]),
    ]
    gap = [_chunk("fixed", "doc", 0, 2, "ab"), _chunk("fixed", "doc", 4, 6, "ef")]
    gapped = window_segments(text, 0, 6, gap)
    assert [segment.chunk_ids for segment in gapped] == [
        [gap[0].chunk_id],
        [],
        [gap[1].chunk_id],
    ]


def test_cost_split_and_unanswerable_exclusion() -> None:
    bundle = _bundle()
    baseline = next(item.summary for item in bundle.series if item.summary.is_baseline)
    assert baseline.hit_rate == 0.5
    assert baseline.mrr == 0.5
    assert baseline.n_hit == 2
    assert baseline.retrieval_latency_ms == 20
    assert baseline.e2e_latency_ms == pytest.approx(65 / 3)
    assert baseline.production_cost_usd == 3
    assert baseline.evaluation_cost_usd == 30
    assert baseline.correctness == 0.5
    assert "true_cost_per_question" not in baseline.model_fields_set
    assert baseline.hit_low <= baseline.hit_rate <= baseline.hit_high
    assert baseline.correctness_low is not None
    assert baseline.correctness_low <= 0.5 <= baseline.correctness_high


def test_retrieval_groups_keep_unjudged_variants() -> None:
    bundle = _bundle()
    bars = retrieval_group_bars(
        bundle.series,
        "hit_rate",
        resamples=50,
        seed=1,
        level=0.9,
    )
    cell = next(bar for bar in bars if bar.top_k == 3 and bar.reranker is False)
    assert cell.n_variants == 2
    assert cell.value == 0.5
    assert cell.low is not None and cell.high is not None
    assert all(
        bar.low is None
        for bar in retrieval_group_bars(
            bundle.series,
            "retrieval_latency",
            resamples=10,
            seed=1,
            level=0.9,
        )
    )


def test_judge_pairs_differ_in_exactly_one_dimension() -> None:
    bundle = _bundle()
    reranker_pairs = judge_pairs(
        bundle.series,
        "reranker",
        "correctness",
        resamples=40,
        seed=3,
        level=0.95,
    )
    top_k_pairs = judge_pairs(
        bundle.series,
        "top_k",
        "correctness",
        resamples=40,
        seed=3,
        level=0.95,
    )
    assert [(pair.left_id, pair.right_id) for pair in reranker_pairs] == [
        ("fixed__minilm__k5__off", "fixed__minilm__k5__rerank")
    ]
    assert reranker_pairs[0].difference == pytest.approx(0.5)
    assert (
        reranker_pairs[0].low <= reranker_pairs[0].difference <= reranker_pairs[0].high
    )
    assert [(pair.left_id, pair.right_id) for pair in top_k_pairs] == [
        ("fixed__minilm__k5__rerank", "fixed__minilm__k10__rerank")
    ]
    again = judge_pairs(
        bundle.series,
        "reranker",
        "correctness",
        resamples=40,
        seed=3,
        level=0.95,
    )
    assert again[0].low == reranker_pairs[0].low
    filtered = filter_series(
        bundle.series,
        chunking={"fixed"},
        embedding={"minilm"},
        reranker={False},
    )
    assert (
        judge_pairs(
            filtered,
            "reranker",
            "correctness",
            resamples=10,
            seed=1,
            level=0.9,
        )
        == []
    )


def test_embedding_swap_and_best_variant_tie_break() -> None:
    variants = _variants()
    swap = select_embedding_swap(variants, ["fixed__e5__k5__off"])
    assert swap.variant_id == "fixed__e5__k5__off"
    with pytest.raises(ValueError, match="exactly one"):
        select_embedding_swap(variants, ["fixed__minilm__k10__rerank"])
    slow = _ranked("slow", correctness=1.0, e2e_latency_ms=20, production_cost_usd=1)
    fast = _ranked("fast", correctness=1.0, e2e_latency_ms=5, production_cost_usd=3)
    cheap = _ranked("cheap", correctness=1.0, e2e_latency_ms=5, production_cost_usd=1)
    lower_id = _ranked("aa", correctness=1.0, e2e_latency_ms=5, production_cost_usd=1)
    assert best_summary([slow, fast]).variant_id == "fast"
    assert best_summary([fast, cheap]).variant_id == "cheap"
    assert best_summary([cheap, lower_id]).variant_id == "aa"
    assert correctness_is_tied([slow, fast], fast)


def test_pareto_front_keeps_undominated_points() -> None:
    bundle = _bundle()
    points = pareto_points(bundle.series, y="correctness", x="production_cost")
    assert {point.variant_id for point in points} == {
        item.summary.variant_id for item in bundle.series if item.summary.judged
    }
    dominated = pareto_front_ids(
        [
            _point("best-cheap", x=1, y=1),
            _point("worse", x=2, y=1),
            _point("best-quality", x=2, y=2),
            _point("poor", x=3, y=0.5),
        ]
    )
    assert dominated == ["best-cheap", "best-quality"]


def test_cross_tab_skips_unanswerable_questions() -> None:
    bundle = _bundle()
    rows = cross_tabs(
        bundle.series, bundle.questions, bundle.retrieval, bundle.generation
    )
    baseline = next(row for row in rows if row.is_baseline)
    assert baseline.hit_answered == 1
    assert baseline.miss_refused == 1
    assert baseline.hit_refused == 0
    assert baseline.miss_answered == 0
    assert all(not row.variant_id.endswith("k3__off") for row in rows)


def test_headline_formats_the_three_variants() -> None:
    bundle = _bundle()
    by_id = {item.summary.variant_id: item.summary for item in bundle.series}
    sentence = headline_sentence(
        "{baseline_correctness}|{swap_embedding}|{best_id}|{latency_delta}{tie_note}",
        baseline=by_id["fixed__minilm__k5__off"],
        swap=by_id["fixed__e5__k5__off"],
        best=by_id["fixed__minilm__k5__rerank"],
        tied=False,
    )
    assert sentence.startswith("0,50|e5|fixed__minilm__k5__rerank|")
    assert "Bei gleicher Correctness" not in sentence


def test_readonly_connection_rejects_writes(tmp_path: Path) -> None:
    db = tmp_path / "results.db"
    with sqlite3.connect(db) as connection:
        connection.execute("CREATE TABLE t (id INTEGER)")
    readonly = connect_readonly(db)
    try:
        with pytest.raises(sqlite3.OperationalError):
            readonly.execute("INSERT INTO t (id) VALUES (1)")
    finally:
        readonly.close()


def test_loaders_keep_null_hits_and_split_costs(tmp_path: Path) -> None:
    db = tmp_path / "results.db"
    with sqlite3.connect(db) as connection:
        connection.execute(
            """
            CREATE TABLE retrieval_results (
                run_id TEXT, variant_id TEXT, question_id TEXT,
                retrieved_chunk_ids TEXT, scores TEXT, hit INTEGER,
                rank_of_hit INTEGER, latency_ms REAL, retrieval_latency_ms REAL,
                rerank_latency_ms REAL, context_chars INTEGER
            )
            """
        )
        connection.execute(
            """
            CREATE TABLE generation_results (
                run_id TEXT, variant_id TEXT, question_id TEXT, answer TEXT,
                refused INTEGER, cost_usd REAL, latency_ms REAL,
                faithfulness REAL, answer_relevance REAL, context_recall REAL,
                answer_correctness REAL, judge_reasoning TEXT, judge_cost_usd REAL
            )
            """
        )
        connection.execute(
            """
            INSERT INTO retrieval_results VALUES
            ('run', 'v', 'q', '["c"]', '[0.2]', NULL, NULL, 1, 1, 0, 4)
            """
        )
        connection.execute(
            """
            INSERT INTO generation_results VALUES
            ('run', 'v', 'q', 'nein', 1, 0.1, 5, 1, 1, 1, 1, '{}', 0.9)
            """
        )
    retrieved = read_retrieval(db, "run")
    generated = read_generation(db, "run")
    assert retrieved[0].hit is None
    assert retrieved[0].retrieved_chunk_ids == ["c"]
    assert generated[0].cost_usd == 0.1
    assert generated[0].judge_cost_usd == 0.9


def test_dashboard_sources_do_not_import_ingest() -> None:
    paths = [ROOT / "src" / "rag_eval" / "dashboard.py", *(ROOT / "app").rglob("*.py")]
    forbidden = (
        "rag_eval.ingest",
        "rag_eval.testset",
        "rag_eval.metrics",
        "pymupdf",
        "fitz",
    )
    for path in paths:
        text = path.read_text(encoding="utf-8")
        for name in forbidden:
            assert name not in text, f"{path.name} imports {name}"


def _bundle():
    questions = [
        _question("q1", "factual"),
        _question("q2", "factual"),
        _question("q3", "unanswerable"),
    ]
    variants = _variants()
    retrieval = []
    generation = []
    for spec in _SPECS:
        variant_id = spec["variant_id"]
        for question, hit, rank, latency in (
            ("q1", spec["hit1"], spec["rank1"], spec["lat1"]),
            ("q2", spec["hit2"], spec["rank2"], spec["lat2"]),
            ("q3", None, None, 10.0),
        ):
            retrieval.append(
                _retrieval(variant_id, question, hit=hit, rank=rank, latency=latency)
            )
        if not spec["judged"]:
            continue
        for question, correctness, refused, cost, judge_cost, gen_latency in (
            ("q1", spec["c1"], False, spec["cost1"], spec["judge1"], 5.0),
            ("q2", spec["c2"], spec["refuse2"], spec["cost2"], spec["judge2"], 5.0),
            ("q3", spec["c3"], True, spec["cost3"], spec["judge3"], 5.0),
        ):
            generation.append(
                _generation(
                    variant_id,
                    question,
                    correctness=correctness,
                    refused=refused,
                    cost=cost,
                    judge_cost=judge_cost,
                    latency=gen_latency,
                )
            )
    return assemble(
        variants,
        questions,
        retrieval,
        generation,
        [],
        hit_overlap_threshold=0.5,
        resamples=30,
        seed=2,
        level=0.9,
    )


def _variants() -> list[Variant]:
    return [
        _variant("fixed", "minilm", 5, False, baseline=True),
        _variant("fixed", "e5", 5, False),
        _variant("fixed", "minilm", 5, True),
        _variant("fixed", "minilm", 10, True),
        _variant("fixed", "bge", 3, False),
        _variant("fixed", "mini", 3, False),
        _variant("semantic", "minilm", 10, False),
    ]


def _variant(
    chunking: str,
    embedding: str,
    top_k: int,
    reranker: bool,
    *,
    baseline: bool = False,
) -> Variant:
    suffix = "rerank" if reranker else "off"
    return Variant(
        variant_id=f"{chunking}__{embedding}__k{top_k}__{suffix}",
        chunking=chunking,
        embedding=embedding,
        top_k=top_k,
        reranker=reranker,
        is_baseline=baseline,
    )


def _question(question_id: str, question_type: str) -> QuestionRecord:
    spans = [] if question_type == "unanswerable" else [EvidenceSpan(start=0, end=2)]
    return QuestionRecord(
        question_id=question_id,
        question="frage",
        ground_truth_answer="antwort",
        source_doc="doc",
        source_passage="ab",
        passage_start=0,
        passage_end=2,
        question_type=question_type,  # type: ignore[arg-type]
        evidence_spans=spans,
    )


def _retrieval(
    variant_id: str,
    question_id: str,
    *,
    hit: bool | None,
    rank: int | None,
    latency: float,
) -> RetrievalObservation:
    return RetrievalObservation(
        variant_id=variant_id,
        question_id=question_id,
        retrieved_chunk_ids=["c"],
        scores=[0.5],
        hit=hit,
        rank_of_hit=rank,
        latency_ms=latency,
        retrieval_latency_ms=latency,
        rerank_latency_ms=0,
        context_chars=10,
    )


def _generation(
    variant_id: str,
    question_id: str,
    *,
    correctness: float,
    refused: bool,
    cost: float,
    judge_cost: float,
    latency: float,
) -> GenerationObservation:
    return GenerationObservation(
        variant_id=variant_id,
        question_id=question_id,
        answer="antwort",
        refused=refused,
        cost_usd=cost,
        latency_ms=latency,
        faithfulness=correctness,
        answer_relevance=correctness,
        context_recall=correctness,
        answer_correctness=correctness,
        judge_reasoning="{}",
        judge_cost_usd=judge_cost,
    )


def _chunk(index_id: str, doc: str, start: int, end: int, text: str) -> ChunkSpan:
    return ChunkSpan(
        index_id=index_id,
        chunk_id=f"{index_id}:{doc}:{start}:{end}",
        doc=doc,
        start_char=start,
        end_char=end,
        text=text,
    )


def _ranked(variant_id: str, **overrides: float | bool | str) -> VariantSummary:
    payload: dict[str, object] = {
        "variant_id": variant_id,
        "chunking": "c",
        "embedding": "e",
        "top_k": 5,
        "reranker": False,
        "is_baseline": False,
        "judged": True,
        "hit_rate": 1.0,
        "hit_low": 1.0,
        "hit_high": 1.0,
        "mrr": 1.0,
        "mrr_low": 1.0,
        "mrr_high": 1.0,
        "retrieval_latency_ms": 1.0,
        "mean_context_chars": 1.0,
        "correctness": 1.0,
        "e2e_latency_ms": 10.0,
        "production_cost_usd": 1.0,
        "n_hit": 2,
        "n_judged": 2,
    }
    payload.update(overrides)
    return VariantSummary.model_validate(payload)


def _point(variant_id: str, *, x: float, y: float):
    from rag_eval.dashboard import ParetoPoint

    return ParetoPoint(variant_id=variant_id, x=x, y=y, is_baseline=False)


_SPECS: list[dict[str, object]] = [
    {
        "variant_id": "fixed__minilm__k5__off",
        "judged": True,
        "hit1": True,
        "rank1": 1,
        "hit2": False,
        "rank2": None,
        "lat1": 10.0,
        "lat2": 30.0,
        "c1": 1.0,
        "c2": 0.0,
        "c3": 0.5,
        "refuse2": True,
        "cost1": 1.0,
        "cost2": 3.0,
        "cost3": 5.0,
        "judge1": 10.0,
        "judge2": 30.0,
        "judge3": 50.0,
    },
    {
        "variant_id": "fixed__e5__k5__off",
        "judged": True,
        "hit1": True,
        "rank1": 1,
        "hit2": True,
        "rank2": 1,
        "lat1": 10.0,
        "lat2": 10.0,
        "c1": 1.0,
        "c2": 1.0,
        "c3": 1.0,
        "refuse2": False,
        "cost1": 1.0,
        "cost2": 1.0,
        "cost3": 1.0,
        "judge1": 1.0,
        "judge2": 1.0,
        "judge3": 1.0,
    },
    {
        "variant_id": "fixed__minilm__k5__rerank",
        "judged": True,
        "hit1": True,
        "rank1": 1,
        "hit2": True,
        "rank2": 1,
        "lat1": 12.0,
        "lat2": 12.0,
        "c1": 1.0,
        "c2": 1.0,
        "c3": 1.0,
        "refuse2": False,
        "cost1": 2.0,
        "cost2": 2.0,
        "cost3": 2.0,
        "judge1": 2.0,
        "judge2": 2.0,
        "judge3": 2.0,
    },
    {
        "variant_id": "fixed__minilm__k10__rerank",
        "judged": True,
        "hit1": True,
        "rank1": 1,
        "hit2": True,
        "rank2": 2,
        "lat1": 12.0,
        "lat2": 12.0,
        "c1": 0.0,
        "c2": 0.0,
        "c3": 0.0,
        "refuse2": False,
        "cost1": 4.0,
        "cost2": 4.0,
        "cost3": 4.0,
        "judge1": 4.0,
        "judge2": 4.0,
        "judge3": 4.0,
    },
    {
        "variant_id": "fixed__bge__k3__off",
        "judged": False,
        "hit1": False,
        "rank1": None,
        "hit2": False,
        "rank2": None,
        "lat1": 8.0,
        "lat2": 8.0,
    },
    {
        "variant_id": "fixed__mini__k3__off",
        "judged": False,
        "hit1": True,
        "rank1": 1,
        "hit2": True,
        "rank2": 1,
        "lat1": 8.0,
        "lat2": 8.0,
    },
    {
        "variant_id": "semantic__minilm__k10__off",
        "judged": True,
        "hit1": True,
        "rank1": 1,
        "hit2": False,
        "rank2": None,
        "lat1": 9.0,
        "lat2": 9.0,
        "c1": 0.5,
        "c2": 0.5,
        "c3": 0.5,
        "refuse2": False,
        "cost1": 3.0,
        "cost2": 3.0,
        "cost3": 3.0,
        "judge1": 3.0,
        "judge2": 3.0,
        "judge3": 3.0,
    },
]
