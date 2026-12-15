"""Tests for slicing one ranked list into several top-k variants."""

from io import StringIO

from rich.console import Console

from rag_eval.cli import render_rankings
from rag_eval.config import EmbeddingSpec, Variant
from rag_eval.metrics import ScoredChunk, VariantSummary
from rag_eval.retrieval import collect_results, slice_ranked
from rag_eval.testset import EvidenceSpan
from rag_eval.testset import TestItem as Item


def _chunk(index: int) -> ScoredChunk:
    return ScoredChunk(
        chunk_id=f"c{index}",
        doc="a.txt",
        start_char=index,
        end_char=index + 1,
        text="y",
        score=float(index),
    )


def test_top_k_slices_stay_nested() -> None:
    ranked = [_chunk(index) for index in range(10)]
    top3 = slice_ranked(ranked, 3)
    top5 = slice_ranked(ranked, 5)
    top10 = slice_ranked(ranked, 10)
    ids3 = {chunk.chunk_id for chunk in top3}
    ids5 = {chunk.chunk_id for chunk in top5}
    ids10 = {chunk.chunk_id for chunk in top10}
    assert ids3 <= ids5 <= ids10
    assert [chunk.chunk_id for chunk in top3] == ["c0", "c1", "c2"]


def test_warm_up_runs_once_per_model_before_timing() -> None:
    order: list[str] = []

    def search(name: str, vector: list[float], k: int) -> list[ScoredChunk]:
        del name, vector, k
        order.append("search")
        return []

    def rerank(query: str, passages: list[str]) -> list[float]:
        order.append(f"rerank:{query}")
        return [0.0] * len(passages)

    specs = [
        EmbeddingSpec(
            id=name,
            model="shared-model" if name != "bge" else "other-model",
            query_prefix="",
            passage_prefix="",
            normalize=True,
            batch_size=2,
        )
        for name in ("minilm", "e5", "bge")
    ]

    def embed_query(embedding: EmbeddingSpec, text: str) -> list[float]:
        order.append(f"embed:{embedding.model}:{text}")
        return [0.0]

    variant = Variant(
        variant_id="fixed__minilm__k3__off",
        chunking="fixed",
        embedding="minilm",
        top_k=3,
        reranker=False,
        is_baseline=False,
    )
    item = Item(
        question_id="q001",
        question="Weshalb qualmt der Kessel gerade am Montagmorgen?",
        ground_truth_answer="alpha",
        source_doc="a.txt",
        source_passage="x" * 20,
        passage_start=0,
        passage_end=20,
        question_type="factual",
        evidence_spans=[EvidenceSpan(start=0, end=10)],
    )
    collect_results(
        [item],
        [variant],
        specs,
        ["fixed"],
        embed_query=embed_query,
        search=search,
        rerank=rerank,
        k_max=3,
        k_max_with_reranker=3,
        threshold=0.5,
    )
    assert order[:3] == [
        "embed:shared-model:warmup",
        "embed:other-model:warmup",
        "rerank:warmup",
    ]
    assert order.index("search") > order.index("rerank:warmup")
    assert order.count("embed:shared-model:warmup") == 1
    assert order.count("rerank:warmup") == 1


def test_collect_results_slices_one_search_per_limit() -> None:
    seen: list[int] = []

    def search(name: str, vector: list[float], k: int) -> list[ScoredChunk]:
        del name, vector
        seen.append(k)
        return [_chunk(index) for index in range(k)]

    def rerank(query: str, passages: list[str]) -> list[float]:
        del query
        return [float(index) for index in range(len(passages))]

    spec = EmbeddingSpec(
        id="minilm",
        model="toy",
        query_prefix="query: ",
        passage_prefix="passage: ",
        normalize=True,
        batch_size=4,
    )
    variants = [
        Variant(
            variant_id=f"fixed__minilm__k{top_k}__{suffix}",
            chunking="fixed",
            embedding="minilm",
            top_k=top_k,
            reranker=reranker,
            is_baseline=top_k == 5 and not reranker,
        )
        for top_k in (3, 5, 10)
        for reranker, suffix in ((False, "off"), (True, "rerank"))
    ]
    item = Item(
        question_id="q001",
        question="Weshalb qualmt der Kessel gerade am Montagmorgen?",
        ground_truth_answer="alpha",
        source_doc="a.txt",
        source_passage="x" * 20,
        passage_start=0,
        passage_end=20,
        question_type="factual",
        evidence_spans=[EvidenceSpan(start=0, end=10)],
    )
    prefixed: list[str] = []

    def embed_query(embedding: EmbeddingSpec, text: str) -> list[float]:
        del embedding
        prefixed.append(text)
        return [0.0, 1.0]

    results = collect_results(
        [item],
        variants,
        [spec],
        ["fixed"],
        embed_query=embed_query,
        search=search,
        rerank=rerank,
        k_max=10,
        k_max_with_reranker=12,
        threshold=0.5,
    )
    assert seen == [10, 12]
    assert prefixed[0] == "query: warmup"
    assert prefixed[1:] == ["query: Weshalb qualmt der Kessel gerade am Montagmorgen?"]
    by_id = {result.variant_id: result.retrieved_chunk_ids for result in results}
    assert set(by_id["fixed__minilm__k3__off"]) <= set(by_id["fixed__minilm__k5__off"])
    assert set(by_id["fixed__minilm__k5__off"]) <= set(by_id["fixed__minilm__k10__off"])
    assert set(by_id["fixed__minilm__k3__rerank"]) <= set(
        by_id["fixed__minilm__k5__rerank"]
    )
    assert set(by_id["fixed__minilm__k5__rerank"]) <= set(
        by_id["fixed__minilm__k10__rerank"]
    )
    off = next(result for result in results if result.variant_id.endswith("__off"))
    on = next(result for result in results if result.variant_id.endswith("__rerank"))
    assert off.rerank_latency_ms == 0
    assert on.rerank_latency_ms >= 0
    assert on.retrieval_latency_ms >= 0


def test_ranking_reports_baseline_overall_and_within_k5() -> None:
    def summary(
        variant_id: str,
        hit_rate: float,
        *,
        top_k: int = 5,
        baseline: bool = False,
    ) -> VariantSummary:
        return VariantSummary(
            variant_id=variant_id,
            top_k=top_k,
            is_baseline=baseline,
            hit_rate=hit_rate,
            mrr=hit_rate,
            evidence_recall=0,
            mean_latency_ms=1,
            mean_context_chars=12345,
        )

    buffer = StringIO()
    render_rankings(
        [
            summary("fixed_512__minilm__k5__off", 0.2, baseline=True),
            summary("recursive_800__e5-small__k5__off", 0.9),
            summary("fixed_512__minilm__k3__off", 0.4, top_k=3),
        ],
        Console(file=buffer, width=240, force_terminal=False),
    )
    text = buffer.getvalue()
    assert "overall rank 3 of 3" in text
    assert "rank within k=5: 2 of 2" in text
    assert "12345" in text
