"""Retrieve and rerank chunks for a query."""

import time
from collections.abc import Callable
from functools import lru_cache

from sentence_transformers import CrossEncoder

from rag_eval.config import EmbeddingSpec, Variant
from rag_eval.metrics import RetrievalResult, ScoredChunk, score_question
from rag_eval.testset import TestItem

SearchFn = Callable[[str, list[float], int], list[ScoredChunk]]
RerankFn = Callable[[str, list[str]], list[float]]
EmbedQueryFn = Callable[[EmbeddingSpec, str], list[float]]


def slice_ranked(chunks: list[ScoredChunk], k: int) -> list[ScoredChunk]:
    """Keep the first ``k`` chunks of an already ranked list."""
    return chunks[:k]


def rerank_chunks(
    query: str,
    chunks: list[ScoredChunk],
    score_passages: RerankFn,
) -> tuple[list[ScoredChunk], float]:
    """Order chunks by descending cross-encoder score and return the elapsed ms."""
    if not chunks:
        return [], 0.0
    started = time.perf_counter()
    scores = score_passages(query, [chunk.text for chunk in chunks])
    elapsed_ms = (time.perf_counter() - started) * 1000
    ordered = [
        chunk.model_copy(update={"score": float(score)})
        for chunk, score in zip(chunks, scores, strict=True)
    ]
    ordered.sort(key=lambda chunk: chunk.score, reverse=True)
    return ordered, elapsed_ms


def collect_results(
    items: list[TestItem],
    variants: list[Variant],
    embeddings: list[EmbeddingSpec],
    chunking_ids: list[str],
    *,
    embed_query: EmbedQueryFn,
    search: SearchFn,
    rerank: RerankFn,
    k_max: int,
    k_max_with_reranker: int,
    threshold: float,
) -> list[RetrievalResult]:
    """Search each collection once per limit, then slice every top-k variant.

    The reranker-off variants share the ``k_max`` search. The reranker-on
    variants share one wider search and one cross-encoder pass.
    """
    by_key = {
        (variant.chunking, variant.embedding, variant.top_k, variant.reranker): variant
        for variant in variants
    }
    embedding_by_id = {spec.id: spec for spec in embeddings}
    top_ks = sorted({variant.top_k for variant in variants})
    _warm_up(embeddings, embed_query, rerank)
    results: list[RetrievalResult] = []
    for item in items:
        for embedding_id, spec in embedding_by_id.items():
            vector = embed_query(spec, spec.query_prefix + item.question)
            for chunking_id in chunking_ids:
                name = f"{chunking_id}__{embedding_id}"
                plain, plain_ms = _timed_search(search, name, vector, k_max)
                wide, wide_ms = _timed_search(search, name, vector, k_max_with_reranker)
                reranked, rerank_ms = rerank_chunks(item.question, wide, rerank)
                for top_k in top_ks:
                    off = by_key.get((chunking_id, embedding_id, top_k, False))
                    if off is not None:
                        results.append(
                            score_question(
                                slice_ranked(plain, top_k),
                                item,
                                off.variant_id,
                                threshold,
                                retrieval_latency_ms=plain_ms,
                                rerank_latency_ms=0.0,
                            )
                        )
                    on = by_key.get((chunking_id, embedding_id, top_k, True))
                    if on is not None:
                        results.append(
                            score_question(
                                slice_ranked(reranked, top_k),
                                item,
                                on.variant_id,
                                threshold,
                                retrieval_latency_ms=wide_ms,
                                rerank_latency_ms=rerank_ms,
                            )
                        )
    return results


@lru_cache(maxsize=2)
def _load_cross_encoder(model_name: str, device: str) -> CrossEncoder:
    return CrossEncoder(model_name, device=device)


def cross_encode(
    model_name: str,
    query: str,
    passages: list[str],
    *,
    device: str,
) -> list[float]:
    """Score query/passage pairs with the configured cross-encoder."""
    if not passages:
        return []
    model = _load_cross_encoder(model_name, device)
    scores = model.predict([(query, passage) for passage in passages])
    return [float(score) for score in scores]


RERANKERS: dict[str, Callable[..., list[float]]] = {"cross-encoder": cross_encode}


def _warm_up(
    embeddings: list[EmbeddingSpec],
    embed_query: EmbedQueryFn,
    rerank: RerankFn,
) -> None:
    """Load each encoder and the reranker before any timed call."""
    loaded: set[str] = set()
    for spec in embeddings:
        if spec.model in loaded:
            continue
        loaded.add(spec.model)
        embed_query(spec, f"{spec.query_prefix}warmup")
    rerank("warmup", ["warmup"])


def _timed_search(
    search: SearchFn,
    name: str,
    vector: list[float],
    k: int,
) -> tuple[list[ScoredChunk], float]:
    started = time.perf_counter()
    found = search(name, vector, k)
    return found, (time.perf_counter() - started) * 1000
