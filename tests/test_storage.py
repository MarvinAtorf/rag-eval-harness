"""Tests for the chunks table."""

import json
from pathlib import Path

from rag_eval.chunking import Chunk
from rag_eval.config import Variant
from rag_eval.metrics import RetrievalResult
from rag_eval.storage import (
    read_chunks,
    read_retrieval_results,
    start_run,
    write_chunks,
    write_retrieval_results,
    write_variants,
)


def _chunk(index_id: str, start: int, text: str) -> Chunk:
    end = start + len(text)
    return Chunk(
        index_id=index_id,
        chunk_id=f"{index_id}:doc.txt:{start}:{end}",
        doc="doc.txt",
        start_char=start,
        end_char=end,
        text=text,
    )


def test_write_chunks_replaces_an_index(tmp_path: Path) -> None:
    db_path = tmp_path / "results.db"
    write_chunks(db_path, "fixed_512", [_chunk("fixed_512", 0, "alt")])
    write_chunks(
        db_path,
        "fixed_512",
        [_chunk("fixed_512", 0, "neu"), _chunk("fixed_512", 3, "rest")],
    )
    write_chunks(db_path, "semantic", [_chunk("semantic", 0, "bleibt")])

    stored = read_chunks(db_path, "fixed_512")
    assert [chunk.text for chunk in stored] == ["neu", "rest"]
    assert [chunk.text for chunk in read_chunks(db_path, "semantic")] == ["bleibt"]


def test_retrieval_results_round_trip(tmp_path: Path) -> None:
    db_path = tmp_path / "results.db"
    variant = Variant(
        variant_id="fixed_512__minilm__k5__off",
        chunking="fixed_512",
        embedding="minilm",
        top_k=5,
        reranker=False,
        is_baseline=True,
    )
    write_variants(db_path, [variant])
    result = RetrievalResult(
        variant_id=variant.variant_id,
        question_id="q001",
        retrieved_chunk_ids=["c1", "c2"],
        scores=[0.2, 0.4],
        hit=None,
        rank_of_hit=None,
        evidence_recall=None,
        latency_ms=3.5,
        retrieval_latency_ms=2.0,
        rerank_latency_ms=1.5,
        context_chars=42,
    )
    run_id = start_run(db_path, "abc", "retrieval")
    write_retrieval_results(db_path, run_id, [result])
    stored = read_retrieval_results(db_path, run_id)
    assert stored[0]["context_chars"] == 42
    assert stored[0]["hit"] is None
    assert stored[0]["retrieval_latency_ms"] == 2.0
    assert json.loads(stored[0]["retrieved_chunk_ids"]) == ["c1", "c2"]
    assert read_chunks(tmp_path / "missing.db", "fixed_512") == []
