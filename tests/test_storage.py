"""Tests for the chunks table."""

import json
import sqlite3
from pathlib import Path

from rag_eval.chunking import Chunk
from rag_eval.config import Variant
from rag_eval.generation import GenerationResult
from rag_eval.metrics import RetrievalResult
from rag_eval.storage import (
    latest_run_id,
    read_chunks,
    read_chunks_by_ids,
    read_generation_results,
    read_retrieval_results,
    start_run,
    write_chunks,
    write_generation_results,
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


def test_generation_results_round_trip(tmp_path: Path) -> None:
    db_path = tmp_path / "results.db"
    run_id = start_run(db_path, "abc", "retrieval")
    result = GenerationResult(
        run_id=run_id,
        variant_id="fixed_512__minilm__k5__off",
        question_id="q001",
        answer="Nicht im Kontext.",
        refused=True,
        tokens_in=12,
        tokens_out=4,
        cost_usd=0.000125,
        billed_usd=0.0,
        latency_ms=18.5,
        cached=True,
    )
    write_generation_results(db_path, [result])
    stored = read_generation_results(db_path, run_id, result.variant_id)
    assert stored == [result]
    with sqlite3.connect(db_path) as connection:
        columns = connection.execute("PRAGMA table_info(generation_results)")
        names = {row[1] for row in columns}
    assert "refused" in names
    assert "billed_usd" in names
    assert stored[0].faithfulness is None
    assert stored[0].answer_correctness is None
    assert stored[0].judge_reasoning is None
    for name in (
        "faithfulness",
        "answer_relevance",
        "context_recall",
        "answer_correctness",
        "judge_reasoning",
        "judge_cost_usd",
        "judge_billed_usd",
        "judge_cached",
    ):
        assert name in names


def test_judge_columns_are_added_to_an_existing_table(tmp_path: Path) -> None:
    db_path = tmp_path / "results.db"
    with sqlite3.connect(db_path) as connection:
        connection.execute(
            """
            CREATE TABLE generation_results (
                run_id TEXT NOT NULL,
                variant_id TEXT NOT NULL,
                question_id TEXT NOT NULL,
                answer TEXT NOT NULL,
                refused INTEGER NOT NULL,
                tokens_in INTEGER NOT NULL,
                tokens_out INTEGER NOT NULL,
                cost_usd REAL NOT NULL,
                billed_usd REAL NOT NULL,
                latency_ms REAL NOT NULL,
                cached INTEGER NOT NULL,
                PRIMARY KEY (run_id, variant_id, question_id)
            )
            """
        )
        connection.execute(
            """
            INSERT INTO generation_results (
                run_id, variant_id, question_id, answer, refused,
                tokens_in, tokens_out, cost_usd, billed_usd, latency_ms, cached
            )
            VALUES ('run', 'variant', 'q001', 'alt', 0, 1, 2, 0.1, 0.1, 3, 0)
            """
        )
    stored = read_generation_results(db_path, "run", "variant")
    assert stored[0].answer == "alt"
    assert stored[0].faithfulness is None
    with sqlite3.connect(db_path) as connection:
        names = {
            row[1]
            for row in connection.execute("PRAGMA table_info(generation_results)")
        }
    assert "answer_correctness" in names
    assert "judge_reasoning" in names


def test_latest_run_id_uses_newest_timestamp(tmp_path: Path) -> None:
    db_path = tmp_path / "results.db"
    start_run(db_path, "older", "retrieval")
    newer = start_run(db_path, "newer", "retrieval")
    assert latest_run_id(db_path) == newer


def test_read_chunks_by_ids_keeps_requested_order(tmp_path: Path) -> None:
    db_path = tmp_path / "results.db"
    first = _chunk("fixed_512", 0, "alpha")
    second = _chunk("fixed_512", 5, "beta")
    write_chunks(db_path, "fixed_512", [first, second])
    loaded = read_chunks_by_ids(db_path, [second.chunk_id, first.chunk_id])
    assert [chunk.chunk_id for chunk in loaded] == [second.chunk_id, first.chunk_id]
