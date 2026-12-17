"""Persist runs and results in SQLite."""

from __future__ import annotations

import json
import sqlite3
import subprocess
from collections.abc import Iterator
from contextlib import contextmanager
from datetime import UTC, datetime
from pathlib import Path
from typing import TYPE_CHECKING
from uuid import uuid4

from pydantic import BaseModel, ConfigDict, Field

from rag_eval.chunking import Chunk
from rag_eval.config import Variant
from rag_eval.metrics import RetrievalResult

if TYPE_CHECKING:
    from rag_eval.generation import GenerationResult
    from rag_eval.judge import JudgeResult

_CREATE_CHUNKS = """
CREATE TABLE IF NOT EXISTS chunks (
    index_id TEXT NOT NULL,
    chunk_id TEXT PRIMARY KEY,
    doc TEXT NOT NULL,
    start_char INTEGER NOT NULL,
    end_char INTEGER NOT NULL,
    text TEXT NOT NULL
)
"""

_CREATE_RUNS = """
CREATE TABLE IF NOT EXISTS runs (
    run_id TEXT PRIMARY KEY,
    timestamp TEXT NOT NULL,
    config_hash TEXT NOT NULL,
    git_commit TEXT NOT NULL,
    notes TEXT NOT NULL,
    selected_variants TEXT
)
"""

_CREATE_VARIANTS = """
CREATE TABLE IF NOT EXISTS variants (
    variant_id TEXT PRIMARY KEY,
    chunking TEXT NOT NULL,
    embedding TEXT NOT NULL,
    top_k INTEGER NOT NULL,
    reranker INTEGER NOT NULL,
    is_baseline INTEGER NOT NULL
)
"""

_CREATE_RETRIEVAL = """
CREATE TABLE IF NOT EXISTS retrieval_results (
    run_id TEXT NOT NULL,
    variant_id TEXT NOT NULL,
    question_id TEXT NOT NULL,
    retrieved_chunk_ids TEXT NOT NULL,
    scores TEXT NOT NULL,
    hit INTEGER,
    rank_of_hit INTEGER,
    latency_ms REAL NOT NULL,
    retrieval_latency_ms REAL NOT NULL,
    rerank_latency_ms REAL NOT NULL,
    context_chars INTEGER NOT NULL,
    PRIMARY KEY (run_id, variant_id, question_id)
)
"""

_CREATE_GENERATION = """
CREATE TABLE IF NOT EXISTS generation_results (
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
    faithfulness REAL,
    answer_relevance REAL,
    context_recall REAL,
    answer_correctness REAL,
    judge_reasoning TEXT,
    judge_tokens_in INTEGER,
    judge_tokens_out INTEGER,
    judge_cost_usd REAL,
    judge_billed_usd REAL,
    judge_latency_ms REAL,
    judge_cached INTEGER,
    judge_config_hash TEXT,
    PRIMARY KEY (run_id, variant_id, question_id)
)
"""

DEMO_TABLES: tuple[str, ...] = (
    "runs",
    "retrieval_results",
    "generation_results",
    "chunks",
)
_RUN_SCOPED_DEMO_TABLES = frozenset({"runs", "retrieval_results", "generation_results"})

_JUDGE_COLUMNS: tuple[tuple[str, str], ...] = (
    ("faithfulness", "REAL"),
    ("answer_relevance", "REAL"),
    ("context_recall", "REAL"),
    ("answer_correctness", "REAL"),
    ("judge_reasoning", "TEXT"),
    ("judge_tokens_in", "INTEGER"),
    ("judge_tokens_out", "INTEGER"),
    ("judge_cost_usd", "REAL"),
    ("judge_billed_usd", "REAL"),
    ("judge_latency_ms", "REAL"),
    ("judge_cached", "INTEGER"),
    ("judge_config_hash", "TEXT"),
)


def write_chunks(db_path: Path, index_id: str, chunks: list[Chunk]) -> None:
    """Replace every stored chunk for ``index_id``."""
    db_path.parent.mkdir(parents=True, exist_ok=True)
    rows = [
        (
            chunk.index_id,
            chunk.chunk_id,
            chunk.doc,
            chunk.start_char,
            chunk.end_char,
            chunk.text,
        )
        for chunk in chunks
    ]
    with sqlite3.connect(db_path) as connection:
        connection.execute(_CREATE_CHUNKS)
        connection.execute("DELETE FROM chunks WHERE index_id = ?", (index_id,))
        connection.executemany(
            """
            INSERT INTO chunks (index_id, chunk_id, doc, start_char, end_char, text)
            VALUES (?, ?, ?, ?, ?, ?)
            """,
            rows,
        )


def read_chunks(db_path: Path, index_id: str) -> list[Chunk]:
    """Load chunks for one index, ordered by document and offset."""
    if not db_path.exists():
        return []
    with sqlite3.connect(db_path) as connection:
        connection.row_factory = sqlite3.Row
        if not _table_exists(connection, "chunks"):
            return []
        cursor = connection.execute(
            """
            SELECT index_id, chunk_id, doc, start_char, end_char, text
            FROM chunks
            WHERE index_id = ?
            ORDER BY doc, start_char, end_char
            """,
            (index_id,),
        )
        return [Chunk.model_validate(dict(row)) for row in cursor]


def start_run(db_path: Path, config_hash: str, notes: str) -> str:
    """Insert a run row and return its id."""
    run_id = uuid4().hex
    timestamp = datetime.now(UTC).isoformat()
    with _connect(db_path) as connection:
        connection.execute(
            """
            INSERT INTO runs (run_id, timestamp, config_hash, git_commit, notes)
            VALUES (?, ?, ?, ?, ?)
            """,
            (run_id, timestamp, config_hash, current_git_commit(), notes),
        )
    return run_id


def write_variants(db_path: Path, variants: list[Variant]) -> None:
    """Insert or replace every variant definition."""
    rows = [
        (
            variant.variant_id,
            variant.chunking,
            variant.embedding,
            variant.top_k,
            int(variant.reranker),
            int(variant.is_baseline),
        )
        for variant in variants
    ]
    with _connect(db_path) as connection:
        connection.executemany(
            """
            INSERT INTO variants (
                variant_id, chunking, embedding, top_k, reranker, is_baseline
            )
            VALUES (?, ?, ?, ?, ?, ?)
            ON CONFLICT(variant_id) DO UPDATE SET
                chunking = excluded.chunking,
                embedding = excluded.embedding,
                top_k = excluded.top_k,
                reranker = excluded.reranker,
                is_baseline = excluded.is_baseline
            """,
            rows,
        )


def write_retrieval_results(
    db_path: Path,
    run_id: str,
    results: list[RetrievalResult],
) -> None:
    """Store one retrieval row per variant and question."""
    rows = [
        (
            run_id,
            result.variant_id,
            result.question_id,
            json.dumps(result.retrieved_chunk_ids),
            json.dumps(result.scores),
            None if result.hit is None else int(result.hit),
            result.rank_of_hit,
            result.latency_ms,
            result.retrieval_latency_ms,
            result.rerank_latency_ms,
            result.context_chars,
        )
        for result in results
    ]
    with _connect(db_path) as connection:
        connection.executemany(
            """
            INSERT INTO retrieval_results (
                run_id, variant_id, question_id, retrieved_chunk_ids, scores,
                hit, rank_of_hit, latency_ms, retrieval_latency_ms,
                rerank_latency_ms, context_chars
            )
            VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            rows,
        )


def write_generation_results(db_path: Path, results: list[GenerationResult]) -> None:
    """Insert or replace one generation row per question.

    Replacing a row clears judge columns. Judge scores are written separately.
    """
    rows = [
        (
            result.run_id,
            result.variant_id,
            result.question_id,
            result.answer,
            int(result.refused),
            result.tokens_in,
            result.tokens_out,
            result.cost_usd,
            result.billed_usd,
            result.latency_ms,
            int(result.cached),
        )
        for result in results
    ]
    with _connect(db_path) as connection:
        connection.executemany(
            """
            INSERT OR REPLACE INTO generation_results (
                run_id, variant_id, question_id, answer, refused,
                tokens_in, tokens_out, cost_usd, billed_usd, latency_ms, cached
            )
            VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            rows,
        )


def write_judge_results(
    db_path: Path,
    results: list[JudgeResult],
    *,
    judge_config_hash: str,
) -> None:
    """Store judge scores and the config hash that produced them.

    The hash is written in the same update as the scores. Callers pass the
    hash of the config that just produced these scores.
    """
    with _connect(db_path) as connection:
        for result in results:
            key = (result.run_id, result.variant_id, result.question_id)
            found = connection.execute(
                """
                SELECT 1 FROM generation_results
                WHERE run_id = ? AND variant_id = ? AND question_id = ?
                """,
                key,
            ).fetchone()
            if found is None:
                message = (
                    f"no generation row for {result.question_id} in run {result.run_id}"
                )
                raise ValueError(message)
            connection.execute(
                """
                UPDATE generation_results SET
                    faithfulness = ?,
                    answer_relevance = ?,
                    context_recall = ?,
                    answer_correctness = ?,
                    judge_reasoning = ?,
                    judge_tokens_in = ?,
                    judge_tokens_out = ?,
                    judge_cost_usd = ?,
                    judge_billed_usd = ?,
                    judge_latency_ms = ?,
                    judge_cached = ?,
                    judge_config_hash = ?
                WHERE run_id = ? AND variant_id = ? AND question_id = ?
                """,
                (
                    result.faithfulness,
                    result.answer_relevance,
                    result.context_recall,
                    result.answer_correctness,
                    result.judge_reasoning,
                    result.judge_tokens_in,
                    result.judge_tokens_out,
                    result.judge_cost_usd,
                    result.judge_billed_usd,
                    result.judge_latency_ms,
                    int(result.judge_cached),
                    judge_config_hash,
                    *key,
                ),
            )


def read_generation_results(
    db_path: Path,
    run_id: str,
    variant_id: str,
) -> list[GenerationResult]:
    """Load stored answers for one variant in a run."""
    from rag_eval.generation import GenerationResult

    if not db_path.exists():
        return []
    with sqlite3.connect(db_path) as connection:
        connection.row_factory = sqlite3.Row
        if not _table_exists(connection, "generation_results"):
            return []
        _ensure_judge_columns(connection)
        cursor = connection.execute(
            """
            SELECT run_id, variant_id, question_id, answer, refused,
                   tokens_in, tokens_out, cost_usd, billed_usd, latency_ms, cached,
                   faithfulness, answer_relevance, context_recall, answer_correctness,
                   judge_reasoning, judge_tokens_in, judge_tokens_out, judge_cost_usd,
                   judge_billed_usd, judge_latency_ms, judge_cached,
                   judge_config_hash
            FROM generation_results
            WHERE run_id = ? AND variant_id = ?
            ORDER BY question_id
            """,
            (run_id, variant_id),
        )
        return [
            GenerationResult(
                run_id=row["run_id"],
                variant_id=row["variant_id"],
                question_id=row["question_id"],
                answer=row["answer"],
                refused=bool(row["refused"]),
                tokens_in=row["tokens_in"],
                tokens_out=row["tokens_out"],
                cost_usd=row["cost_usd"],
                billed_usd=row["billed_usd"],
                latency_ms=row["latency_ms"],
                cached=bool(row["cached"]),
                faithfulness=row["faithfulness"],
                answer_relevance=row["answer_relevance"],
                context_recall=row["context_recall"],
                answer_correctness=row["answer_correctness"],
                judge_reasoning=row["judge_reasoning"],
                judge_tokens_in=row["judge_tokens_in"],
                judge_tokens_out=row["judge_tokens_out"],
                judge_cost_usd=row["judge_cost_usd"],
                judge_billed_usd=row["judge_billed_usd"],
                judge_latency_ms=row["judge_latency_ms"],
                judge_cached=(
                    None if row["judge_cached"] is None else bool(row["judge_cached"])
                ),
                judge_config_hash=row["judge_config_hash"],
            )
            for row in cursor
        ]


def read_chunks_by_ids(db_path: Path, chunk_ids: list[str]) -> list[Chunk]:
    """Load chunks in the given order. Missing ids raise."""
    if not chunk_ids:
        return []
    if not db_path.exists():
        missing = ", ".join(chunk_ids)
        raise ValueError(f"missing chunks: {missing}")
    with sqlite3.connect(db_path) as connection:
        connection.row_factory = sqlite3.Row
        if not _table_exists(connection, "chunks"):
            missing = ", ".join(chunk_ids)
            raise ValueError(f"missing chunks: {missing}")
        placeholders = ", ".join("?" for _ in chunk_ids)
        cursor = connection.execute(
            f"""
            SELECT index_id, chunk_id, doc, start_char, end_char, text
            FROM chunks
            WHERE chunk_id IN ({placeholders})
            """,
            chunk_ids,
        )
        by_id = {row["chunk_id"]: Chunk.model_validate(dict(row)) for row in cursor}
    missing_ids = [chunk_id for chunk_id in chunk_ids if chunk_id not in by_id]
    if missing_ids:
        missing = ", ".join(missing_ids)
        raise ValueError(f"missing chunks: {missing}")
    return [by_id[chunk_id] for chunk_id in chunk_ids]


class StoredRun(BaseModel):
    """One row from the runs table."""

    model_config = ConfigDict(extra="forbid")

    run_id: str
    timestamp: str
    config_hash: str
    git_commit: str
    notes: str
    selected_variants: list[str] = Field(default_factory=list)


def latest_run_id(db_path: Path) -> str:
    """Return the run with the newest timestamp."""
    return latest_run(db_path).run_id


def export_demo_database(source: Path, destination: Path) -> int:
    """Copy the latest run into a database the dashboard can open.

    Keeps the tables the app reads: runs, retrieval results, generation
    results, and chunks. Run-scoped tables keep the latest run. Every chunk
    is copied, because the chunk viewer is not scoped to a run. Returns the
    vacuumed file size in bytes.
    """
    if destination.resolve() == source.resolve():
        raise ValueError("demo database must differ from the results database")
    run_id = latest_run_id(source)
    destination.parent.mkdir(parents=True, exist_ok=True)
    _remove_sqlite_files(destination)
    connection = sqlite3.connect(destination)
    connection.isolation_level = None
    try:
        connection.execute("ATTACH DATABASE ? AS src", (str(source),))
        for table in DEMO_TABLES:
            _require_identifier(table)
            row = connection.execute(
                """
                SELECT sql FROM src.sqlite_master
                WHERE type = 'table' AND name = ?
                """,
                (table,),
            ).fetchone()
            if row is None or row[0] is None:
                raise ValueError(f"missing table {table} in {source}")
            connection.execute(row[0])
            if table in _RUN_SCOPED_DEMO_TABLES:
                connection.execute(
                    f"INSERT INTO {table} SELECT * FROM src.{table} WHERE run_id = ?",
                    (run_id,),
                )
            else:
                connection.execute(f"INSERT INTO {table} SELECT * FROM src.{table}")
        connection.execute("DETACH DATABASE src")
        connection.execute("VACUUM")
    except Exception:
        connection.close()
        _remove_sqlite_files(destination)
        raise
    connection.close()
    return destination.stat().st_size


def latest_run(db_path: Path) -> StoredRun:
    """Return the run with the newest timestamp."""
    if not db_path.exists():
        raise ValueError(f"no runs in {db_path}")
    with _open(db_path) as connection:
        if not _table_exists(connection, "runs"):
            raise ValueError(f"no runs in {db_path}")
        _ensure_run_columns(connection)
        connection.row_factory = sqlite3.Row
        row = connection.execute(
            """
            SELECT run_id, timestamp, config_hash, git_commit, notes, selected_variants
            FROM runs
            ORDER BY timestamp DESC
            LIMIT 1
            """
        ).fetchone()
    if row is None:
        raise ValueError(f"no runs in {db_path}")
    raw_variants = row["selected_variants"]
    selected = json.loads(raw_variants) if isinstance(raw_variants, str) else []
    if not isinstance(selected, list):
        selected = []
    return StoredRun(
        run_id=row["run_id"],
        timestamp=row["timestamp"],
        config_hash=row["config_hash"],
        git_commit=row["git_commit"],
        notes=row["notes"],
        selected_variants=[str(item) for item in selected],
    )


def set_run_config_hash(db_path: Path, run_id: str, config_hash: str) -> None:
    """Store the retrieval hash used to decide whether this run can be reused."""
    with _connect(db_path) as connection:
        cursor = connection.execute(
            "UPDATE runs SET config_hash = ? WHERE run_id = ?",
            (config_hash, run_id),
        )
        if cursor.rowcount != 1:
            raise ValueError(f"no run {run_id}")


def record_run_selection(db_path: Path, run_id: str, variant_ids: list[str]) -> None:
    """Store the judged variant ids and the commit that selected them."""
    payload = json.dumps(variant_ids, ensure_ascii=False)
    with _connect(db_path) as connection:
        cursor = connection.execute(
            """
            UPDATE runs
            SET selected_variants = ?, git_commit = ?
            WHERE run_id = ?
            """,
            (payload, current_git_commit(), run_id),
        )
        if cursor.rowcount != 1:
            raise ValueError(f"no run {run_id}")


def retrieval_is_complete(
    db_path: Path,
    run_id: str,
    variant_ids: list[str],
    question_ids: list[str],
) -> bool:
    """Return whether the run has one retrieval row for every variant and question."""
    if not variant_ids or not question_ids or not db_path.exists():
        return False
    with _open(db_path) as connection:
        if not _table_exists(connection, "retrieval_results"):
            return False
        rows = connection.execute(
            """
            SELECT variant_id, question_id
            FROM retrieval_results
            WHERE run_id = ?
            """,
            (run_id,),
        ).fetchall()
    found = {(str(variant_id), str(question_id)) for variant_id, question_id in rows}
    expected = {
        (variant_id, question_id)
        for variant_id in variant_ids
        for question_id in question_ids
    }
    return found == expected


def generated_question_ids(db_path: Path, run_id: str, variant_id: str) -> set[str]:
    """Return question ids that already have an answer row."""
    if not db_path.exists():
        return set()
    with _open(db_path) as connection:
        if not _table_exists(connection, "generation_results"):
            return set()
        rows = connection.execute(
            """
            SELECT question_id FROM generation_results
            WHERE run_id = ? AND variant_id = ?
            """,
            (run_id, variant_id),
        ).fetchall()
    return {str(row[0]) for row in rows}


def judged_question_ids(
    db_path: Path,
    run_id: str,
    variant_id: str,
    judge_config_hash: str,
) -> set[str]:
    """Return questions whose scores were stored for this judge config."""
    if not db_path.exists():
        return set()
    with _open(db_path) as connection:
        if not _table_exists(connection, "generation_results"):
            return set()
        _ensure_judge_columns(connection)
        rows = connection.execute(
            """
            SELECT question_id FROM generation_results
            WHERE run_id = ? AND variant_id = ?
              AND judge_config_hash = ? AND answer_correctness IS NOT NULL
            """,
            (run_id, variant_id, judge_config_hash),
        ).fetchall()
    return {str(row[0]) for row in rows}


def mean_true_costs(db_path: Path) -> tuple[float | None, float | None]:
    """Return the mean true generation cost and the mean true judge-call cost.

    Judge rows that never called the model are left out of the judge mean.
    """
    if not db_path.exists():
        return None, None
    with _open(db_path) as connection:
        if not _table_exists(connection, "generation_results"):
            return None, None
        _ensure_judge_columns(connection)
        generation = connection.execute(
            "SELECT AVG(cost_usd) FROM generation_results"
        ).fetchone()
        judge = connection.execute(
            """
            SELECT AVG(judge_cost_usd) FROM generation_results
            WHERE judge_tokens_in > 0
            """
        ).fetchone()
    return _mean(generation), _mean(judge)


def read_retrieval_results(db_path: Path, run_id: str) -> list[sqlite3.Row]:
    """Load stored retrieval rows for one run."""
    with sqlite3.connect(db_path) as connection:
        connection.row_factory = sqlite3.Row
        return list(
            connection.execute(
                """
                SELECT run_id, variant_id, question_id, retrieved_chunk_ids,
                       scores, hit, rank_of_hit, latency_ms, retrieval_latency_ms,
                       rerank_latency_ms, context_chars
                FROM retrieval_results
                WHERE run_id = ?
                ORDER BY variant_id, question_id
                """,
                (run_id,),
            )
        )


def current_git_commit() -> str:
    """Return the current commit, or ``unknown`` when git is unavailable."""
    try:
        return subprocess.check_output(
            ["git", "rev-parse", "HEAD"],
            text=True,
            stderr=subprocess.DEVNULL,
        ).strip()
    except (subprocess.CalledProcessError, FileNotFoundError):
        return "unknown"


def _require_identifier(name: str) -> None:
    if not name.isidentifier():
        raise ValueError(f"unsafe sql identifier {name}")


def _remove_sqlite_files(path: Path) -> None:
    for suffix in ("", "-wal", "-shm"):
        candidate = Path(f"{path}{suffix}")
        if candidate.is_file():
            candidate.unlink()


def _mean(row: tuple[object, ...] | None) -> float | None:
    if row is None or row[0] is None:
        return None
    return float(row[0])


def _open(db_path: Path) -> sqlite3.Connection:
    connection = sqlite3.connect(db_path, timeout=30.0)
    connection.execute("PRAGMA journal_mode=WAL")
    return connection


@contextmanager
def _connect(db_path: Path) -> Iterator[sqlite3.Connection]:
    db_path.parent.mkdir(parents=True, exist_ok=True)
    connection = _open(db_path)
    try:
        connection.execute(_CREATE_CHUNKS)
        connection.execute(_CREATE_RUNS)
        connection.execute(_CREATE_VARIANTS)
        connection.execute(_CREATE_RETRIEVAL)
        connection.execute(_CREATE_GENERATION)
        _ensure_run_columns(connection)
        _ensure_judge_columns(connection)
        yield connection
        connection.commit()
    finally:
        connection.close()


def _ensure_run_columns(connection: sqlite3.Connection) -> None:
    """Add selection storage to a runs table created before M6."""
    if not _table_exists(connection, "runs"):
        return
    present = {row[1] for row in connection.execute("PRAGMA table_info(runs)")}
    if "selected_variants" not in present:
        connection.execute("ALTER TABLE runs ADD COLUMN selected_variants TEXT")


def _ensure_judge_columns(connection: sqlite3.Connection) -> None:
    """Add judge columns to a generation table created before M5."""
    if not _table_exists(connection, "generation_results"):
        connection.execute(_CREATE_GENERATION)
        return
    present = {
        row[1] for row in connection.execute("PRAGMA table_info(generation_results)")
    }
    for name, column_type in _JUDGE_COLUMNS:
        if name not in present:
            connection.execute(
                f"ALTER TABLE generation_results ADD COLUMN {name} {column_type}"
            )


def _table_exists(connection: sqlite3.Connection, name: str) -> bool:
    row = connection.execute(
        "SELECT 1 FROM sqlite_master WHERE type = 'table' AND name = ?",
        (name,),
    ).fetchone()
    return row is not None
