"""Persist runs and results in SQLite."""

import sqlite3
from pathlib import Path

from rag_eval.chunking import Chunk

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
    with sqlite3.connect(db_path) as connection:
        connection.row_factory = sqlite3.Row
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
