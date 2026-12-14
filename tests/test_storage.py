"""Tests for the chunks table."""

from pathlib import Path

from rag_eval.chunking import Chunk
from rag_eval.storage import read_chunks, write_chunks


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
