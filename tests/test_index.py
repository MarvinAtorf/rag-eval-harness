"""Tests for index identity and skipping a finished collection."""

from pathlib import Path

from rag_eval.chunking import Chunk
from rag_eval.config import ChunkingSpec, EmbeddingSpec
from rag_eval.index import (
    build_collections,
    collection_is_current,
    collection_name,
    index_config_hash,
)


def test_collection_name_joins_the_strategy_ids() -> None:
    assert collection_name("fixed_512", "minilm") == "fixed_512__minilm"


def test_collection_is_current_requires_count_and_hash() -> None:
    metadata = {"chunk_count": 2, "config_hash": "abc"}
    assert collection_is_current(metadata, 2, "abc")
    assert not collection_is_current(metadata, 3, "abc")
    assert not collection_is_current(metadata, 2, "other")
    assert not collection_is_current(None, 2, "abc")


def test_index_hash_changes_with_the_prefix() -> None:
    chunking = ChunkingSpec(id="fixed_512", strategy="fixed", size=8, overlap=0)
    embedding = EmbeddingSpec(
        id="e5-small",
        model="intfloat/multilingual-e5-small",
        query_prefix="query: ",
        passage_prefix="passage: ",
        normalize=True,
        batch_size=4,
    )
    changed = embedding.model_copy(update={"passage_prefix": ""})
    assert index_config_hash(chunking, embedding) != index_config_hash(
        chunking, changed
    )


def test_build_skips_an_unchanged_collection(tmp_path: Path) -> None:
    calls = {"n": 0}

    def embed(spec: EmbeddingSpec, texts: list[str]) -> list[list[float]]:
        del spec
        calls["n"] += len(texts)
        return [[1.0, 0.0] for _ in texts]

    chunking = ChunkingSpec(id="fixed_512", strategy="fixed", size=8, overlap=0)
    embedding = EmbeddingSpec(
        id="minilm",
        model="toy",
        query_prefix="",
        passage_prefix="passage: ",
        normalize=True,
        batch_size=8,
    )
    chunk = Chunk(
        index_id="fixed_512",
        chunk_id="fixed_512:a.txt:0:4",
        doc="a.txt",
        start_char=0,
        end_char=4,
        text="abcd",
    )
    chunks = {"fixed_512": [chunk]}
    chroma_dir = tmp_path / "chroma"
    build_collections(
        chunks,
        [chunking],
        [embedding],
        chroma_dir=chroma_dir,
        embed=embed,
    )
    build_collections(
        chunks,
        [chunking],
        [embedding],
        chroma_dir=chroma_dir,
        embed=embed,
    )
    assert calls["n"] == 1
