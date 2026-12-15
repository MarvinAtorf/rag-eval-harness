"""Build and persist vector indexes."""

import hashlib
import json
import os
from collections.abc import Callable
from pathlib import Path
from typing import Protocol

from rag_eval.chunking import Chunk, EmbedFn, chunk_document
from rag_eval.config import ChunkingSpec, EmbeddingSpec, ExperimentConfig
from rag_eval.ingest import Document
from rag_eval.metrics import ScoredChunk
from rag_eval.storage import read_chunks, write_chunks

os.environ["ANONYMIZED_TELEMETRY"] = "False"

# Chroma rejects very large add requests. This is a client limit, not a metric.
CHROMA_ADD_BATCH = 5000

ProgressFn = Callable[[str, int, int], None]
PassageEmbedFn = Callable[[EmbeddingSpec, list[str]], list[list[float]]]


class _VectorCollection(Protocol):
    """The Chroma operations this module uses."""

    def count(self) -> int: ...

    def add(
        self,
        *,
        ids: list[str],
        embeddings: list[list[float]],
        documents: list[str],
        metadatas: list[dict[str, str | int]],
    ) -> None: ...

    def query(
        self,
        *,
        query_embeddings: list[list[float]],
        n_results: int,
        include: list[str],
    ) -> dict[str, list[list[object]]]: ...


def collection_name(chunking_id: str, embedding_id: str) -> str:
    """Return the persistent collection name for one index."""
    return f"{chunking_id}__{embedding_id}"


def index_config_hash(chunking: ChunkingSpec, embedding: EmbeddingSpec) -> str:
    """Hash the settings that decide whether an index must be rebuilt."""
    payload = {
        "chunking": chunking.model_dump(mode="json"),
        "embedding": embedding.model_dump(mode="json"),
    }
    raw = json.dumps(payload, sort_keys=True, ensure_ascii=False)
    return hashlib.sha256(raw.encode()).hexdigest()


def collection_is_current(
    metadata: dict[str, object] | None,
    chunk_count: int,
    config_hash: str,
) -> bool:
    """Return whether a collection already holds this chunk set and config."""
    if not metadata:
        return False
    return (
        metadata.get("chunk_count") == chunk_count
        and metadata.get("config_hash") == config_hash
    )


def ensure_chunks(
    config: ExperimentConfig,
    documents: list[Document],
    embed: EmbedFn,
) -> dict[str, list[Chunk]]:
    """Load each chunking strategy, building and storing it when none is saved."""
    stored: dict[str, list[Chunk]] = {}
    for spec in config.chunking:
        rows = read_chunks(config.paths.results_db, spec.id)
        if not rows:
            rows = [
                piece
                for document in documents
                for piece in chunk_document(document, spec, embed)
            ]
            write_chunks(config.paths.results_db, spec.id, rows)
        stored[spec.id] = rows
    return stored


def build_collections(
    chunks_by_id: dict[str, list[Chunk]],
    chunking_specs: list[ChunkingSpec],
    embedding_specs: list[EmbeddingSpec],
    *,
    chroma_dir: Path,
    embed: PassageEmbedFn,
    on_progress: ProgressFn | None = None,
) -> object:
    """Create one cosine collection per chunking and embedding pair.

    A collection that already has the same chunk count and config hash is left
    untouched.
    """
    client = open_client(chroma_dir)
    by_chunking = {spec.id: spec for spec in chunking_specs}
    for chunking_id, chunks in chunks_by_id.items():
        chunking = by_chunking[chunking_id]
        for embedding in embedding_specs:
            name = collection_name(chunking_id, embedding.id)
            digest = index_config_hash(chunking, embedding)
            existing = _existing_collection(client, name)
            metadata = dict(existing.metadata or {}) if existing is not None else None
            if collection_is_current(metadata, len(chunks), digest):
                if on_progress is not None:
                    on_progress(name, len(chunks), len(chunks))
                continue
            if existing is not None:
                client.delete_collection(name)
            collection = client.create_collection(
                name=name,
                metadata={
                    "hnsw:space": "cosine",
                    "chunk_count": len(chunks),
                    "config_hash": digest,
                },
            )
            _fill_collection(collection, chunks, embedding, embed, name, on_progress)
    return client


def open_client(chroma_dir: Path) -> object:
    """Open the persistent Chroma directory with telemetry disabled."""
    import chromadb
    from chromadb.config import Settings

    chroma_dir.mkdir(parents=True, exist_ok=True)
    return chromadb.PersistentClient(
        path=str(chroma_dir),
        settings=Settings(anonymized_telemetry=False),
    )


def query_collection(
    collection: _VectorCollection,
    vector: list[float],
    k: int,
) -> list[ScoredChunk]:
    """Return the nearest chunks. Chroma cosine distance is the stored score."""
    count = collection.count()
    if k < 1 or count == 0:
        return []
    found = collection.query(
        query_embeddings=[vector],
        n_results=min(k, count),
        include=["documents", "metadatas", "distances"],
    )
    ids = _column(found, "ids")
    documents = _column(found, "documents")
    metadatas = _column(found, "metadatas")
    distances = _column(found, "distances")
    chunks: list[ScoredChunk] = []
    for index, chunk_id in enumerate(ids):
        meta = metadatas[index] if index < len(metadatas) else {}
        if not isinstance(meta, dict):
            meta = {}
        document = documents[index] if index < len(documents) else ""
        distance = distances[index] if index < len(distances) else 0.0
        chunks.append(
            ScoredChunk(
                chunk_id=str(chunk_id),
                doc=str(meta.get("doc", "")),
                start_char=int(meta.get("start_char", 0)),
                end_char=int(meta.get("end_char", 0)),
                text=document if isinstance(document, str) else "",
                score=float(distance) if isinstance(distance, int | float) else 0.0,
            )
        )
    return chunks


def _fill_collection(
    collection: _VectorCollection,
    chunks: list[Chunk],
    embedding: EmbeddingSpec,
    embed: PassageEmbedFn,
    name: str,
    on_progress: ProgressFn | None,
) -> None:
    total = len(chunks)
    vectors: list[list[float]] = []
    done = 0
    step = embedding.batch_size
    for start in range(0, total, step):
        batch = chunks[start : start + step]
        texts = [embedding.passage_prefix + chunk.text for chunk in batch]
        vectors.extend(embed(embedding, texts))
        done += len(batch)
        if on_progress is not None:
            on_progress(name, done, total)
    for start in range(0, total, CHROMA_ADD_BATCH):
        stop = start + CHROMA_ADD_BATCH
        group = chunks[start:stop]
        collection.add(
            ids=[chunk.chunk_id for chunk in group],
            embeddings=vectors[start:stop],
            documents=[chunk.text for chunk in group],
            metadatas=[
                {
                    "doc": chunk.doc,
                    "start_char": chunk.start_char,
                    "end_char": chunk.end_char,
                }
                for chunk in group
            ],
        )


def _existing_collection(client: object, name: str) -> object | None:
    import chromadb

    getter = getattr(client, "get_collection")
    try:
        return getter(name)
    except chromadb.errors.NotFoundError:
        return None


def _column(payload: dict[str, list[list[object]]], key: str) -> list[object]:
    rows = payload.get(key) or []
    if not rows:
        return []
    return list(rows[0])
