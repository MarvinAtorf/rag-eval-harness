"""Cache LLM and embedding calls."""

import hashlib
from pathlib import Path

from diskcache import Cache

from rag_eval.embeddings import encode


def embed_texts(
    model_name: str,
    texts: list[str],
    cache_dir: Path,
) -> list[list[float]]:
    """Return embeddings, reading and writing ``cache_dir`` around model calls."""
    if not texts:
        return []
    cache_dir.mkdir(parents=True, exist_ok=True)
    found: dict[int, list[float]] = {}
    missing_texts: list[str] = []
    missing_indexes: list[int] = []
    with Cache(str(cache_dir)) as cache:
        for index, text in enumerate(texts):
            cached = cache.get(_cache_key(model_name, text))
            if isinstance(cached, list):
                found[index] = cached
            else:
                missing_texts.append(text)
                missing_indexes.append(index)
        if missing_texts:
            encoded = encode(model_name, missing_texts)
            for index, vector, text in zip(
                missing_indexes, encoded, missing_texts, strict=True
            ):
                cache.set(_cache_key(model_name, text), vector)
                found[index] = vector
    return [found[index] for index in range(len(texts))]


def _cache_key(model_name: str, text: str) -> str:
    digest = hashlib.sha256(text.encode()).hexdigest()
    return f"{model_name}:{digest}"
