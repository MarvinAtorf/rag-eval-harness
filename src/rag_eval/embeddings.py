"""Load embedding models and encode text."""

from functools import lru_cache

from sentence_transformers import SentenceTransformer


@lru_cache(maxsize=4)
def _load_model(model_name: str) -> SentenceTransformer:
    return SentenceTransformer(model_name)


def encode(model_name: str, texts: list[str]) -> list[list[float]]:
    """Encode texts with a sentence-transformer. Vectors are L2-normalized."""
    if not texts:
        return []
    model = _load_model(model_name)
    vectors = model.encode(texts, normalize_embeddings=True)
    return [vector.tolist() for vector in vectors]
