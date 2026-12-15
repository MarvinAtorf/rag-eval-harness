"""Load embedding models and encode text."""

from functools import lru_cache

from sentence_transformers import SentenceTransformer


def model_is_downloaded(model_name: str) -> bool:
    """Return whether the sentence-transformer files are already on disk."""
    from huggingface_hub import try_to_load_from_cache

    repo_ids = [model_name]
    if "/" not in model_name:
        repo_ids.append(f"sentence-transformers/{model_name}")
    for repo_id in repo_ids:
        resolved = try_to_load_from_cache(repo_id, "modules.json")
        if isinstance(resolved, str):
            return True
    return False


def resolve_device(requested: str) -> str:
    """Resolve ``auto`` to MPS when it is available, otherwise CPU."""
    if requested != "auto":
        return requested
    import torch

    if torch.backends.mps.is_available():
        return "mps"
    return "cpu"


@lru_cache(maxsize=4)
def _load_model(model_name: str, device: str) -> SentenceTransformer:
    return SentenceTransformer(model_name, device=device)


def encode(
    model_name: str,
    texts: list[str],
    *,
    normalize: bool,
    batch_size: int,
    device: str,
) -> list[list[float]]:
    """Encode texts with a sentence-transformer."""
    if not texts:
        return []
    model = _load_model(model_name, device)
    vectors = model.encode(
        texts,
        normalize_embeddings=normalize,
        batch_size=batch_size,
        show_progress_bar=False,
    )
    return [vector.tolist() for vector in vectors]
