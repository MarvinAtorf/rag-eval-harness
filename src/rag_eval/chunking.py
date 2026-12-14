"""Chunk documents with registered strategies."""

import math
import re
from collections.abc import Callable

from pydantic import BaseModel, ConfigDict, Field

from rag_eval.config import ChunkingSpec
from rag_eval.ingest import Document

EmbedFn = Callable[[str, list[str]], list[list[float]]]
ChunkFn = Callable[[str, ChunkingSpec, EmbedFn], list[tuple[int, int]]]

_SEPARATORS = ("\n\n", "\n", " ")
_TOKEN = re.compile(r"\n+|[.!?]+[ \t]*|[^\n.!?]+")
_SEPARATOR_TOKEN = re.compile(r"[\n.!? \t]+")


class Chunk(BaseModel):
    """One slice of a cleaned document."""

    model_config = ConfigDict(extra="forbid")

    index_id: str
    chunk_id: str
    doc: str
    start_char: int = Field(ge=0)
    end_char: int = Field(ge=0)
    text: str

    def span_matches(self, document_text: str) -> bool:
        """Return whether ``text`` is the document slice at these offsets."""
        return self.text == document_text[self.start_char : self.end_char]


def chunk_document(
    document: Document,
    spec: ChunkingSpec,
    embed: EmbedFn,
) -> list[Chunk]:
    """Split one document with the strategy named on ``spec``."""
    try:
        chunker = CHUNKERS[spec.strategy]
    except KeyError as exc:
        message = f"unknown chunking strategy: {spec.strategy}"
        raise ValueError(message) from exc
    chunks: list[Chunk] = []
    for start, end in chunker(document.text, spec, embed):
        if end <= start:
            continue
        piece = document.text[start:end]
        chunks.append(
            Chunk(
                index_id=spec.id,
                chunk_id=f"{spec.id}:{document.doc_id}:{start}:{end}",
                doc=document.doc_id,
                start_char=start,
                end_char=end,
                text=piece,
            )
        )
    return chunks


def chunk_fixed(text: str, spec: ChunkingSpec, embed: EmbedFn) -> list[tuple[int, int]]:
    """Cut fixed windows of ``size`` characters with ``overlap``."""
    del embed
    size, overlap = _fixed_params(spec)
    return _windows(text, size, overlap, lambda start: min(start + size, len(text)))


def chunk_recursive(
    text: str,
    spec: ChunkingSpec,
    embed: EmbedFn,
) -> list[tuple[int, int]]:
    """Cut on paragraph, line, then space boundaries inside each window."""
    del embed
    size, overlap, min_cut_ratio = _recursive_params(spec)

    def cut(start: int) -> int:
        return _recursive_end(text, start, size, min_cut_ratio)

    return _windows(text, size, overlap, cut)


def chunk_semantic(
    text: str,
    spec: ChunkingSpec,
    embed: EmbedFn,
) -> list[tuple[int, int]]:
    """Break on high neighbour distance, then enforce min and max size."""
    percentile, min_size, max_size, model_name = _semantic_params(spec)
    spans = sentence_spans(text)
    if len(spans) <= 1:
        return spans
    sentences = [text[start:end] for start, end in spans]
    vectors = [_normalize(vector) for vector in embed(model_name, sentences)]
    distances = [
        _cosine_distance(vectors[index], vectors[index + 1])
        for index in range(len(vectors) - 1)
    ]
    threshold = percentile_linear(distances, percentile)
    groups: list[list[tuple[int, int]]] = [[spans[0]]]
    for index, span in enumerate(spans[1:]):
        if distances[index] > threshold:
            groups.append([span])
        else:
            groups[-1].append(span)
    pieces: list[tuple[int, int]] = []
    for group in groups:
        pieces.extend(_split_group(group, max_size))
    return _merge_small(pieces, min_size)


def sentence_spans(text: str) -> list[tuple[int, int]]:
    """Tile ``text`` with sentences, keeping separators on the preceding sentence."""
    if not text:
        return []
    spans: list[tuple[int, int]] = []
    start: int | None = None
    end: int | None = None
    for match in _TOKEN.finditer(text):
        token = match.group()
        if _SEPARATOR_TOKEN.fullmatch(token):
            if start is None:
                start = match.start()
            end = match.end()
            continue
        if start is not None and end is not None and text[start:end].strip(" \t\n.!?"):
            spans.append((start, end))
            start = match.start()
        elif start is None:
            start = match.start()
        end = match.end()
    if start is not None and end is not None and end > start:
        spans.append((start, end))
    return spans


def percentile_linear(values: list[float], percentile: float) -> float:
    """Linear-interpolation percentile, matching NumPy's default method."""
    ordered = sorted(values)
    if len(ordered) == 1:
        return ordered[0]
    rank = (percentile / 100) * (len(ordered) - 1)
    low = math.floor(rank)
    high = min(low + 1, len(ordered) - 1)
    weight = rank - low
    return ordered[low] * (1 - weight) + ordered[high] * weight


CHUNKERS: dict[str, ChunkFn] = {
    "fixed": chunk_fixed,
    "recursive": chunk_recursive,
    "semantic": chunk_semantic,
}


def _windows(
    text: str,
    size: int,
    overlap: int,
    cut: Callable[[int], int],
) -> list[tuple[int, int]]:
    if not text:
        return []
    spans: list[tuple[int, int]] = []
    start = 0
    while start < len(text):
        end = cut(start)
        if end <= start:
            end = min(start + 1, len(text))
        spans.append((start, end))
        if end >= len(text):
            break
        next_start = end - overlap
        if next_start <= start:
            next_start = end
        start = next_start
    return spans


def _recursive_end(text: str, start: int, size: int, min_cut_ratio: float) -> int:
    limit = min(start + size, len(text))
    if limit == len(text):
        return limit
    search_from = start + math.ceil(min_cut_ratio * size)
    for separator in _SEPARATORS:
        index = text.rfind(separator, search_from, limit)
        if index != -1:
            return index + len(separator)
    return limit


def _split_group(
    sentences: list[tuple[int, int]],
    max_size: int,
) -> list[tuple[int, int]]:
    pieces: list[tuple[int, int]] = []
    buf_start, buf_end = sentences[0]
    for start, end in sentences[1:]:
        if end - buf_start <= max_size:
            buf_end = end
            continue
        pieces.append((buf_start, buf_end))
        buf_start, buf_end = start, end
    pieces.append((buf_start, buf_end))
    return pieces


def _merge_small(spans: list[tuple[int, int]], min_size: int) -> list[tuple[int, int]]:
    if not spans:
        return []
    pending = list(spans)
    merged: list[tuple[int, int]] = []
    index = 0
    while index < len(pending):
        start, end = pending[index]
        if end - start >= min_size or (not merged and index == len(pending) - 1):
            merged.append((start, end))
            index += 1
            continue
        if merged:
            prev_start, _prev_end = merged[-1]
            merged[-1] = (prev_start, end)
            index += 1
            continue
        next_end = pending[index + 1][1]
        pending[index + 1] = (start, next_end)
        index += 1
    return merged


def _normalize(vector: list[float]) -> list[float]:
    norm = math.sqrt(sum(value * value for value in vector))
    if norm == 0:
        return vector
    return [value / norm for value in vector]


def _cosine_distance(left: list[float], right: list[float]) -> float:
    return 1.0 - sum(a * b for a, b in zip(left, right, strict=True))


def _fixed_params(spec: ChunkingSpec) -> tuple[int, int]:
    if spec.size is None or spec.overlap is None:
        raise ValueError(f"{spec.id} is missing fixed chunking parameters")
    return spec.size, spec.overlap


def _recursive_params(spec: ChunkingSpec) -> tuple[int, int, float]:
    if spec.size is None or spec.overlap is None or spec.min_cut_ratio is None:
        raise ValueError(f"{spec.id} is missing recursive chunking parameters")
    return spec.size, spec.overlap, spec.min_cut_ratio


def _semantic_params(spec: ChunkingSpec) -> tuple[float, int, int, str]:
    if (
        spec.breakpoint_percentile is None
        or spec.min_size is None
        or spec.max_size is None
        or spec.embedding_model is None
    ):
        raise ValueError(f"{spec.id} is missing semantic chunking parameters")
    return (
        spec.breakpoint_percentile,
        spec.min_size,
        spec.max_size,
        spec.embedding_model,
    )
