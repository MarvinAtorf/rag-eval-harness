"""Tests for offset-preserving chunking."""

from rag_eval.chunking import Chunk, chunk_document, sentence_spans
from rag_eval.config import ChunkingSpec
from rag_eval.ingest import Document


def _document(text: str) -> Document:
    return Document(doc_id="doc.txt", text=text)


def _assert_offsets_and_coverage(document: Document, chunks: list[Chunk]) -> None:
    assert chunks
    covered: set[int] = set()
    for chunk in chunks:
        assert chunk.span_matches(document.text)
        covered.update(range(chunk.start_char, chunk.end_char))
    assert covered == set(range(len(document.text)))


def test_fixed_windows_cover_with_and_without_overlap() -> None:
    text = "a" * 1000
    plain = chunk_document(
        _document(text),
        ChunkingSpec(id="fixed", strategy="fixed", size=400, overlap=0),
        _unused_embed,
    )
    _assert_offsets_and_coverage(_document(text), plain)
    assert [(chunk.start_char, chunk.end_char) for chunk in plain] == [
        (0, 400),
        (400, 800),
        (800, 1000),
    ]

    overlapped = chunk_document(
        _document(text),
        ChunkingSpec(id="fixed", strategy="fixed", size=400, overlap=50),
        _unused_embed,
    )
    _assert_offsets_and_coverage(_document(text), overlapped)
    starts = [chunk.start_char for chunk in overlapped]
    ends = [chunk.end_char for chunk in overlapped]
    assert starts[0] == 0
    for end, start in zip(ends[:-1], starts[1:], strict=True):
        assert start == end - 50


def test_fixed_short_text_is_one_chunk() -> None:
    document = _document("kurz")
    chunks = chunk_document(
        document,
        ChunkingSpec(id="fixed", strategy="fixed", size=512, overlap=0),
        _unused_embed,
    )
    assert len(chunks) == 1
    assert chunks[0].text == "kurz"
    _assert_offsets_and_coverage(document, chunks)


def test_recursive_ignores_paragraph_breaks_before_min_cut_ratio() -> None:
    text = ("a" * 10) + "\n\n" + ("b" * 58) + "\n\n" + ("c" * 200)
    document = _document(text)
    chunks = chunk_document(
        document,
        ChunkingSpec(
            id="recursive",
            strategy="recursive",
            size=100,
            overlap=0,
            min_cut_ratio=0.5,
        ),
        _unused_embed,
    )
    _assert_offsets_and_coverage(document, chunks)
    assert chunks[0].end_char == 72
    assert chunks[0].text.endswith("\n\n")
    assert chunks[1].start_char == 72


def test_sentence_spans_tile_the_document() -> None:
    text = "Erster Satz. Zweiter Satz.\n\nDritter Satz."
    spans = sentence_spans(text)
    assert spans[0][0] == 0
    assert spans[-1][1] == len(text)
    for (start, end), (next_start, _next_end) in zip(spans, spans[1:]):
        assert end == next_start
    assert "".join(text[start:end] for start, end in spans) == text


def test_semantic_percentile_split_respects_max_size_and_tiles() -> None:
    text = (_sentence("a") * 6) + (_sentence("b") * 6)
    document = _document(text)
    chunks = chunk_document(document, _semantic_spec(percentile=90), _two_cluster_embed)
    _assert_offsets_and_coverage(document, chunks)
    assert [len(chunk.text) for chunk in chunks] == [1000, 500, 1000, 500]
    for left, right in zip(chunks, chunks[1:]):
        assert right.start_char == left.end_char


def test_semantic_merges_chunks_below_min_size() -> None:
    text = (
        ("a" * 298) + ". " + ("c" * 48) + ". " + ("b" * 298) + ". " + ("b" * 298) + ". "
    )
    document = _document(text)
    chunks = chunk_document(document, _semantic_spec(percentile=0), _marker_embed)
    _assert_offsets_and_coverage(document, chunks)
    assert [len(chunk.text) for chunk in chunks] == [300, 650]


def test_semantic_keeps_a_single_sentence_above_max_size() -> None:
    document = _document(("a" * 1500) + ".")
    chunks = chunk_document(document, _semantic_spec(percentile=90), _unused_embed)
    assert len(chunks) == 1
    assert len(chunks[0].text) == 1501
    _assert_offsets_and_coverage(document, chunks)


def _sentence(char: str) -> str:
    return (char * 248) + ". "


def _semantic_spec(percentile: float) -> ChunkingSpec:
    return ChunkingSpec(
        id="semantic",
        strategy="semantic",
        breakpoint_percentile=percentile,
        min_size=200,
        max_size=1000,
        embedding_model="fake",
    )


def _unused_embed(model_name: str, texts: list[str]) -> list[list[float]]:
    del model_name
    return [[1.0, 0.0] for _text in texts]


def _two_cluster_embed(model_name: str, texts: list[str]) -> list[list[float]]:
    del model_name
    return [[0.0, 1.0] if "b" in text else [1.0, 0.0] for text in texts]


def _marker_embed(model_name: str, texts: list[str]) -> list[list[float]]:
    del model_name
    return [[0.0, 1.0] if text.startswith("c") else [1.0, 0.0] for text in texts]
