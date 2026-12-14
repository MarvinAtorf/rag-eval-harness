"""Load and clean source documents."""

import re
from pathlib import Path

import pymupdf
from pydantic import BaseModel, ConfigDict, Field

_HYPHEN_BEFORE_LOWER = re.compile(r"-\n(?=[a-zäöüß])")
_HORIZONTAL_SPACE = re.compile(r"[ \t]+")
_EXTRA_BLANK_LINES = re.compile(r"\n{3,}")
_CITATION = re.compile(r"\[\d+\]")
_PARAGRAPH_BREAK = re.compile(r"\n\s*\n")
_PROSE = re.compile(r"[.!?]")


class Document(BaseModel):
    """One cleaned source document."""

    model_config = ConfigDict(extra="forbid")

    doc_id: str = Field(min_length=1)
    text: str = Field(min_length=1)


def load_documents(
    raw_dir: Path,
    drop_sections: list[str],
    toc_pattern: str,
) -> list[Document]:
    """Load supported files from ``raw_dir`` in filename order."""
    if not raw_dir.is_dir():
        message = f"raw directory does not exist: {raw_dir}"
        raise FileNotFoundError(message)
    pattern = re.compile(toc_pattern)
    documents: list[Document] = []
    for path in sorted(raw_dir.iterdir()):
        if not path.is_file() or path.name.startswith("."):
            continue
        loader = _LOADERS.get(path.suffix.lower())
        if loader is None:
            continue
        text = loader(path, drop_sections, pattern)
        if not text:
            continue
        documents.append(Document(doc_id=path.name, text=text))
    return documents


def load_pdf(path: Path, drop_sections: list[str], toc_pattern: re.Pattern[str]) -> str:
    """Read a PDF as paragraphs separated by blank lines."""
    paragraphs: list[str] = []
    document = pymupdf.open(path)
    try:
        for page in document:
            blocks = [block for block in page.get_text("blocks") if block[6] == 0]
            blocks.sort(key=lambda block: (block[1], block[0]))
            for block in blocks:
                paragraph = _block_to_paragraph(str(block[4]))
                if paragraph:
                    paragraphs.append(paragraph)
    finally:
        document.close()
    paragraphs = strip_leading_toc(paragraphs, toc_pattern)
    text = drop_trailing_sections("\n\n".join(paragraphs), drop_sections)
    return tidy(remove_citations(text))


def load_plain(
    path: Path,
    drop_sections: list[str],
    toc_pattern: re.Pattern[str],
) -> str:
    """Read Markdown or plain text and apply the shared cleaner."""
    text = path.read_text(encoding="utf-8")
    text = text.replace("\x00", "")
    text = text.replace("\r\n", "\n").replace("\r", "\n")
    text = dehyphenate(text)
    blocks = [block.strip() for block in _PARAGRAPH_BREAK.split(text) if block.strip()]
    text = "\n\n".join(strip_leading_toc(blocks, toc_pattern))
    text = drop_trailing_sections(text, drop_sections)
    return tidy(remove_citations(text))


def dehyphenate(text: str) -> str:
    """Join a line-break hyphen only when the next character is lowercase."""
    return _HYPHEN_BEFORE_LOWER.sub("", text)


def drop_trailing_sections(text: str, headings: list[str]) -> str:
    """Cut the document from the first configured heading line onward."""
    banned = {heading.casefold() for heading in headings}
    lines = text.split("\n")
    for index, line in enumerate(lines):
        if line.strip().casefold() in banned:
            return "\n".join(lines[:index])
    return text


def strip_leading_toc(blocks: list[str], pattern: re.Pattern[str]) -> list[str]:
    """Drop a front table of contents so the text starts at the article title.

    The contents are a run of at least two numbered headings. A label such as
    ``Inhaltsverzeichnis`` may sit in front of that run. A later numbered
    heading in the body is kept, and a document that already starts with prose
    is left unchanged.
    """
    start = next(
        (index for index, block in enumerate(blocks) if pattern.match(block)),
        None,
    )
    if start is None:
        return blocks
    end = start
    while end < len(blocks) and pattern.match(blocks[end]):
        end += 1
    if end - start < 2:
        return blocks
    if any(_PROSE.search(block) for block in blocks[:start]):
        return blocks
    return blocks[end:]


def remove_citations(text: str) -> str:
    """Delete citation markers such as ``[12]`` and ``[12][13]``."""
    return _CITATION.sub("", text)


def tidy(text: str) -> str:
    """Collapse horizontal whitespace and extra blank lines, then strip."""
    lines = [_HORIZONTAL_SPACE.sub(" ", line).strip() for line in text.split("\n")]
    collapsed = _EXTRA_BLANK_LINES.sub("\n\n", "\n".join(lines))
    return collapsed.strip()


def _block_to_paragraph(text: str) -> str:
    text = text.replace("\x00", "")
    text = text.replace("\r\n", "\n").replace("\r", "\n")
    text = dehyphenate(text)
    text = text.replace("\n", " ")
    return _HORIZONTAL_SPACE.sub(" ", text).strip()


_LOADERS = {
    ".pdf": load_pdf,
    ".md": load_plain,
    ".markdown": load_plain,
    ".txt": load_plain,
}
