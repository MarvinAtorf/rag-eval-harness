"""Tests for document loading and cleaning."""

from pathlib import Path

import pymupdf

from rag_eval.ingest import dehyphenate, drop_trailing_sections, load_documents


def test_dehyphenate_joins_only_before_lowercase() -> None:
    assert dehyphenate("Foto-\nvoltaik") == "Fotovoltaik"
    assert dehyphenate("Foto-\nVoltaik") == "Foto-\nVoltaik"


def test_drop_sections_cuts_heading_lines_only() -> None:
    text = "Body paragraph.\nSiehe auch: Solarenergie\nMehr Text.\nLiteratur\nEin Buch."
    cleaned = drop_trailing_sections(text, ["Literatur", "Siehe auch"])
    assert "Siehe auch: Solarenergie" in cleaned
    assert "Mehr Text." in cleaned
    assert "Ein Buch." not in cleaned


def test_plain_text_and_markdown_are_loaded(tmp_path: Path) -> None:
    (tmp_path / "notes.txt").write_text("Foto-\nvoltaik\n\nWeiter.", encoding="utf-8")
    (tmp_path / "page.md").write_text("Absatz.\n\nLiteratur\nQuelle.", encoding="utf-8")
    (tmp_path / ".gitkeep").write_text("skip", encoding="utf-8")
    documents = load_documents(tmp_path, ["Literatur"])
    by_id = {document.doc_id: document.text for document in documents}
    assert by_id["notes.txt"] == "Fotovoltaik\n\nWeiter."
    assert by_id["page.md"] == "Absatz."
    assert ".gitkeep" not in by_id


def test_pdf_blocks_become_paragraphs_and_drop_references(tmp_path: Path) -> None:
    document = pymupdf.open()
    page = document.new_page()
    page.insert_text((72, 72), "Foto-\nvoltaik\nZeile zwei")
    page.insert_text((72, 200), "Zweiter Absatz")
    page.insert_text((72, 400), "Literatur")
    page.insert_text((72, 520), "Ein Buch.")
    path = tmp_path / "artikel.pdf"
    document.save(path)
    document.close()

    loaded = load_documents(tmp_path, ["Literatur"])
    assert len(loaded) == 1
    text = loaded[0].text
    assert "Fotovoltaik Zeile zwei" in text
    assert "Zweiter Absatz" in text
    assert "\n\n" in text
    assert "Ein Buch" not in text
