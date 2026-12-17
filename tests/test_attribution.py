"""Corpus filenames in the demo database stay covered by the Wikipedia map."""

from pathlib import Path

import pytest

from rag_eval.attribution import (
    ArticleAttribution,
    distinct_docs,
    load_attribution,
    render_article_list,
)
from rag_eval.config import load_config

ROOT = Path(__file__).resolve().parents[1]


def test_every_demo_document_has_an_attribution_entry() -> None:
    config = load_config(ROOT / "configs" / "experiment.yaml")
    docs = distinct_docs(ROOT / config.paths.demo_db)
    articles = load_attribution(ROOT / config.paths.attribution)
    missing = [doc for doc in docs if doc not in articles]
    assert missing == []
    smart = articles["Smart_Grid.pdf"]
    assert smart.title == "Intelligentes Stromnetz"
    assert smart.url == "https://de.wikipedia.org/wiki/Intelligentes_Stromnetz"
    rendered = render_article_list(docs, articles)
    readme = (ROOT / "README.md").read_text(encoding="utf-8")
    assert rendered in readme
    assert "Offshore-Windpark.pdf" in rendered


def test_render_rejects_a_document_without_a_title() -> None:
    articles = {
        "Agri-Photovoltaik.pdf": ArticleAttribution(
            filename="Agri-Photovoltaik.pdf",
            title="Agri-Photovoltaik",
        )
    }
    with pytest.raises(ValueError, match="Offshore-Windpark.pdf"):
        render_article_list(
            ["Agri-Photovoltaik.pdf", "Offshore-Windpark.pdf"],
            articles,
        )
