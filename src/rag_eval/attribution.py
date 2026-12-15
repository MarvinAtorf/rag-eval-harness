"""Map corpus filenames to the German Wikipedia articles they come from."""

from __future__ import annotations

import sqlite3
from pathlib import Path

import yaml
from pydantic import BaseModel, ConfigDict, Field, computed_field


class ArticleAttribution(BaseModel):
    """One corpus file and the Wikipedia article it was exported from."""

    model_config = ConfigDict(extra="forbid")

    filename: str = Field(min_length=1)
    title: str = Field(min_length=1)

    @computed_field
    @property
    def url(self) -> str:
        """Article URL. Spaces in the title become Wikipedia underscores."""
        slug = self.title.replace(" ", "_")
        return f"https://de.wikipedia.org/wiki/{slug}"


def load_attribution(path: Path) -> dict[str, ArticleAttribution]:
    """Load a filename-to-title mapping."""
    raw = yaml.safe_load(path.read_text(encoding="utf-8"))
    if not isinstance(raw, dict) or not raw:
        raise ValueError(f"attribution file must be a mapping: {path}")
    articles: dict[str, ArticleAttribution] = {}
    for filename, title in raw.items():
        if not isinstance(filename, str) or not isinstance(title, str):
            raise ValueError(f"attribution entries must be strings: {path}")
        article = ArticleAttribution(filename=filename, title=title)
        if article.filename in articles:
            raise ValueError(f"duplicate attribution for {article.filename}")
        articles[article.filename] = article
    return articles


def distinct_docs(db_path: Path) -> list[str]:
    """Return document names stored in ``chunks``, in filename order."""
    if not db_path.is_file():
        raise ValueError(f"no database at {db_path}")
    uri = f"file:{db_path.resolve()}?mode=ro"
    with sqlite3.connect(uri, uri=True) as connection:
        rows = connection.execute(
            "SELECT DISTINCT doc FROM chunks ORDER BY doc"
        ).fetchall()
    docs = [str(row[0]) for row in rows]
    if not docs:
        raise ValueError(f"no documents in {db_path}")
    return docs


def render_article_list(
    docs: list[str],
    articles: dict[str, ArticleAttribution],
) -> str:
    """Markdown links for ``docs``, in the same order."""
    missing = [doc for doc in docs if doc not in articles]
    if missing:
        joined = ", ".join(missing)
        raise ValueError(f"missing attribution for {joined}")
    return "\n".join(
        f"- [{articles[doc].title}]({articles[doc].url}) (`{doc}`)" for doc in docs
    )
