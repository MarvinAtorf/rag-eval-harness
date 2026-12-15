"""Heatmap of chunking and embedding against a chosen metric."""

from __future__ import annotations

import sys
from pathlib import Path

_APP = Path(__file__).resolve().parent
if _APP.name == "pages":
    _APP = _APP.parent
if str(_APP) not in sys.path:
    sys.path.insert(0, str(_APP))

import bootstrap  # noqa: E402

bootstrap.install()

import streamlit as st  # noqa: E402

from charts import METRIC_LABELS, heat_figure, population  # noqa: E402
from rag_eval.dashboard import JUDGE_METRICS, RETRIEVAL_METRICS, heat_cells  # noqa: E402
from shell import explainer, open_page  # noqa: E402

_ORDER = (
    "hit_rate",
    "mrr",
    "evidence_recall",
    "retrieval_latency",
    "correctness",
    "faithfulness",
    "relevance",
    "context_recall",
)


def _main() -> None:
    page = open_page("Heatmap")
    st.title("Heatmap")
    explainer("heatmap.md")
    metric = st.selectbox(
        "Metrik",
        _ORDER,
        format_func=lambda name: f"{METRIC_LABELS[name]} ({population(name)})",
    )
    top_k = st.select_slider("Top-k", options=page.config.top_k)
    if not page.filtered:
        st.info("Der Filter lässt keine Variante übrig.")
        return
    cells = heat_cells(page.filtered, metric=metric, top_k=int(top_k))
    flags = [flag for flag in (False, True) if flag in page.reranker]
    if not flags:
        st.info("Der Reranker-Filter ist leer.")
        return
    columns = st.columns(len(flags))
    chunking_ids = [
        spec.id for spec in page.config.chunking if spec.id in page.chunking
    ]
    embedding_ids = [
        spec.id for spec in page.config.embeddings if spec.id in page.embedding
    ]
    scope = population(metric)
    for column, flag in zip(columns, flags, strict=False):
        state = "an" if flag else "aus"
        title = f"Reranker {state} · k={top_k} · {scope}"
        column.plotly_chart(
            heat_figure(
                cells,
                chunking_ids=chunking_ids,
                embedding_ids=embedding_ids,
                reranker=flag,
                metric=metric,
                title=title,
            ),
            width="stretch",
        )
    if metric in RETRIEVAL_METRICS:
        st.caption(
            "Retrieval-Metrik über alle Varianten, "
            "die der Filter bei diesem Top-k lässt."
        )
    if metric in JUDGE_METRICS:
        st.caption(
            "Judge-Metrik nur für die Shortlist. Leere Zellen sind nicht beurteilt."
        )


_main()
