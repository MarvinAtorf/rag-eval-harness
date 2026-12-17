"""Compare reranker and top-k effects without averaging the judge shortlist."""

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

from charts import (  # noqa: E402
    METRIC_LABELS,
    difference_figure,
    pair_bars,
    retrieval_bars,
)
from rag_eval.dashboard import judge_pairs, retrieval_group_bars  # noqa: E402
from shell import Page, explainer, markdown, open_page  # noqa: E402
from tables import pair_frame  # noqa: E402

_RETRIEVAL = ("hit_rate", "mrr", "evidence_recall", "retrieval_latency")
_JUDGE = ("correctness", "faithfulness", "relevance", "context_recall")


def _main() -> None:
    page = open_page("Strategie-Vergleich")
    st.title("Strategie-Vergleich")
    explainer("strategy.md")
    group = st.radio("Metrikgruppe", ("Retrieval", "Judge"), horizontal=True)
    if not page.filtered:
        st.info("Der Filter lässt keine Variante übrig.")
        return
    if group == "Retrieval":
        _retrieval(page)
        return
    _judge(page)


def _retrieval(page: Page) -> None:
    metric = st.selectbox("Retrieval-Metrik", _RETRIEVAL, format_func=METRIC_LABELS.get)
    bars = retrieval_group_bars(
        page.filtered,
        metric,
        resamples=page.config.dashboard.bootstrap_resamples,
        seed=page.config.dashboard.bootstrap_seed,
        level=page.config.dashboard.ci_level,
    )
    if not bars:
        st.info("Für diese Metrik gibt es in der Auswahl keine Werte.")
        return
    st.plotly_chart(retrieval_bars(bars, metric), width="stretch")
    st.caption(
        "Retrieval-Metrik über alle Varianten im Filter, "
        "gemittelt je Top-k und Reranker. Die Shortlist spielt hier keine Rolle."
    )
    if metric in {"hit_rate", "mrr"}:
        st.caption(markdown("ci_overlap.md"))


def _judge(page: Page) -> None:
    dimension = st.radio(
        "Parameter",
        ("reranker", "top_k"),
        format_func=lambda name: "Reranker" if name == "reranker" else "Top-k",
        horizontal=True,
    )
    metric = st.selectbox("Judge-Metrik", _JUDGE, format_func=METRIC_LABELS.get)
    st.caption(markdown("strategy_caption.md"))
    pairs = judge_pairs(
        page.filtered,
        dimension,
        metric,
        resamples=page.config.dashboard.bootstrap_resamples,
        seed=page.config.dashboard.bootstrap_seed,
        level=page.config.dashboard.ci_level,
    )
    if not pairs:
        st.info(
            "Im Filter gibt es kein beurteiltes Paar, "
            "das sich nur in diesem Parameter unterscheidet."
        )
        return
    st.plotly_chart(pair_bars(pairs, dimension), width="stretch")
    if dimension == "reranker":
        y_title = "Δ (an − aus)"
    else:
        y_title = "Δ (höheres k − niedrigeres k)"
    st.plotly_chart(difference_figure(pairs, y_title), width="stretch")
    st.caption(markdown("ci_difference.md"))
    st.dataframe(pair_frame(pairs), hide_index=True, width="stretch")


_main()
