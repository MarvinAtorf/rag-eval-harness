"""Pareto view of quality against latency and production cost."""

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

from charts import METRIC_LABELS, pareto_figure  # noqa: E402
from rag_eval.dashboard import pareto_front_ids, pareto_points  # noqa: E402
from shell import explainer, markdown, open_page  # noqa: E402

_Y = (
    "correctness",
    "faithfulness",
    "relevance",
    "context_recall",
    "hit_rate",
    "mrr",
)


def _main() -> None:
    page = open_page("Pareto")
    st.title("Pareto")
    explainer("pareto.md")
    y_name = st.selectbox("Qualität", _Y, format_func=METRIC_LABELS.get)
    x_name = st.radio(
        "Aufwand",
        ("latency", "production_cost"),
        format_func=lambda name: (
            "End-to-End-Latenz (ms)"
            if name == "latency"
            else "Produktionskosten (USD/Frage)"
        ),
        horizontal=True,
    )
    st.caption(markdown("cost_split.md"))
    points = pareto_points(page.filtered, y=y_name, x=x_name)
    if not points:
        st.info("Im Filter liegen keine beurteilten Varianten mit dieser Achse.")
        return
    baseline = next(
        (
            item.summary.variant_id
            for item in page.bundle.series
            if item.summary.is_baseline
        ),
        "",
    )
    x_title = (
        "End-to-End-Latenz (ms)"
        if x_name == "latency"
        else "Produktionskosten (USD/Frage)"
    )
    st.plotly_chart(
        pareto_figure(
            points,
            pareto_front_ids(points),
            baseline_id=baseline,
            x_title=x_title,
            y_title=METRIC_LABELS[y_name],
        ),
        width="stretch",
    )
    st.caption("Nur beurteilte Varianten. Der Stern ist die Baseline.")


_main()
