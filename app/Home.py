"""Overview comparing baseline, embedding swap, and the best variant."""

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

from charts import ranking_figure  # noqa: E402
from rag_eval.dashboard import (  # noqa: E402
    VariantSummary,
    baseline_summary,
    best_summary,
    correctness_is_tied,
    headline_sentence,
    select_embedding_swap,
)
from shell import Page, explainer, markdown, open_page  # noqa: E402
from tables import ranking_frame, style_baseline  # noqa: E402

_METRICS = ("correctness", "hit_rate", "mrr")
_METRIC_LABELS = {"correctness": "Correctness", "hit_rate": "Hit@k", "mrr": "MRR"}


def _main() -> None:
    page = open_page("Überblick")
    st.title("Baseline, Embedding, beste Variante")
    explainer("home.md")
    story = _story(page)
    if story is None:
        st.info("Dieser Lauf hat keine vollständigen Judge-Scores für die drei Karten.")
    else:
        baseline, swap, best = story
        columns = st.columns(3)
        _card(columns[0], "Baseline", baseline, None)
        _card(columns[1], "Nur Embedding", swap, baseline)
        _card(columns[2], "Beste Variante", best, baseline)
        st.caption(markdown("cost_split.md"))
        tied = correctness_is_tied(
            [item.summary for item in page.bundle.series],
            best,
        )
        st.markdown(
            headline_sentence(
                markdown("headline.md"),
                baseline=baseline,
                swap=swap,
                best=best,
                tied=tied,
            )
        )
    judged = [item for item in page.filtered if item.summary.judged]
    shown = judged or page.filtered
    metric = st.radio(
        "Metrik",
        _METRICS,
        format_func=lambda name: _METRIC_LABELS[name],
        horizontal=True,
    )
    if not shown:
        st.info("Der Filter lässt keine Variante übrig.")
        return
    if metric == "correctness" and not judged:
        st.info("Dieser Lauf hat keine Correctness-Scores.")
        return
    baseline_id, swap_id, best_id = _marks(story)
    st.plotly_chart(
        ranking_figure(
            shown,
            metric,
            baseline_id=baseline_id,
            swap_id=swap_id,
            best_id=best_id,
        ),
        width="stretch",
    )
    st.caption(markdown("ci_overlap.md"))
    frame = ranking_frame(shown)
    st.dataframe(style_baseline(frame), hide_index=True, width="stretch")
    if judged:
        st.caption(
            "Ranking der beurteilten Varianten. "
            "Retrieval für alle 54 Varianten steht in der Heatmap."
        )


def _story(
    page: Page,
) -> tuple[VariantSummary, VariantSummary, VariantSummary] | None:
    summaries = [item.summary for item in page.bundle.series]
    try:
        baseline = baseline_summary(summaries)
        swap_variant = select_embedding_swap(
            page.config.variants,
            page.config.runner.extra_variants,
        )
        swap = next(
            summary
            for summary in summaries
            if summary.variant_id == swap_variant.variant_id
        )
        best = best_summary(summaries)
    except (StopIteration, ValueError):
        return None
    if not baseline.judged or not swap.judged or not best.judged:
        return None
    return baseline, swap, best


def _marks(
    story: tuple[VariantSummary, VariantSummary, VariantSummary] | None,
) -> tuple[str, str, str]:
    if story is None:
        return "", "", ""
    return story[0].variant_id, story[1].variant_id, story[2].variant_id


def _card(
    column: st.delta_generator.DeltaGenerator,
    title: str,
    summary: VariantSummary,
    baseline: VariantSummary | None,
) -> None:
    with column.container(border=True):
        st.subheader(title)
        st.caption(summary.variant_id)
        _metric(
            "Correctness",
            summary.correctness,
            _ref(baseline, "correctness"),
            "score",
        )
        _metric("Hit@k", summary.hit_rate, _ref(baseline, "hit_rate"), "score")
        _metric(
            "Faithfulness",
            summary.faithfulness,
            _ref(baseline, "faithfulness"),
            "score",
        )
        _metric(
            "End-to-End-Latenz",
            summary.e2e_latency_ms,
            _ref(baseline, "e2e_latency_ms"),
            "ms",
            inverse=True,
        )
        _metric(
            "Produktionskosten",
            summary.production_cost_usd,
            _ref(baseline, "production_cost_usd"),
            "usd",
            inverse=True,
        )
        _metric(
            "Evaluationskosten",
            summary.evaluation_cost_usd,
            _ref(baseline, "evaluation_cost_usd"),
            "usd",
            inverse=True,
        )


def _ref(summary: VariantSummary | None, field: str) -> float | None:
    if summary is None:
        return None
    value = getattr(summary, field)
    if value is None:
        return None
    return float(value)


def _metric(
    label: str,
    value: float | None,
    reference: float | None,
    kind: str,
    *,
    inverse: bool = False,
) -> None:
    if value is None:
        st.metric(label, "—")
        return
    delta = None
    if reference is not None:
        delta = _format(value - reference, kind, signed=True)
    st.metric(
        label,
        _format(value, kind, signed=False),
        delta=delta,
        delta_color="inverse" if inverse else "normal",
    )


def _format(value: float, kind: str, *, signed: bool) -> str:
    if kind == "ms":
        return f"{value:+.0f} ms" if signed else f"{value:.0f} ms"
    if kind == "usd":
        if signed:
            return f"{value:+.6f} USD"
        return f"${value:.6f}"
    return f"{value:+.3f}" if signed else f"{value:.3f}"


_main()
