"""Plotly figures for the dashboard pages."""

from __future__ import annotations

import plotly.graph_objects as go

from rag_eval.dashboard import (
    RETRIEVAL_METRICS,
    CrossTabRow,
    GroupBar,
    HeatCell,
    PairComparison,
    ParetoPoint,
    VariantSeries,
    metric_value,
)

_BASELINE = "#b45309"
_SWAP = "#047857"
_BEST = "#1d4ed8"
_OTHER = "#64748b"
_OFF = "#94a3b8"
_ON = "#1d4ed8"

METRIC_LABELS = {
    "hit_rate": "Hit@k",
    "mrr": "MRR",
    "evidence_recall": "Evidence Recall",
    "retrieval_latency": "Retrieval-Latenz (ms)",
    "correctness": "Correctness",
    "faithfulness": "Faithfulness",
    "relevance": "Relevanz",
    "context_recall": "Context Recall",
}


def population(metric: str) -> str:
    """Say whether a metric covers the grid or only the judged shortlist."""
    if metric in RETRIEVAL_METRICS:
        return "Retrieval, alle Varianten"
    return "Judge, nur Shortlist"


def ranking_figure(
    series: list[VariantSeries],
    metric: str,
    *,
    baseline_id: str,
    swap_id: str,
    best_id: str,
) -> go.Figure:
    """Horizontal bars. Hit@k, MRR, and correctness draw bootstrap whiskers."""
    rows = []
    for item in series:
        point, low, high = _interval(item, metric)
        if point is None:
            continue
        summary = item.summary
        if summary.variant_id == baseline_id:
            color = _BASELINE
        elif summary.variant_id == swap_id:
            color = _SWAP
        elif summary.variant_id == best_id:
            color = _BEST
        else:
            color = _OTHER
        rows.append((point, low, high, summary.variant_id, color))
    rows.sort(key=lambda row: row[0])
    labels = [row[3] for row in rows]
    values = [row[0] for row in rows]
    colors = [row[4] for row in rows]
    error = _error_bar(rows)
    figure = go.Figure(
        go.Bar(
            y=labels,
            x=values,
            orientation="h",
            marker_color=colors,
            error_x=error,
            hovertemplate="%{y}<br>%{x:.3f}<extra></extra>",
        )
    )
    figure.update_layout(
        height=max(320, 36 * len(rows) + 80),
        margin={"l": 20, "r": 20, "t": 10, "b": 20},
        xaxis_title=METRIC_LABELS.get(metric, metric),
        showlegend=False,
    )
    return figure


def heat_figure(
    cells: list[HeatCell],
    *,
    chunking_ids: list[str],
    embedding_ids: list[str],
    reranker: bool,
    metric: str,
    title: str,
) -> go.Figure:
    """Chunking by embedding. Missing judge cells stay empty."""
    lookup = {
        (cell.chunking, cell.embedding): cell.value
        for cell in cells
        if cell.reranker is reranker
    }
    grid = [
        [lookup.get((chunking, embedding)) for embedding in embedding_ids]
        for chunking in chunking_ids
    ]
    text = [["" if value is None else f"{value:.2f}" for value in row] for row in grid]
    bounded = metric != "retrieval_latency"
    figure = go.Figure(
        go.Heatmap(
            z=grid,
            x=embedding_ids,
            y=chunking_ids,
            text=text,
            texttemplate="%{text}",
            colorscale="Blues" if bounded else "YlOrRd",
            zmin=0 if bounded else None,
            zmax=1 if bounded else None,
            hoverongaps=False,
            colorbar={"title": METRIC_LABELS.get(metric, metric)},
        )
    )
    figure.update_layout(
        title=title,
        height=360,
        margin={"l": 20, "r": 20, "t": 40, "b": 20},
        yaxis={"autorange": "reversed"},
    )
    return figure


def pareto_figure(
    points: list[ParetoPoint],
    front_ids: list[str],
    *,
    baseline_id: str,
    x_title: str,
    y_title: str,
) -> go.Figure:
    """Scatter with the Pareto front drawn through undominated points."""
    front = {variant_id for variant_id in front_ids}
    figure = go.Figure()
    others = [point for point in points if point.variant_id != baseline_id]
    if others:
        figure.add_trace(
            go.Scatter(
                x=[point.x for point in others],
                y=[point.y for point in others],
                mode="markers",
                name="Variante",
                text=[point.variant_id for point in others],
                marker={
                    "size": [
                        14 if point.variant_id in front else 9 for point in others
                    ],
                    "color": [
                        _BEST if point.variant_id in front else _OTHER
                        for point in others
                    ],
                },
                hovertemplate="%{text}<br>%{x:.4g}<br>%{y:.3f}<extra></extra>",
            )
        )
    baseline = [point for point in points if point.variant_id == baseline_id]
    if baseline:
        point = baseline[0]
        figure.add_trace(
            go.Scatter(
                x=[point.x],
                y=[point.y],
                mode="markers",
                name="Baseline",
                text=[point.variant_id],
                marker={"size": 16, "symbol": "star", "color": _BASELINE},
                hovertemplate="%{text}<br>%{x:.4g}<br>%{y:.3f}<extra></extra>",
            )
        )
    ordered = sorted(
        (point for point in points if point.variant_id in front),
        key=lambda point: (point.x, -point.y),
    )
    if len(ordered) >= 2:
        figure.add_trace(
            go.Scatter(
                x=[point.x for point in ordered],
                y=[point.y for point in ordered],
                mode="lines",
                name="Pareto-Front",
                line={"color": "#0f172a", "width": 1},
                hoverinfo="skip",
            )
        )
    figure.update_layout(
        height=520,
        xaxis_title=x_title,
        yaxis_title=y_title,
        margin={"l": 20, "r": 20, "t": 10, "b": 20},
    )
    return figure


def retrieval_bars(bars: list[GroupBar], metric: str) -> go.Figure:
    """Grouped bars: top-k on x, reranker as the two series."""
    figure = go.Figure()
    series = (
        (False, "Reranker aus", _OFF),
        (True, "Reranker an", _ON),
    )
    for reranker, name, color in series:
        chosen = [bar for bar in bars if bar.reranker is reranker]
        chosen.sort(key=lambda bar: bar.top_k)
        error = None
        if chosen and chosen[0].low is not None:
            error = {
                "type": "data",
                "array": [
                    max(0.0, (bar.high or bar.value) - bar.value) for bar in chosen
                ],
                "arrayminus": [
                    max(0.0, bar.value - (bar.low or bar.value)) for bar in chosen
                ],
                "visible": True,
            }
        figure.add_trace(
            go.Bar(
                x=[str(bar.top_k) for bar in chosen],
                y=[bar.value for bar in chosen],
                name=name,
                marker_color=color,
                error_y=error,
            )
        )
    figure.update_layout(
        barmode="group",
        height=420,
        xaxis_title="Top-k",
        yaxis_title=METRIC_LABELS.get(metric, metric),
        margin={"l": 20, "r": 20, "t": 10, "b": 20},
    )
    return figure


def pair_bars(pairs: list[PairComparison], dimension: str) -> go.Figure:
    """Two bars per matched pair. The interval of the difference is a second chart."""
    left_name = "aus" if dimension == "reranker" else "niedrigeres k"
    right_name = "an" if dimension == "reranker" else "höheres k"
    labels = [pair.label for pair in pairs]
    figure = go.Figure(
        [
            go.Bar(
                y=labels,
                x=[pair.left_value for pair in pairs],
                orientation="h",
                name=left_name,
                marker_color=_OFF,
            ),
            go.Bar(
                y=labels,
                x=[pair.right_value for pair in pairs],
                orientation="h",
                name=right_name,
                marker_color=_ON,
            ),
        ]
    )
    figure.update_layout(
        barmode="group",
        height=max(320, 56 * len(pairs) + 80),
        margin={"l": 20, "r": 20, "t": 10, "b": 20},
        yaxis={"autorange": "reversed"},
        legend={"orientation": "h"},
    )
    return figure


def difference_figure(pairs: list[PairComparison], y_title: str) -> go.Figure:
    """Paired-bootstrap interval of the right-minus-left difference."""
    labels = [pair.label for pair in pairs]
    figure = go.Figure(
        go.Scatter(
            y=labels,
            x=[pair.difference for pair in pairs],
            mode="markers",
            marker={"size": 10, "color": _BEST},
            error_x={
                "type": "data",
                "array": [max(0.0, pair.high - pair.difference) for pair in pairs],
                "arrayminus": [max(0.0, pair.difference - pair.low) for pair in pairs],
                "visible": True,
            },
            hovertemplate="%{y}<br>%{x:.3f}<extra></extra>",
        )
    )
    figure.add_vline(x=0, line_color="#94a3b8")
    figure.update_layout(
        height=max(320, 48 * len(pairs) + 80),
        xaxis_title=y_title,
        margin={"l": 20, "r": 20, "t": 10, "b": 20},
        yaxis={"autorange": "reversed"},
        showlegend=False,
    )
    return figure


def crosstab_figure(rows: list[CrossTabRow]) -> go.Figure:
    """Stacked counts of hit/miss by answered/refused."""
    labels = [row.variant_id for row in rows]
    series = (
        ("hit_answered", "Hit, geantwortet", "#16a34a"),
        ("hit_refused", "Hit, abgelehnt", "#d97706"),
        ("miss_answered", "Miss, geantwortet", "#dc2626"),
        ("miss_refused", "Miss, abgelehnt", "#64748b"),
    )
    figure = go.Figure(
        [
            go.Bar(
                y=labels,
                x=[getattr(row, name) for row in rows],
                orientation="h",
                name=label,
                marker_color=color,
            )
            for name, label, color in series
        ]
    )
    figure.update_layout(
        barmode="stack",
        height=max(360, 28 * len(rows) + 80),
        margin={"l": 20, "r": 20, "t": 10, "b": 20},
        yaxis={"autorange": "reversed"},
        legend={"orientation": "h"},
        xaxis_title="Fragen",
    )
    return figure


def _interval(
    item: VariantSeries,
    metric: str,
) -> tuple[float | None, float | None, float | None]:
    summary = item.summary
    if metric == "hit_rate":
        return summary.hit_rate, summary.hit_low, summary.hit_high
    if metric == "mrr":
        return summary.mrr, summary.mrr_low, summary.mrr_high
    if metric == "correctness":
        return summary.correctness, summary.correctness_low, summary.correctness_high
    return metric_value(summary, metric), None, None


def _error_bar(
    rows: list[tuple[float, float | None, float | None, str, str]],
) -> dict[str, object] | None:
    if any(row[1] is None or row[2] is None for row in rows):
        return None
    return {
        "type": "data",
        "array": [max(0.0, (row[2] or 0.0) - row[0]) for row in rows],
        "arrayminus": [max(0.0, row[0] - (row[1] or 0.0)) for row in rows],
        "visible": True,
    }
