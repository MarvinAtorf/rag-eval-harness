"""Data frames for the ranking and pair tables."""

from __future__ import annotations

import pandas as pd

from rag_eval.dashboard import PairComparison, VariantSeries


def ranking_frame(series: list[VariantSeries]) -> pd.DataFrame:
    """One row per variant. Empty judge cells stay missing."""
    rows = []
    for item in series:
        summary = item.summary
        rows.append(
            {
                "Variante": summary.variant_id,
                "Chunking": summary.chunking,
                "Embedding": summary.embedding,
                "k": summary.top_k,
                "Reranker": "an" if summary.reranker else "aus",
                "Baseline": "ja" if summary.is_baseline else "",
                "Hit@k": summary.hit_rate,
                "Hit@k CI": _ci(summary.hit_rate, summary.hit_low, summary.hit_high),
                "MRR": summary.mrr,
                "MRR CI": _ci(summary.mrr, summary.mrr_low, summary.mrr_high),
                "Correctness": summary.correctness,
                "Correctness CI": _ci(
                    summary.correctness,
                    summary.correctness_low,
                    summary.correctness_high,
                ),
                "Faithfulness": summary.faithfulness,
                "Relevanz": summary.relevance,
                "Context Recall": summary.context_recall,
                "Ablehnung": summary.refusal_rate,
                "Retrieval ms": summary.retrieval_latency_ms,
                "End-to-End ms": summary.e2e_latency_ms,
                "Produktion USD": summary.production_cost_usd,
                "Evaluation USD": summary.evaluation_cost_usd,
            }
        )
    frame = pd.DataFrame(rows)
    if frame.empty:
        return frame
    return frame.sort_values(
        by=["Correctness", "End-to-End ms", "Variante"],
        ascending=[False, True, True],
        na_position="last",
    )


def style_baseline(frame: pd.DataFrame) -> pd.io.formats.style.Styler:
    """Highlight the baseline row."""

    def paint(row: pd.Series) -> list[str]:
        if row["Baseline"] == "ja":
            color = "background-color: #fef3c7"
            return [color] * len(row)
        return [""] * len(row)

    return frame.style.apply(paint, axis=1)


def pair_frame(pairs: list[PairComparison]) -> pd.DataFrame:
    """One row per matched pair, including whether the difference interval holds 0."""
    return pd.DataFrame(
        [
            {
                "Paar": pair.label,
                "Links": pair.left_id,
                "Rechts": pair.right_id,
                "Links-Wert": pair.left_value,
                "Rechts-Wert": pair.right_value,
                "Differenz": pair.difference,
                "CI unten": pair.low,
                "CI oben": pair.high,
                "Enthält 0": "ja" if pair.low <= 0 <= pair.high else "nein",
            }
            for pair in pairs
        ]
    )


def _ci(point: float | None, low: float | None, high: float | None) -> str:
    if point is None or low is None or high is None:
        return ""
    return f"{low:.3f}–{high:.3f}"
