"""Inspect retrieved chunks, judge reasons, and the hit-by-refusal cross-tab."""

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

from charts import crosstab_figure  # noqa: E402
from html_view import chunk_block  # noqa: E402
from rag_eval.dashboard import (  # noqa: E402
    chunk_views,
    cross_tabs,
    parse_reasoning,
    worst_question_ids,
)
from shell import explainer, open_page  # noqa: E402


def _main() -> None:
    page = open_page("Retrieval-Inspector")
    st.title("Retrieval-Inspector")
    explainer("inspector.md")
    rows = cross_tabs(
        page.filtered,
        page.bundle.questions,
        page.bundle.retrieval,
        page.bundle.generation,
    )
    st.subheader("Hit/Miss × geantwortet/abgelehnt")
    st.caption("Unanswerable-Fragen haben keinen Hit und fehlen in dieser Zählung.")
    if rows:
        st.plotly_chart(crosstab_figure(rows), width="stretch")
        st.dataframe(
            [
                {
                    "Variante": row.variant_id,
                    "Hit, geantwortet": row.hit_answered,
                    "Hit, abgelehnt": row.hit_refused,
                    "Miss, geantwortet": row.miss_answered,
                    "Miss, abgelehnt": row.miss_refused,
                }
                for row in rows
            ],
            hide_index=True,
            width="stretch",
        )
    else:
        st.info("Im Filter liegen keine beurteilten Varianten für die Kreuztabelle.")

    questions = list(page.bundle.questions)
    if st.checkbox("Schlechteste Antworten"):
        worst = set(worst_question_ids(page.filtered))
        questions = [
            question for question in questions if question.question_id in worst
        ]
    if not questions:
        st.info("Keine Frage entspricht dem Filter.")
        return
    labels = {
        question.question_id: (
            f"{question.question_id} · {question.question_type} · "
            f"{question.question[:90]}"
        )
        for question in questions
    }
    question_id = st.selectbox(
        "Frage",
        [question.question_id for question in questions],
        format_func=labels.get,
    )
    question = next(item for item in questions if item.question_id == question_id)
    st.markdown(f"**Frage.** {question.question}")
    st.markdown(f"**Ground Truth.** {question.ground_truth_answer}")
    judged_only = st.checkbox("Nur beurteilte Varianten", value=True)
    series = [item for item in page.filtered if item.summary.judged or not judged_only]
    chunks = {chunk.chunk_id: chunk for chunk in page.bundle.chunks}
    retrieved = {
        (row.variant_id, row.question_id): row for row in page.bundle.retrieval
    }
    generated = {
        (row.variant_id, row.question_id): row for row in page.bundle.generation
    }
    threshold = page.config.retrieval.hit_overlap_threshold
    for item in series:
        key = (item.summary.variant_id, question.question_id)
        observation = retrieved.get(key)
        answer = generated.get(key)
        with st.expander(
            item.summary.variant_id,
            expanded=item.summary.is_baseline,
        ):
            if answer is not None:
                st.markdown(f"**Antwort.** {answer.answer}")
                reasons = parse_reasoning(answer.judge_reasoning)
                if reasons:
                    with st.expander("Judge-Begründung"):
                        for name, text in reasons.items():
                            st.markdown(f"**{name}.** {text}")
            if observation is None:
                st.caption("Keine Retrieval-Zeile.")
                continue
            for view in chunk_views(question, observation, chunks, threshold):
                st.markdown(chunk_block(view), unsafe_allow_html=True)


_main()
