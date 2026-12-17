"""Show chunk boundaries for each strategy on text rebuilt from the chunks table."""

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

from html_view import render_segments  # noqa: E402
from rag_eval.dashboard import (  # noqa: E402
    chunks_for,
    document_ids,
    questions_for_document,
    rebuild_document,
    window_segments,
)
from shell import explainer, open_page  # noqa: E402


def _main() -> None:
    page = open_page("Chunk-Viewer")
    st.title("Chunk-Viewer")
    explainer("chunks.md")
    reference = page.config.dashboard.reference_chunking
    docs = document_ids(page.bundle.chunks, reference)
    if not docs:
        st.error(f"Keine Chunks für das Referenz-Chunking {reference}.")
        return
    doc = st.selectbox("Dokument", docs)
    try:
        text = rebuild_document(
            page.bundle.chunks,
            doc=doc,
            reference_chunking=reference,
        )
    except ValueError as exc:
        st.error(f"Das Referenz-Chunking lässt sich nicht zusammensetzen: {exc}")
        return
    questions = questions_for_document(page.bundle.questions, doc)
    if not questions:
        st.info(
            "Für dieses Dokument gibt es keine Testfrage. Der ganze Text wird gezeigt."
        )
        start, end = 0, len(text)
    else:
        labels = {
            question.question_id: (
                f"{question.question_id} · {question.question_type} · "
                f"{question.question[:90]}"
            )
            for question in questions
        }
        question_id = st.selectbox(
            "Abschnitt",
            [question.question_id for question in questions],
            format_func=labels.get,
        )
        question = next(item for item in questions if item.question_id == question_id)
        start, end = question.passage_start, question.passage_end
        window = text[start:end]
        if window != question.source_passage:
            st.error(
                "Die Testset-Passage deckt sich nicht mit dem rekonstruierten Text."
            )
            return
        st.caption(question.question)
    strategies = [spec.id for spec in page.config.chunking if spec.id in page.chunking]
    if not strategies:
        st.info("Der Chunking-Filter ist leer.")
        return
    st.caption(f"Zeichen {start}–{end} · Referenz {reference}")
    columns = st.columns(len(strategies))
    for column, strategy in zip(columns, strategies, strict=True):
        pieces = chunks_for(page.bundle.chunks, doc=doc, index_id=strategy)
        segments = window_segments(text, start, end, pieces)
        column.markdown(f"**{strategy}**")
        column.markdown(render_segments(segments), unsafe_allow_html=True)


_main()
