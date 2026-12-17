"""Sidebar, explainer text, and the shared page bootstrap."""

from __future__ import annotations

from dataclasses import dataclass

import streamlit as st

from load import (
    REPO,
    load_bundle,
    load_experiment,
    load_markdown,
    load_runs,
    resolve_path,
    select_database,
)
from rag_eval.config import ExperimentConfig
from rag_eval.dashboard import EvalBundle, RunRecord, VariantSeries, filter_series


@dataclass(frozen=True)
class Page:
    """One rendered page: config, the selected run, and the sidebar filter."""

    config: ExperimentConfig
    bundle: EvalBundle
    filtered: list[VariantSeries]
    chunking: set[str]
    embedding: set[str]
    reranker: set[bool]


def open_page(title: str) -> Page:
    """Configure the page, then load the run selected in the sidebar."""
    st.set_page_config(page_title=title, layout="wide")
    config_path = REPO / "configs" / "experiment.yaml"
    if not config_path.is_file():
        st.error(f"Konfiguration nicht gefunden: {config_path}")
        st.stop()
    config = load_experiment(str(config_path), config_path.stat().st_mtime_ns)
    database = select_database(config.paths.results_db, config.paths.demo_db)
    testset = resolve_path(config.paths.testset)
    if not database.is_file():
        primary = resolve_path(config.paths.results_db)
        fallback = resolve_path(config.paths.demo_db)
        st.error(f"Ergebnisdatenbank nicht gefunden: {primary} oder {fallback}")
        st.stop()
    if not testset.is_file():
        st.error(f"Testset nicht gefunden: {testset}")
        st.stop()
    runs = load_runs(str(database), database.stat().st_mtime_ns)
    if not runs:
        st.error("Die Datenbank enthält keinen Lauf.")
        st.stop()
    run_id, chunking, embedding, reranker = sidebar(runs, config)
    try:
        bundle = load_bundle(
            str(database),
            database.stat().st_mtime_ns,
            str(testset),
            testset.stat().st_mtime_ns,
            str(config_path),
            config_path.stat().st_mtime_ns,
            run_id,
            config.dashboard.bootstrap_resamples,
            config.dashboard.bootstrap_seed,
            config.dashboard.ci_level,
            config.retrieval.hit_overlap_threshold,
        )
    except (OSError, ValueError) as exc:
        st.error(f"Der Lauf lässt sich nicht lesen: {exc}")
        st.stop()
    filtered = filter_series(
        bundle.series,
        chunking=chunking,
        embedding=embedding,
        reranker=reranker,
    )
    return Page(
        config=config,
        bundle=bundle,
        filtered=filtered,
        chunking=chunking,
        embedding=embedding,
        reranker=reranker,
    )


def sidebar(
    runs: list[RunRecord],
    config: ExperimentConfig,
) -> tuple[str, set[str], set[str], set[bool]]:
    """Run picker and the chunking, embedding, and reranker filters."""
    labels = [f"{run.timestamp[:19]} · {run.notes} · {run.run_id[:8]}" for run in runs]
    index = st.sidebar.selectbox(
        "Lauf",
        range(len(runs)),
        format_func=lambda item: labels[item],
        key="run_index",
    )
    chunking_ids = [spec.id for spec in config.chunking]
    embedding_ids = [spec.id for spec in config.embeddings]
    chunking = st.sidebar.multiselect(
        "Chunking",
        chunking_ids,
        default=chunking_ids,
        key="chunking",
    )
    embedding = st.sidebar.multiselect(
        "Embedding",
        embedding_ids,
        default=embedding_ids,
        key="embedding",
    )
    reranker_labels = st.sidebar.multiselect(
        "Reranker",
        ["aus", "an"],
        default=["aus", "an"],
        key="reranker",
    )
    chosen = runs[int(index)]
    return (
        chosen.run_id,
        set(chunking),
        set(embedding),
        {label == "an" for label in reranker_labels},
    )


def explainer(name: str) -> None:
    """Show the short explainer stored in ``app/content``."""
    with st.expander("Warum diese Ansicht?"):
        st.markdown(markdown(name))


def markdown(name: str) -> str:
    """Load one content file."""
    path = REPO / "app" / "content" / name
    return load_markdown(str(path), path.stat().st_mtime_ns).strip()
