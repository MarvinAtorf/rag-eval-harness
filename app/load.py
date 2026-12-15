"""Cached read-only loaders for the Streamlit app."""

from pathlib import Path

import streamlit as st

from rag_eval.config import ExperimentConfig, load_config
from rag_eval.dashboard import (
    EvalBundle,
    RunRecord,
    assemble,
    read_chunks,
    read_generation,
    read_questions,
    read_retrieval,
    read_runs,
)

REPO = Path(__file__).resolve().parents[1]


def resolve_path(path: Path) -> Path:
    """Resolve a config path from the working directory or the repo root."""
    if path.is_absolute():
        return path
    from_cwd = Path.cwd() / path
    if from_cwd.exists():
        return from_cwd
    from_repo = REPO / path
    return from_repo if from_repo.exists() else from_cwd


def select_database(results_db: Path, demo_db: Path | None) -> Path:
    """Prefer the local results database and fall back to the committed demo.

    Streamlit Cloud clones the repo without ``results/results.db``. The demo
    snapshot is the file that deploy can read. When neither file exists, the
    local path is returned so the missing-file error names that location.
    """
    primary = resolve_path(results_db)
    if primary.is_file() or demo_db is None:
        return primary
    fallback = resolve_path(demo_db)
    return fallback if fallback.is_file() else primary


@st.cache_data(show_spinner=False)
def load_experiment(config_path: str, mtime_ns: int) -> ExperimentConfig:
    """Load experiment.yaml. ``mtime_ns`` invalidates the cache."""
    del mtime_ns
    return load_config(Path(config_path))


@st.cache_data(show_spinner=False)
def load_runs(db_path: str, mtime_ns: int) -> list[RunRecord]:
    """Load run rows. ``mtime_ns`` invalidates the cache."""
    del mtime_ns
    return read_runs(Path(db_path))


@st.cache_data(show_spinner=False)
def load_bundle(
    db_path: str,
    db_mtime_ns: int,
    testset_path: str,
    testset_mtime_ns: int,
    config_path: str,
    config_mtime_ns: int,
    run_id: str,
    resamples: int,
    seed: int,
    level: float,
    threshold: float,
) -> EvalBundle:
    """Assemble one run. File mtimes invalidate the cache. No model calls."""
    del db_mtime_ns, testset_mtime_ns, config_mtime_ns
    config = load_config(Path(config_path))
    return assemble(
        config.variants,
        read_questions(Path(testset_path)),
        read_retrieval(Path(db_path), run_id),
        read_generation(Path(db_path), run_id),
        read_chunks(Path(db_path)),
        hit_overlap_threshold=threshold,
        resamples=resamples,
        seed=seed,
        level=level,
    )


@st.cache_data(show_spinner=False)
def load_markdown(path: str, mtime_ns: int) -> str:
    """Read one explainer file. ``mtime_ns`` invalidates the cache."""
    del mtime_ns
    return Path(path).read_text(encoding="utf-8")
