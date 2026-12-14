"""Tests for experiment config loading."""

from pathlib import Path

import pytest
from pydantic import ValidationError

from rag_eval.config import ChunkingSpec, load_config

ROOT = Path(__file__).resolve().parents[1]


def test_start_grid_has_54_variants_and_one_baseline() -> None:
    config = load_config(ROOT / "configs" / "experiment.yaml")
    baselines = [variant for variant in config.variants if variant.is_baseline]
    by_id = {spec.id: spec for spec in config.chunking}

    assert len(config.variants) == 54
    assert len(baselines) == 1
    assert baselines[0].variant_id == "fixed_512__minilm__k5__off"
    assert by_id["recursive_800"].min_cut_ratio == 0.5
    assert by_id["semantic"].breakpoint_percentile == 90
    assert by_id["semantic"].min_size == 200
    assert by_id["semantic"].max_size == 1000
    assert by_id["semantic"].embedding_model == "paraphrase-multilingual-MiniLM-L12-v2"
    assert config.ingest.drop_sections == [
        "Einzelnachweise",
        "Literatur",
        "Weblinks",
        "Siehe auch",
    ]
    assert config.ingest.toc_pattern == r"^\d+(\.\d+)*\s+\S"


def test_chunking_spec_rejects_parameters_from_another_strategy() -> None:
    with pytest.raises(ValidationError):
        ChunkingSpec(
            id="fixed_512",
            strategy="fixed",
            size=512,
            overlap=0,
            min_cut_ratio=0.5,
        )
    with pytest.raises(ValidationError):
        ChunkingSpec(
            id="semantic",
            strategy="semantic",
            breakpoint_percentile=90,
            min_size=200,
            max_size=100,
            embedding_model="paraphrase-multilingual-MiniLM-L12-v2",
        )
