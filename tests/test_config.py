"""Tests for experiment config loading."""

from pathlib import Path

from rag_eval.config import load_config

ROOT = Path(__file__).resolve().parents[1]


def test_start_grid_has_54_variants_and_one_baseline() -> None:
    config = load_config(ROOT / "configs" / "experiment.yaml")
    baselines = [variant for variant in config.variants if variant.is_baseline]

    assert len(config.variants) == 54
    assert len(baselines) == 1
    assert baselines[0].variant_id == "fixed_512__minilm__k5__off"
