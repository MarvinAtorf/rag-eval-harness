"""Tests for experiment config loading."""

from pathlib import Path

import pytest
import yaml
from pydantic import ValidationError

from rag_eval.config import (
    ChunkingSpec,
    ExperimentConfig,
    load_config,
    retrieval_config_hash,
)
from rag_eval.config import TestsetSettings as SamplingSettings
from rag_eval.judge import judge_config_hash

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
    assert config.testset.target_count == 56
    assert config.testset.max_shared_ngram == 5
    assert config.testset.refusal_answer == "nicht im Kontext"
    assert config.testset.blocklist == [
        "Text",
        "Abschnitt",
        "Passage",
        "oben",
        "hier genannt",
        "dieser Artikel",
        "genannt",
        "laut der Beschreibung",
        "laut den Angaben",
        "laut Definition",
        "beschrieben",
    ]
    assert config.testset.max_evidence_word_overlap == 0.6
    assert config.testset.min_answer_grounding == 0.5
    assert config.testset.max_digit_ratio == 0.25
    assert config.testset.max_short_line_ratio == 0.5
    assert config.testset.short_line_chars == 40
    assert config.device == "auto"
    by_embedding = {spec.id: spec for spec in config.embeddings}
    assert by_embedding["e5-small"].query_prefix == "query: "
    assert by_embedding["e5-small"].passage_prefix == "passage: "
    assert by_embedding["minilm"].query_prefix == ""
    assert by_embedding["bge-m3"].normalize is True
    assert by_embedding["bge-m3"].batch_size == 8
    assert config.generation.max_tokens == 512
    assert "{refusal_answer}" in config.generation.system_prompt
    assert "{question}" in config.generation.user_prompt
    assert "{context}" in config.generation.user_prompt
    assert config.pricing["claude-haiku-5-5"].input_per_mtok == 0.10
    assert config.pricing["claude-haiku-5-5"].output_per_mtok == 0.50
    assert config.pricing["claude-sonnet-5-5"].input_per_mtok == 2.00
    assert config.pricing["claude-sonnet-5-5"].output_per_mtok == 10.00
    assert config.llm.judge.model == "claude-sonnet-5-5"
    assert config.judge.max_tokens == 1024
    assert config.judge.consistency_repeats == 3
    assert config.judge.thinking == "between_tools"
    assert "{question}" in config.judge.user_prompt
    assert "{ground_truth}" in config.judge.user_prompt
    assert "{context}" in config.judge.user_prompt
    assert "{answer}" in config.judge.user_prompt
    for name in (
        "faithfulness",
        "answer_relevance",
        "context_recall",
        "answer_correctness",
    ):
        assert config.judge.system_prompt.count(f"{name} 1:") == 1
        assert config.judge.system_prompt.count(f"{name} 0.5:") == 1
        assert config.judge.system_prompt.count(f"{name} 0:") == 1
    assert "unabhängig von der sachlichen Richtigkeit" in config.judge.system_prompt
    assert config.judge.system_prompt.count("Beispiel:") == 3
    assert config.runner.n_per_k == 4
    assert config.runner.max_concurrency == 5
    assert config.runner.max_retries == 5
    assert config.runner.retry_base_seconds == 1
    assert config.runner.extra_variants == ["fixed_512__e5-small__k5__off"]
    assert config.dashboard.bootstrap_resamples == 1000
    assert config.dashboard.bootstrap_seed == 42
    assert config.dashboard.ci_level == 0.95
    assert config.dashboard.reference_chunking == "fixed_512"
    assert config.paths.results_db == Path("results/results.db")
    assert config.paths.demo_db == Path("demo/results.db")
    assert config.paths.attribution == Path("configs/attribution.yaml")


def test_dashboard_settings_do_not_change_stored_hashes() -> None:
    path = ROOT / "configs" / "experiment.yaml"
    config = load_config(path)
    raw = yaml.safe_load(path.read_text(encoding="utf-8"))
    raw["dashboard"]["bootstrap_seed"] = config.dashboard.bootstrap_seed + 1
    raw["dashboard"]["reference_chunking"] = "recursive_800"
    other = ExperimentConfig.model_validate(raw)
    assert retrieval_config_hash(config) == retrieval_config_hash(other)
    assert judge_config_hash(config) == judge_config_hash(other)


def test_reference_chunking_must_belong_to_the_grid() -> None:
    raw = yaml.safe_load(
        (ROOT / "configs" / "experiment.yaml").read_text(encoding="utf-8")
    )
    raw["dashboard"]["reference_chunking"] = "missing"
    with pytest.raises(ValidationError, match="reference_chunking"):
        ExperimentConfig.model_validate(raw)


def test_extra_variant_must_belong_to_the_grid() -> None:
    raw = yaml.safe_load(
        (ROOT / "configs" / "experiment.yaml").read_text(encoding="utf-8")
    )
    raw["runner"]["extra_variants"] = ["missing__variant__k5__off"]
    with pytest.raises(ValidationError, match="extra_variants not in the grid"):
        ExperimentConfig.model_validate(raw)


def test_testset_ratios_must_sum_to_one() -> None:
    raw = yaml.safe_load(
        (ROOT / "configs" / "experiment.yaml").read_text(encoding="utf-8")
    )
    raw["testset"]["factual_ratio"] = 0.5
    with pytest.raises(ValidationError):
        ExperimentConfig.model_validate(raw)


def test_testset_passage_window_must_be_ordered() -> None:
    with pytest.raises(ValidationError):
        SamplingSettings(
            target_count=4,
            factual_ratio=0.5,
            multi_hop_ratio=0.25,
            unanswerable_ratio=0.25,
            passage_min_chars=80,
            passage_max_chars=40,
            seed=1,
            review_sample=2,
            max_tokens=32,
            refusal_answer="nicht im Kontext",
            max_shared_ngram=5,
            max_evidence_word_overlap=0.6,
            min_answer_grounding=0.5,
            max_digit_ratio=0.25,
            max_short_line_ratio=0.5,
            short_line_chars=40,
            blocklist=["Text"],
        )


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
