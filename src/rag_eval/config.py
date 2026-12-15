"""Load and validate the experiment configuration."""

import hashlib
import json
import re
from itertools import product
from pathlib import Path
from typing import Literal, Self

import yaml
from pydantic import BaseModel, ConfigDict, Field, computed_field, model_validator


class ChunkingSpec(BaseModel):
    """One chunking strategy and its parameters.

    ``id`` is a label for variant ids. Sizes, overlap, the cut ratio, and the
    semantic percentile live in fields, not in the id string.
    """

    model_config = ConfigDict(extra="forbid")

    id: str = Field(min_length=1)
    strategy: Literal["fixed", "recursive", "semantic"]
    size: int | None = Field(default=None, ge=1)
    overlap: int | None = Field(default=None, ge=0)
    min_cut_ratio: float | None = Field(default=None, gt=0, le=1)
    breakpoint_percentile: float | None = Field(default=None, ge=0, le=100)
    min_size: int | None = Field(default=None, ge=1)
    max_size: int | None = Field(default=None, ge=1)
    embedding_model: str | None = None

    @model_validator(mode="after")
    def params_match_strategy(self) -> Self:
        """Require the parameters that belong to this strategy and no others."""
        expected = {
            "fixed": ("size", "overlap"),
            "recursive": ("size", "overlap", "min_cut_ratio"),
            "semantic": (
                "breakpoint_percentile",
                "min_size",
                "max_size",
                "embedding_model",
            ),
        }[self.strategy]
        param_names = (
            "size",
            "overlap",
            "min_cut_ratio",
            "breakpoint_percentile",
            "min_size",
            "max_size",
            "embedding_model",
        )
        missing = [name for name in expected if getattr(self, name) is None]
        unexpected = [
            name
            for name in param_names
            if name not in expected and getattr(self, name) is not None
        ]
        if missing or unexpected:
            required = ", ".join(expected)
            raise ValueError(f"{self.id} ({self.strategy}) requires only {required}")
        if self.strategy in {"fixed", "recursive"} and self.overlap is not None:
            if self.size is not None and self.overlap >= self.size:
                raise ValueError(f"{self.id} overlap must be smaller than size")
        if (
            self.strategy == "semantic"
            and self.min_size is not None
            and self.max_size is not None
            and self.max_size < self.min_size
        ):
            raise ValueError(f"{self.id} max_size must be >= min_size")
        if self.embedding_model is not None and not self.embedding_model.strip():
            raise ValueError(f"{self.id} embedding_model must not be empty")
        return self


class EmbeddingSpec(BaseModel):
    """An embedding model in the experiment grid."""

    model_config = ConfigDict(extra="forbid")

    id: str = Field(min_length=1)
    model: str = Field(min_length=1)
    query_prefix: str
    passage_prefix: str
    normalize: bool
    batch_size: int = Field(ge=1)


class BaselineSpec(BaseModel):
    """The tutorial-default variant that every run must include."""

    model_config = ConfigDict(extra="forbid")

    chunking: str = Field(min_length=1)
    embedding: str = Field(min_length=1)
    top_k: int = Field(ge=1)
    reranker: bool


class RetrievalSettings(BaseModel):
    """Retrieval limits and the hit-overlap threshold."""

    model_config = ConfigDict(extra="forbid")

    hit_overlap_threshold: float = Field(ge=0, le=1)
    top_n: int = Field(ge=1)
    k_max: int = Field(ge=1)
    k_max_with_reranker: int = Field(ge=1)


class DashboardSettings(BaseModel):
    """Bootstrap intervals and the chunking used to rebuild document text."""

    model_config = ConfigDict(extra="forbid")

    bootstrap_resamples: int = Field(ge=1)
    bootstrap_seed: int
    ci_level: float = Field(gt=0, lt=1)
    reference_chunking: str = Field(min_length=1)


class RunnerSettings(BaseModel):
    """How many variants to judge, and how LLM calls are paced."""

    model_config = ConfigDict(extra="forbid")

    n_per_k: int = Field(ge=1)
    max_concurrency: int = Field(ge=1)
    max_retries: int = Field(ge=0)
    retry_base_seconds: float = Field(gt=0)
    extra_variants: list[str] = Field(default_factory=list)

    @model_validator(mode="after")
    def extra_ids_are_usable(self) -> Self:
        """Reject duplicate or blank variant ids."""
        if any(not variant_id.strip() for variant_id in self.extra_variants):
            raise ValueError("runner extra_variants must not be empty")
        if len(self.extra_variants) != len(set(self.extra_variants)):
            raise ValueError("runner extra_variants must be unique")
        return self


class RerankerSettings(BaseModel):
    """Reranker model and the on/off options in the grid."""

    model_config = ConfigDict(extra="forbid")

    model: str = Field(min_length=1)
    enabled: list[bool] = Field(min_length=1)


class LLMEndpoint(BaseModel):
    """Provider and model name for one LLM role."""

    model_config = ConfigDict(extra="forbid")

    provider: str = Field(min_length=1)
    model: str = Field(min_length=1)


class LLMConfig(BaseModel):
    """Generator and judge models."""

    model_config = ConfigDict(extra="forbid")

    generator: LLMEndpoint
    judge: LLMEndpoint
    temperature: float


class GenerationSettings(BaseModel):
    """Prompt templates and the token budget for answer generation."""

    model_config = ConfigDict(extra="forbid")

    max_tokens: int = Field(ge=1)
    system_prompt: str = Field(min_length=1)
    user_prompt: str = Field(min_length=1)
    context_block: str = Field(min_length=1)

    @model_validator(mode="after")
    def placeholders_present(self) -> Self:
        """Reject templates that cannot be filled at generation time."""
        required = {
            "system_prompt": ("{refusal_answer}",),
            "user_prompt": ("{question}", "{context}"),
            "context_block": ("{index}", "{doc}", "{text}"),
        }
        missing = [
            f"{field} must contain {placeholder}"
            for field, placeholders in required.items()
            for placeholder in placeholders
            if placeholder not in getattr(self, field)
        ]
        if missing:
            raise ValueError("; ".join(missing))
        return self


class JudgeSettings(BaseModel):
    """Prompt templates and the token budget for the LLM judge."""

    model_config = ConfigDict(extra="forbid")

    max_tokens: int = Field(ge=1)
    consistency_repeats: int = Field(ge=1)
    thinking: Literal["disabled", "between_tools"]
    system_prompt: str = Field(min_length=1)
    user_prompt: str = Field(min_length=1)

    @model_validator(mode="after")
    def placeholders_present(self) -> Self:
        """Reject a prompt that cannot name the four metrics or fill the case."""
        required = ("{question}", "{ground_truth}", "{context}", "{answer}")
        missing = [
            f"user_prompt must contain {placeholder}"
            for placeholder in required
            if placeholder not in self.user_prompt
        ]
        for name in (
            "faithfulness",
            "answer_relevance",
            "context_recall",
            "answer_correctness",
            "0.5",
        ):
            if name not in self.system_prompt:
                missing.append(f"system_prompt must contain {name}")
        if missing:
            raise ValueError("; ".join(missing))
        return self


class ModelPrice(BaseModel):
    """USD price per million tokens for one model."""

    model_config = ConfigDict(extra="forbid")

    input_per_mtok: float = Field(ge=0)
    output_per_mtok: float = Field(ge=0)


class IngestSettings(BaseModel):
    """Headings that end the body, and the table-of-contents line pattern."""

    model_config = ConfigDict(extra="forbid")

    drop_sections: list[str] = Field(min_length=1)
    toc_pattern: str = Field(min_length=1)

    @model_validator(mode="after")
    def toc_pattern_compiles(self) -> Self:
        """Reject a table-of-contents pattern that is not a valid regex."""
        try:
            re.compile(self.toc_pattern)
        except re.error as exc:
            message = f"invalid toc_pattern: {exc}"
            raise ValueError(message) from exc
        return self


class TestsetSettings(BaseModel):
    """How many questions to draw, and how a draft is accepted."""

    model_config = ConfigDict(extra="forbid")

    target_count: int = Field(ge=1)
    factual_ratio: float = Field(ge=0, le=1)
    multi_hop_ratio: float = Field(ge=0, le=1)
    unanswerable_ratio: float = Field(ge=0, le=1)
    passage_min_chars: int = Field(ge=1)
    passage_max_chars: int = Field(ge=1)
    seed: int
    review_sample: int = Field(ge=1)
    max_tokens: int = Field(ge=1)
    refusal_answer: str = Field(min_length=1)
    max_shared_ngram: int = Field(ge=1)
    max_evidence_word_overlap: float = Field(ge=0, le=1)
    min_answer_grounding: float = Field(ge=0, le=1)
    max_digit_ratio: float = Field(ge=0, le=1)
    max_short_line_ratio: float = Field(ge=0, le=1)
    short_line_chars: int = Field(ge=1)
    blocklist: list[str] = Field(min_length=1)

    @model_validator(mode="after")
    def ratios_and_bounds(self) -> Self:
        """Reject a mix or a passage window that cannot be sampled."""
        total = self.factual_ratio + self.multi_hop_ratio + self.unanswerable_ratio
        if abs(total - 1.0) > 1e-6:
            raise ValueError("testset ratios must sum to 1")
        if self.passage_min_chars >= self.passage_max_chars:
            raise ValueError("passage_min_chars must be < passage_max_chars")
        if self.review_sample > self.target_count:
            raise ValueError("review_sample must be <= target_count")
        if any(not phrase.strip() for phrase in self.blocklist):
            raise ValueError("blocklist entries must not be empty")
        return self


class PathsConfig(BaseModel):
    """Filesystem locations used by the harness."""

    model_config = ConfigDict(extra="forbid")

    raw_dir: Path
    testset: Path
    results_db: Path
    demo_db: Path
    attribution: Path
    cache_dir: Path
    chroma_dir: Path


class Variant(BaseModel):
    """One pipeline combination from the experiment grid."""

    model_config = ConfigDict(extra="forbid")

    variant_id: str
    chunking: str
    embedding: str
    top_k: int
    reranker: bool
    is_baseline: bool


class ExperimentConfig(BaseModel):
    """Validated experiment grid loaded from YAML."""

    model_config = ConfigDict(extra="forbid")

    ingest: IngestSettings
    chunking: list[ChunkingSpec] = Field(min_length=1)
    embeddings: list[EmbeddingSpec] = Field(min_length=1)
    top_k: list[int] = Field(min_length=1)
    reranker: RerankerSettings
    baseline: BaselineSpec
    retrieval: RetrievalSettings
    runner: RunnerSettings
    dashboard: DashboardSettings
    llm: LLMConfig
    generation: GenerationSettings
    judge: JudgeSettings
    testset: TestsetSettings
    device: str = Field(min_length=1)
    paths: PathsConfig
    pricing: dict[str, ModelPrice]

    @computed_field
    @property
    def variants(self) -> list[Variant]:
        """Cartesian product of chunking, embedding, top-k, and reranker."""
        return expand_variants(self)

    @model_validator(mode="after")
    def validate_grid(self) -> Self:
        """Reject a grid that cannot produce a unique baseline variant."""
        chunking_ids = [spec.id for spec in self.chunking]
        embedding_ids = [spec.id for spec in self.embeddings]
        if len(chunking_ids) != len(set(chunking_ids)):
            raise ValueError("chunking ids must be unique")
        if len(embedding_ids) != len(set(embedding_ids)):
            raise ValueError("embedding ids must be unique")
        if self.baseline.chunking not in chunking_ids:
            raise ValueError("baseline chunking is not in the grid")
        if self.baseline.embedding not in embedding_ids:
            raise ValueError("baseline embedding is not in the grid")
        if self.baseline.top_k not in self.top_k:
            raise ValueError("baseline top_k is not in the grid")
        if self.baseline.reranker not in self.reranker.enabled:
            raise ValueError("baseline reranker flag is not in the grid")
        if any(k < 1 for k in self.top_k):
            raise ValueError("top_k values must be >= 1")
        if self.retrieval.k_max < max(self.top_k):
            raise ValueError("k_max must be >= every top_k")
        if self.retrieval.k_max_with_reranker < self.retrieval.k_max:
            raise ValueError("k_max_with_reranker must be >= k_max")
        variant_ids = [variant.variant_id for variant in self.variants]
        if len(variant_ids) != len(set(variant_ids)):
            raise ValueError("variant ids must be unique")
        baseline_count = sum(variant.is_baseline for variant in self.variants)
        if baseline_count != 1:
            raise ValueError("grid must contain exactly one baseline variant")
        known = {variant.variant_id for variant in self.variants}
        unknown = [
            variant_id
            for variant_id in self.runner.extra_variants
            if variant_id not in known
        ]
        if unknown:
            preview = ", ".join(unknown)
            raise ValueError(f"runner extra_variants not in the grid: {preview}")
        if self.dashboard.reference_chunking not in chunking_ids:
            raise ValueError("dashboard reference_chunking is not in the grid")
        return self


def expand_variants(config: ExperimentConfig) -> list[Variant]:
    """Build one variant for every combination in the grid."""
    variants: list[Variant] = []
    combinations = product(
        config.chunking,
        config.embeddings,
        config.top_k,
        config.reranker.enabled,
    )
    for chunking, embedding, top_k, reranker_enabled in combinations:
        suffix = "rerank" if reranker_enabled else "off"
        variant_id = f"{chunking.id}__{embedding.id}__k{top_k}__{suffix}"
        is_baseline = (
            chunking.id == config.baseline.chunking
            and embedding.id == config.baseline.embedding
            and top_k == config.baseline.top_k
            and reranker_enabled == config.baseline.reranker
        )
        variants.append(
            Variant(
                variant_id=variant_id,
                chunking=chunking.id,
                embedding=embedding.id,
                top_k=top_k,
                reranker=reranker_enabled,
                is_baseline=is_baseline,
            )
        )
    return variants


def load_config(path: Path) -> ExperimentConfig:
    """Load an experiment YAML file and validate it."""
    raw = yaml.safe_load(path.read_text(encoding="utf-8"))
    if not isinstance(raw, dict):
        message = f"expected a mapping in {path}"
        raise ValueError(message)
    return ExperimentConfig.model_validate(raw)


def experiment_hash(config: ExperimentConfig) -> str:
    """Return a stable hash of the experiment settings, ignoring derived variants."""
    payload = config.model_dump(mode="json", exclude={"variants"})
    raw = json.dumps(payload, sort_keys=True, ensure_ascii=False)
    return hashlib.sha256(raw.encode()).hexdigest()


def retrieval_config_hash(config: ExperimentConfig) -> str:
    """Hash the settings that change stored retrieval rows.

    Prompts, prices, testset sampling, paths, runner limits, and dashboard
    settings are omitted.
    ``top_n`` is omitted because it does not change the retrieved chunks.
    """
    payload = {
        "device": config.device,
        "ingest": config.ingest.model_dump(mode="json"),
        "chunking": [
            spec.model_dump(mode="json", exclude_none=True) for spec in config.chunking
        ],
        "embeddings": [spec.model_dump(mode="json") for spec in config.embeddings],
        "top_k": list(config.top_k),
        "reranker": config.reranker.model_dump(mode="json"),
        "retrieval": config.retrieval.model_dump(mode="json", exclude={"top_n"}),
    }
    raw = json.dumps(payload, sort_keys=True, ensure_ascii=False)
    return hashlib.sha256(raw.encode()).hexdigest()
