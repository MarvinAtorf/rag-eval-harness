"""Run retrieval, then generation and judging for the selected variants."""

from __future__ import annotations

import asyncio
import json
import sqlite3
import subprocess
from collections.abc import Awaitable, Callable
from pathlib import Path

import typer
import yaml
from pydantic import BaseModel, ConfigDict, Field
from rich.console import Console
from rich.progress import BarColumn, Progress, TextColumn, TimeElapsedColumn
from rich.table import Table

from rag_eval.cache import embed_texts, lookup_structured, lookup_text
from rag_eval.config import (
    EmbeddingSpec,
    ExperimentConfig,
    ModelPrice,
    Variant,
    retrieval_config_hash,
)
from rag_eval.embeddings import model_is_downloaded, resolve_device
from rag_eval.generation import (
    GenerationResult,
    chunk_ids_from_retrieval,
    generate_one,
    generation_prompt,
    is_refusal,
    retrieval_by_question,
)
from rag_eval.index import build_collections, ensure_chunks, query_collection
from rag_eval.ingest import load_documents
from rag_eval.judge import (
    JudgeResult,
    JudgeScores,
    judge_config_hash,
    judge_one,
    judge_prompt,
)
from rag_eval.metrics import (
    RetrievalResult,
    ScoredChunk,
    VariantSummary,
    select_top_variants,
    summarize,
)
from rag_eval.retrieval import RERANKERS, collect_results
from rag_eval.storage import (
    generated_question_ids,
    judged_question_ids,
    latest_run,
    mean_true_costs,
    read_chunks_by_ids,
    read_generation_results,
    read_retrieval_results,
    record_run_selection,
    retrieval_is_complete,
    set_run_config_hash,
    start_run,
    write_retrieval_results,
    write_variants,
)
from rag_eval.testset import TestItem, load_testset

SleepFn = Callable[[float], Awaitable[None]]
ConfirmFn = Callable[["CostEstimate"], bool]
_MILLION = 1_000_000
_RETRY_STATUS = frozenset({429, 500, 502, 503, 529})


class RunAborted(Exception):
    """The operator declined the cost estimate."""


class QuestionJob(BaseModel):
    """One variant-question pair for a stage."""

    model_config = ConfigDict(extra="forbid")

    variant_id: str
    question_id: str


class StageEstimate(BaseModel):
    """How many calls one stage will make, and what the uncached ones may cost."""

    model_config = ConfigDict(extra="forbid")

    stage: str
    calls: int = Field(ge=0)
    uncached: int = Field(ge=0)
    estimated_usd: float = Field(ge=0)


class CostEstimate(BaseModel):
    """Generation and judge estimates for the variants about to run."""

    model_config = ConfigDict(extra="forbid")

    stages: list[StageEstimate]

    @property
    def estimated_usd(self) -> float:
        """Sum of the stage estimates."""
        return sum(stage.estimated_usd for stage in self.stages)


class VariantRunSummary(BaseModel):
    """Retrieval and judge metrics for one selected variant."""

    model_config = ConfigDict(extra="forbid")

    variant_id: str
    is_baseline: bool
    hit_rate: float
    mrr: float
    faithfulness: float
    relevance: float
    recall: float
    correctness: float
    refusal_rate: float
    mean_context_chars: float
    mean_latency_ms: float
    true_cost_per_question: float


class RunReport(BaseModel):
    """What one invocation of ``rag-eval run`` spent and how the variants scored."""

    model_config = ConfigDict(extra="forbid")

    run_id: str
    variants: list[VariantRunSummary]
    billed_usd: float = Field(ge=0)
    true_cost_usd: float = Field(ge=0)


def select_run_variants(
    summaries: list[VariantSummary],
    variants: list[Variant],
    *,
    n_per_k: int,
    extra_variant_ids: list[str],
) -> list[Variant]:
    """Keep the per-k shortlist, the baseline, and any extra variants, once each."""
    if n_per_k < 1:
        raise ValueError("n_per_k must be >= 1")
    by_id = {variant.variant_id: variant for variant in variants}
    chosen: list[str] = []
    seen: set[str] = set()

    def add(variant_id: str) -> None:
        if variant_id in seen:
            return
        if variant_id not in by_id:
            raise ValueError(f"unknown variant {variant_id}")
        seen.add(variant_id)
        chosen.append(variant_id)

    for summary in select_top_variants(summaries, n_per_k):
        add(summary.variant_id)
    for variant in variants:
        if variant.is_baseline:
            add(variant.variant_id)
    for variant_id in extra_variant_ids:
        add(variant_id)
    return [by_id[variant_id] for variant_id in chosen]


def token_heuristic_usd(text: str, max_tokens: int, price: ModelPrice) -> float:
    """Price a prompt from character length when no historical call cost exists."""
    tokens_in = len(text) / 4
    return (
        tokens_in * price.input_per_mtok + max_tokens * price.output_per_mtok
    ) / _MILLION


def is_retryable(exc: BaseException) -> bool:
    """Return whether an LLM error is a rate limit, overload, or transient fault."""
    from anthropic import (
        APIConnectionError,
        APIStatusError,
        APITimeoutError,
        RateLimitError,
    )

    if isinstance(exc, (RateLimitError, APIConnectionError, APITimeoutError)):
        return True
    status = getattr(exc, "status_code", None)
    return isinstance(exc, APIStatusError) and status in _RETRY_STATUS


async def call_with_backoff[T](
    fn: Callable[[], T],
    *,
    max_retries: int,
    base_seconds: float,
    sleep: SleepFn,
) -> T:
    """Run ``fn`` in a thread, retrying transient API errors with exponential delay.

    ``max_retries`` counts retries after the first attempt. The last error is
    raised when those retries are exhausted.
    """
    attempt = 0
    while True:
        try:
            return await asyncio.to_thread(fn)
        except Exception as exc:
            if not is_retryable(exc) or attempt >= max_retries:
                raise
            await sleep(base_seconds * (2**attempt))
            attempt += 1


def estimate_cost(
    config: ExperimentConfig,
    items: list[TestItem],
    run_id: str,
    variants: list[Variant],
) -> CostEstimate:
    """Count uncached generation and judge calls without calling the API.

    A stored judgement counts only when its ``judge_config_hash`` is the current
    judge config. Scores left by an older rubric are uncached judge calls.
    A known correct refusal is not a judge call. An answer that is not known
    yet counts as one uncached judge call.
    """
    generation_mean, judge_mean = mean_true_costs(config.paths.results_db)
    generation_price = _price_for(config, config.llm.generator.model)
    judge_price = _price_for(config, config.llm.judge.model)
    current_hash = judge_config_hash(config)
    generation_calls = 0
    generation_uncached = 0
    generation_fallback = 0.0
    judge_calls = 0
    judge_uncached = 0
    judge_fallback = 0.0
    for variant in variants:
        stored = {
            row.question_id: row
            for row in read_generation_results(
                config.paths.results_db, run_id, variant.variant_id
            )
        }
        done = judged_question_ids(
            config.paths.results_db,
            run_id,
            variant.variant_id,
            current_hash,
        )
        retrieval = retrieval_by_question(config, run_id, variant.variant_id)
        for item in items:
            if item.question_id in done:
                continue
            if item.question_id not in retrieval:
                raise ValueError(f"retrieval results missing for {item.question_id}")
            chunks = _chunks_for(config, retrieval[item.question_id], item.question_id)
            answer = _known_answer(
                config,
                item,
                chunks,
                stored.get(item.question_id),
            )
            if item.question_id not in stored:
                generation_calls += 1
                if answer is None:
                    generation_uncached += 1
                    system, prompt = generation_prompt(config, item, chunks)
                    generation_fallback += token_heuristic_usd(
                        system + prompt,
                        config.generation.max_tokens,
                        generation_price,
                    )
            if answer is None:
                judge_calls += 1
                judge_uncached += 1
                system, prompt = judge_prompt(config, item, "", chunks)
                judge_fallback += token_heuristic_usd(
                    system + prompt,
                    config.judge.max_tokens,
                    judge_price,
                )
                continue
            if _correct_refusal(item, answer, config.testset.refusal_answer):
                continue
            judge_calls += 1
            system, prompt = judge_prompt(config, item, answer, chunks)
            cached = lookup_structured(
                model=config.llm.judge.model,
                system=system,
                prompt=prompt,
                temperature=config.llm.temperature,
                max_tokens=config.judge.max_tokens,
                output_type=JudgeScores,
                cache_dir=config.paths.cache_dir,
                thinking=config.judge.thinking,
            )
            if cached is None:
                judge_uncached += 1
                judge_fallback += token_heuristic_usd(
                    system + prompt,
                    config.judge.max_tokens,
                    judge_price,
                )
    return CostEstimate(
        stages=[
            StageEstimate(
                stage="generation",
                calls=generation_calls,
                uncached=generation_uncached,
                estimated_usd=_stage_usd(
                    generation_uncached, generation_mean, generation_fallback
                ),
            ),
            StageEstimate(
                stage="judge",
                calls=judge_calls,
                uncached=judge_uncached,
                estimated_usd=_stage_usd(judge_uncached, judge_mean, judge_fallback),
            ),
        ]
    )


def summarize_selected(
    config: ExperimentConfig,
    items: list[TestItem],
    run_id: str,
    variants: list[Variant],
) -> list[VariantRunSummary]:
    """Build one summary per variant, best correctness first."""
    selected_ids = {variant.variant_id for variant in variants}
    retrieval_rows = [
        _as_retrieval(row)
        for row in read_retrieval_results(config.paths.results_db, run_id)
        if row["variant_id"] in selected_ids
    ]
    retrieval_summary = {
        summary.variant_id: summary
        for summary in summarize(retrieval_rows, items, variants)
    }
    by_retrieval = {(row.variant_id, row.question_id): row for row in retrieval_rows}
    rows: list[VariantRunSummary] = []
    for variant in variants:
        generated = {
            row.question_id: row
            for row in read_generation_results(
                config.paths.results_db, run_id, variant.variant_id
            )
        }
        faithfulness: list[float] = []
        relevance: list[float] = []
        recall: list[float] = []
        correctness: list[float] = []
        refusals: list[bool] = []
        contexts: list[int] = []
        latencies: list[float] = []
        costs: list[float] = []
        for item in items:
            answer = generated.get(item.question_id)
            retrieved = by_retrieval.get((variant.variant_id, item.question_id))
            if answer is None or retrieved is None:
                raise ValueError(
                    f"missing results for {variant.variant_id} {item.question_id}"
                )
            if (
                answer.faithfulness is None
                or answer.answer_relevance is None
                or answer.context_recall is None
                or answer.answer_correctness is None
            ):
                raise ValueError(
                    f"missing judge scores for {variant.variant_id} {item.question_id}"
                )
            faithfulness.append(answer.faithfulness)
            relevance.append(answer.answer_relevance)
            recall.append(answer.context_recall)
            correctness.append(answer.answer_correctness)
            refusals.append(answer.refused)
            contexts.append(retrieved.context_chars)
            latencies.append(
                retrieved.retrieval_latency_ms
                + retrieved.rerank_latency_ms
                + answer.latency_ms
            )
            costs.append(answer.cost_usd + (answer.judge_cost_usd or 0.0))
        count = len(items)
        retrieval = retrieval_summary[variant.variant_id]
        rows.append(
            VariantRunSummary(
                variant_id=variant.variant_id,
                is_baseline=variant.is_baseline,
                hit_rate=retrieval.hit_rate,
                mrr=retrieval.mrr,
                faithfulness=_mean(faithfulness),
                relevance=_mean(relevance),
                recall=_mean(recall),
                correctness=_mean(correctness),
                refusal_rate=(sum(1 for refused in refusals if refused) / count),
                mean_context_chars=_mean([float(value) for value in contexts]),
                mean_latency_ms=_mean(latencies),
                true_cost_per_question=_mean(costs),
            )
        )
    return sorted(rows, key=lambda row: (-row.correctness, row.variant_id))


def run_retrieval(
    experiment: ExperimentConfig,
    console: Console,
) -> tuple[str, list[VariantSummary]]:
    """Score every grid variant and store a retrieval run."""
    device = resolve_device(experiment.device)
    console.print(f"Embedding device: {device}")
    for spec in experiment.embeddings:
        if spec.model == "BAAI/bge-m3" and not model_is_downloaded(spec.model):
            console.print(
                "BAAI/bge-m3 is not cached yet and downloads about 2.2 GB on first run."
            )
    documents = load_documents(
        experiment.paths.raw_dir,
        experiment.ingest.drop_sections,
        experiment.ingest.toc_pattern,
    )
    if not documents:
        raise ValueError(f"No documents in {experiment.paths.raw_dir}")
    if not experiment.paths.testset.exists():
        raise ValueError(f"No testset at {experiment.paths.testset}")
    items = load_testset(experiment.paths.testset)
    embed = _embedder(experiment)
    chunks = ensure_chunks(experiment, documents, embed)

    def embed_passages(spec: EmbeddingSpec, texts: list[str]) -> list[list[float]]:
        return embed_texts(
            spec.model,
            texts,
            experiment.paths.cache_dir,
            normalize=spec.normalize,
            batch_size=spec.batch_size,
            device=device,
        )

    with Progress(
        TextColumn("{task.description}"),
        BarColumn(),
        TextColumn("{task.completed}/{task.total}"),
        TimeElapsedColumn(),
        console=console,
    ) as progress:
        tasks: dict[str, int] = {}

        def on_progress(name: str, done: int, total: int) -> None:
            task_id = tasks.get(name)
            if task_id is None:
                task_id = progress.add_task(name, total=max(total, 1))
                tasks[name] = task_id
            progress.update(task_id, completed=done, total=max(total, 1))

        client = build_collections(
            chunks,
            experiment.chunking,
            experiment.embeddings,
            chroma_dir=experiment.paths.chroma_dir,
            embed=embed_passages,
            on_progress=on_progress,
        )

    def embed_query(spec: EmbeddingSpec, text: str) -> list[float]:
        return embed_passages(spec, [text])[0]

    def search(name: str, vector: list[float], k: int) -> list[ScoredChunk]:
        return query_collection(client.get_collection(name), vector, k)

    def rerank(query: str, passages: list[str]) -> list[float]:
        return RERANKERS["cross-encoder"](
            experiment.reranker.model,
            query,
            passages,
            device=device,
        )

    results = collect_results(
        items,
        experiment.variants,
        experiment.embeddings,
        [spec.id for spec in experiment.chunking],
        embed_query=embed_query,
        search=search,
        rerank=rerank,
        k_max=experiment.retrieval.k_max,
        k_max_with_reranker=experiment.retrieval.k_max_with_reranker,
        threshold=experiment.retrieval.hit_overlap_threshold,
    )
    run_id = start_run(
        experiment.paths.results_db,
        retrieval_config_hash(experiment),
        "retrieval",
    )
    write_variants(experiment.paths.results_db, experiment.variants)
    write_retrieval_results(experiment.paths.results_db, run_id, results)
    return run_id, summarize(results, items, experiment.variants)


def resolve_retrieval_run(
    config: ExperimentConfig,
    items: list[TestItem],
    config_path: Path,
    console: Console,
) -> tuple[str, bool]:
    """Reuse the latest complete retrieval run, or build a new one.

    The second value is true when retrieval ran in this call.
    """
    digest = retrieval_config_hash(config)
    variant_ids = [variant.variant_id for variant in config.variants]
    question_ids = [item.question_id for item in items]
    try:
        record = latest_run(config.paths.results_db)
    except ValueError:
        record = None
    covered = record is not None and retrieval_is_complete(
        config.paths.results_db,
        record.run_id,
        variant_ids,
        question_ids,
    )
    if record is not None and covered and record.config_hash == digest:
        console.print(f"Reusing retrieval run {record.run_id}")
        return record.run_id, False
    if (
        record is not None
        and covered
        and _retrieval_yaml_matches(record.git_commit, config_path)
    ):
        set_run_config_hash(config.paths.results_db, record.run_id, digest)
        console.print(f"Reusing retrieval run {record.run_id}")
        return record.run_id, False
    run_id, summaries = run_retrieval(config, console)
    _render_rankings(summaries, console)
    return run_id, True


def execute_run(
    config: ExperimentConfig,
    config_path: Path,
    *,
    n_per_k: int | None = None,
    assume_yes: bool = False,
    console: Console | None = None,
    confirm: ConfirmFn | None = None,
    sleep: SleepFn | None = None,
) -> RunReport:
    """Select variants, estimate cost, then generate and judge."""
    output = console if console is not None else Console()
    if not config.paths.testset.exists():
        raise ValueError(f"No testset at {config.paths.testset}")
    per_k = config.runner.n_per_k if n_per_k is None else n_per_k
    if per_k < 1:
        raise ValueError("n_per_k must be >= 1")
    items = load_testset(config.paths.testset)
    run_id, _fresh = resolve_retrieval_run(config, items, config_path, output)
    retrieval_rows = [
        _as_retrieval(row)
        for row in read_retrieval_results(config.paths.results_db, run_id)
    ]
    summaries = summarize(retrieval_rows, items, config.variants)
    selected = select_run_variants(
        summaries,
        config.variants,
        n_per_k=per_k,
        extra_variant_ids=config.runner.extra_variants,
    )
    output.print(f"Selected {len(selected)} variants")
    for variant in selected:
        marker = " baseline" if variant.is_baseline else ""
        output.print(f"  {variant.variant_id}{marker}")
    estimate = estimate_cost(config, items, run_id, selected)
    render_estimate(estimate, output)
    if not assume_yes:
        accepted = (
            confirm(estimate)
            if confirm is not None
            else typer.confirm("Start generation and judging?", default=False)
        )
        if not accepted:
            raise RunAborted
    record_run_selection(
        config.paths.results_db,
        run_id,
        [variant.variant_id for variant in selected],
    )
    report = run_selected_variants(
        config,
        items,
        run_id,
        selected,
        console=output,
        sleep=sleep,
    )
    render_summary(report, output)
    return report


def run_selected_variants(
    config: ExperimentConfig,
    items: list[TestItem],
    run_id: str,
    variants: list[Variant],
    *,
    console: Console | None = None,
    sleep: SleepFn | None = None,
) -> RunReport:
    """Generate missing answers, then judge rows that are not current."""
    output = console if console is not None else Console()
    with Progress(
        TextColumn("{task.description}"),
        BarColumn(),
        TextColumn("{task.completed}/{task.total}"),
        TimeElapsedColumn(),
        console=output,
    ) as progress:
        generated, judged = asyncio.run(
            _run_stages(
                config,
                items,
                run_id,
                variants,
                progress=progress,
                sleep=sleep if sleep is not None else asyncio.sleep,
            )
        )
    rows = summarize_selected(config, items, run_id, variants)
    billed = sum(row.billed_usd for row in generated) + sum(
        row.judge_billed_usd for row in judged
    )
    true_cost = sum(row.true_cost_per_question * len(items) for row in rows)
    return RunReport(
        run_id=run_id,
        variants=rows,
        billed_usd=billed,
        true_cost_usd=true_cost,
    )


def render_estimate(estimate: CostEstimate, console: Console) -> None:
    """Print one cost row per stage."""
    table = Table(title="Cost estimate")
    table.add_column("stage")
    table.add_column("calls", justify="right")
    table.add_column("uncached", justify="right")
    table.add_column("estimated USD", justify="right")
    for stage in estimate.stages:
        table.add_row(
            stage.stage,
            str(stage.calls),
            str(stage.uncached),
            f"${stage.estimated_usd:.4f}",
        )
    calls = sum(stage.calls for stage in estimate.stages)
    uncached = sum(stage.uncached for stage in estimate.stages)
    table.add_row(
        "total",
        str(calls),
        str(uncached),
        f"${estimate.estimated_usd:.4f}",
        style="bold",
    )
    console.print(table)


def render_summary(report: RunReport, console: Console) -> None:
    """Print the per-variant summary, with the baseline highlighted.

    A full grid of eleven columns is wider than a typical terminal, and a
    console wider than the terminal just wraps mid-cell. Narrow terminals get
    one variant on three short lines instead.
    """
    if console.width >= 150:
        _render_summary_table(report, console)
    else:
        _render_summary_compact(report, console)
    console.print(f"Billed this run ${report.billed_usd:.6f}")
    console.print(f"True cost ${report.true_cost_usd:.6f}")


def _render_summary_table(report: RunReport, console: Console) -> None:
    table = Table(title="Run summary")
    for heading, justify in (
        ("variant", "left"),
        ("hit@k", "right"),
        ("MRR", "right"),
        ("faithfulness", "right"),
        ("relevance", "right"),
        ("recall", "right"),
        ("correctness", "right"),
        ("refusal", "right"),
        ("context", "right"),
        ("latency ms", "right"),
        ("USD/q", "right"),
    ):
        table.add_column(heading, justify=justify, no_wrap=True)
    for row in report.variants:
        table.add_row(
            row.variant_id,
            f"{row.hit_rate:.3f}",
            f"{row.mrr:.3f}",
            f"{row.faithfulness:.3f}",
            f"{row.relevance:.3f}",
            f"{row.recall:.3f}",
            f"{row.correctness:.3f}",
            f"{row.refusal_rate:.3f}",
            f"{row.mean_context_chars:.0f}",
            f"{row.mean_latency_ms:.1f}",
            f"${row.true_cost_per_question:.6f}",
            style="bold yellow" if row.is_baseline else None,
        )
    console.print(table)


def _render_summary_compact(report: RunReport, console: Console) -> None:
    console.print("Run summary")
    console.print(f"{'variant':<36} {'hit':>5} {'mrr':>5} {'corr':>5} {'ref':>5}")
    for row in report.variants:
        style = "bold yellow" if row.is_baseline else None
        console.print(
            f"{row.variant_id:<36} {row.hit_rate:5.3f} {row.mrr:5.3f} "
            f"{row.correctness:5.3f} {row.refusal_rate:5.3f}",
            style=style,
        )
        console.print(
            f"  faith {row.faithfulness:.3f}  relev {row.relevance:.3f}  "
            f"recall {row.recall:.3f}",
            style=style,
        )
        console.print(
            f"  chars {row.mean_context_chars:.0f}  ms {row.mean_latency_ms:.1f}  "
            f"$/q {row.true_cost_per_question:.6f}",
            style=style,
        )


async def _run_stages(
    config: ExperimentConfig,
    items: list[TestItem],
    run_id: str,
    variants: list[Variant],
    *,
    progress: Progress,
    sleep: SleepFn,
) -> tuple[list[GenerationResult], list[JudgeResult]]:
    by_item = {item.question_id: item for item in items}
    retrieval = {
        variant.variant_id: retrieval_by_question(config, run_id, variant.variant_id)
        for variant in variants
    }
    current_hash = judge_config_hash(config)
    generation_jobs = _generation_jobs(config, items, run_id, variants, current_hash)
    judge_jobs = _judge_jobs(config, items, run_id, variants, current_hash)

    def generate_job(job: QuestionJob) -> GenerationResult:
        return generate_one(
            config,
            by_item[job.question_id],
            retrieval[job.variant_id][job.question_id],
            run_id=run_id,
        )

    def judge_job(job: QuestionJob) -> JudgeResult:
        stored = {
            row.question_id: row
            for row in read_generation_results(
                config.paths.results_db, run_id, job.variant_id
            )
        }
        generation = stored.get(job.question_id)
        if generation is None:
            raise ValueError(f"no answer for {job.variant_id} {job.question_id}")
        return judge_one(
            config,
            by_item[job.question_id],
            generation,
            retrieval[job.variant_id][job.question_id],
        )

    generated = await _run_jobs(
        generation_jobs,
        generate_job,
        description="generation",
        progress=progress,
        concurrency=config.runner.max_concurrency,
        max_retries=config.runner.max_retries,
        base_seconds=config.runner.retry_base_seconds,
        sleep=sleep,
    )
    judged = await _run_jobs(
        judge_jobs,
        judge_job,
        description="judge",
        progress=progress,
        concurrency=config.runner.max_concurrency,
        max_retries=config.runner.max_retries,
        base_seconds=config.runner.retry_base_seconds,
        sleep=sleep,
    )
    return generated, judged


async def _run_jobs[T](
    jobs: list[QuestionJob],
    worker: Callable[[QuestionJob], T],
    *,
    description: str,
    progress: Progress,
    concurrency: int,
    max_retries: int,
    base_seconds: float,
    sleep: SleepFn,
) -> list[T]:
    if not jobs:
        return []
    task_id = progress.add_task(description, total=len(jobs))
    semaphore = asyncio.Semaphore(concurrency)
    lock = asyncio.Lock()

    async def one(job: QuestionJob) -> T:
        async with semaphore:
            result = await call_with_backoff(
                lambda job=job: worker(job),
                max_retries=max_retries,
                base_seconds=base_seconds,
                sleep=sleep,
            )
        async with lock:
            progress.advance(task_id)
        return result

    try:
        async with asyncio.TaskGroup() as group:
            tasks = [group.create_task(one(job)) for job in jobs]
    except BaseExceptionGroup as group:
        raise group.exceptions[0] from group
    return [task.result() for task in tasks]


def _generation_jobs(
    config: ExperimentConfig,
    items: list[TestItem],
    run_id: str,
    variants: list[Variant],
    current_hash: str,
) -> list[QuestionJob]:
    jobs: list[QuestionJob] = []
    for variant in variants:
        done = judged_question_ids(
            config.paths.results_db, run_id, variant.variant_id, current_hash
        )
        existing = generated_question_ids(
            config.paths.results_db, run_id, variant.variant_id
        )
        for item in items:
            if item.question_id in done or item.question_id in existing:
                continue
            jobs.append(
                QuestionJob(variant_id=variant.variant_id, question_id=item.question_id)
            )
    return jobs


def _judge_jobs(
    config: ExperimentConfig,
    items: list[TestItem],
    run_id: str,
    variants: list[Variant],
    current_hash: str,
) -> list[QuestionJob]:
    jobs: list[QuestionJob] = []
    for variant in variants:
        done = judged_question_ids(
            config.paths.results_db, run_id, variant.variant_id, current_hash
        )
        for item in items:
            if item.question_id in done:
                continue
            jobs.append(
                QuestionJob(variant_id=variant.variant_id, question_id=item.question_id)
            )
    return jobs


def _known_answer(
    config: ExperimentConfig,
    item: TestItem,
    chunks: list,
    stored: GenerationResult | None,
) -> str | None:
    if stored is not None:
        return stored.answer
    system, prompt = generation_prompt(config, item, chunks)
    cached = lookup_text(
        model=config.llm.generator.model,
        system=system,
        prompt=prompt,
        temperature=config.llm.temperature,
        max_tokens=config.generation.max_tokens,
        cache_dir=config.paths.cache_dir,
    )
    if cached is None:
        return None
    return cached.text


def _correct_refusal(item: TestItem, answer: str, refusal_answer: str) -> bool:
    return item.question_type == "unanswerable" and is_refusal(answer, refusal_answer)


def _chunks_for(
    config: ExperimentConfig,
    row: dict[str, object],
    question_id: str,
) -> list:
    return read_chunks_by_ids(
        config.paths.results_db,
        chunk_ids_from_retrieval(row, question_id),
    )


def _stage_usd(uncached: int, mean: float | None, fallback: float) -> float:
    if uncached == 0:
        return 0.0
    if mean is not None:
        return uncached * mean
    return fallback


def _price_for(config: ExperimentConfig, model: str) -> ModelPrice:
    try:
        return config.pricing[model]
    except KeyError as exc:
        raise ValueError(f"no pricing for model {model}") from exc


def _mean(values: list[float]) -> float:
    if not values:
        return 0.0
    return sum(values) / len(values)


def _as_retrieval(row: sqlite3.Row) -> RetrievalResult:
    hit = row["hit"]
    chunk_ids = json.loads(str(row["retrieved_chunk_ids"]))
    scores = json.loads(str(row["scores"]))
    rank = row["rank_of_hit"]
    return RetrievalResult(
        variant_id=str(row["variant_id"]),
        question_id=str(row["question_id"]),
        retrieved_chunk_ids=list(chunk_ids),
        scores=[float(score) for score in scores],
        hit=None if hit is None else bool(hit),
        rank_of_hit=None if rank is None else int(rank),
        evidence_recall=None,
        latency_ms=float(row["latency_ms"]),
        retrieval_latency_ms=float(row["retrieval_latency_ms"]),
        rerank_latency_ms=float(row["rerank_latency_ms"]),
        context_chars=int(row["context_chars"]),
    )


def _embedder(experiment: ExperimentConfig):
    """Bind cache, device, and per-model settings for chunking embeddings."""
    from rag_eval.chunking import EmbedFn

    device = resolve_device(experiment.device)
    by_model = {spec.model: spec for spec in experiment.embeddings}

    def embed(model_name: str, texts: list[str]) -> list[list[float]]:
        spec = by_model.get(model_name)
        if spec is None:
            raise ValueError(f"no embedding settings for model {model_name}")
        return embed_texts(
            model_name,
            texts,
            experiment.paths.cache_dir,
            normalize=spec.normalize,
            batch_size=spec.batch_size,
            device=device,
        )

    typed: EmbedFn = embed
    return typed


def _retrieval_yaml_matches(commit: str, config_path: Path) -> bool:
    """Return whether retrieval settings at ``commit`` match the file on disk."""
    if not commit or commit == "unknown":
        return False
    relative = _repo_relative(config_path)
    if relative is None:
        return False
    try:
        stored = subprocess.check_output(
            ["git", "show", f"{commit}:{relative}"],
            text=True,
            stderr=subprocess.DEVNULL,
        )
    except (subprocess.CalledProcessError, FileNotFoundError):
        return False
    old = yaml.safe_load(stored)
    new = yaml.safe_load(config_path.read_text(encoding="utf-8"))
    if not isinstance(old, dict) or not isinstance(new, dict):
        return False
    try:
        return _canonical(_retrieval_subset(old)) == _canonical(_retrieval_subset(new))
    except KeyError:
        return False


def _retrieval_subset(raw: dict[str, object]) -> dict[str, object]:
    retrieval = raw["retrieval"]
    if not isinstance(retrieval, dict):
        raise KeyError("retrieval")
    kept = dict(retrieval)
    kept.pop("top_n", None)
    return {
        "device": raw["device"],
        "ingest": raw["ingest"],
        "chunking": raw["chunking"],
        "embeddings": raw["embeddings"],
        "top_k": raw["top_k"],
        "reranker": raw["reranker"],
        "retrieval": kept,
    }


def _canonical(payload: dict[str, object]) -> str:
    return json.dumps(payload, sort_keys=True, ensure_ascii=False, default=str)


def _repo_relative(path: Path) -> str | None:
    try:
        root = subprocess.check_output(
            ["git", "rev-parse", "--show-toplevel"],
            text=True,
            stderr=subprocess.DEVNULL,
        ).strip()
    except (subprocess.CalledProcessError, FileNotFoundError):
        return None
    try:
        return path.resolve().relative_to(Path(root)).as_posix()
    except ValueError:
        return None


def _render_rankings(summaries: list[VariantSummary], console: Console) -> None:
    from rag_eval.cli import render_rankings

    render_rankings(summaries, Console(width=max(console.width, 168)))
