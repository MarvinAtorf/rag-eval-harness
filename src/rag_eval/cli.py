"""Command-line interface for the RAG evaluation harness."""

from collections import Counter
from pathlib import Path

import typer
from dotenv import load_dotenv
from rich.console import Console
from rich.panel import Panel
from rich.progress import BarColumn, Progress, TextColumn, TimeElapsedColumn
from rich.table import Table

from rag_eval.cache import embed_texts
from rag_eval.chunking import EmbedFn, chunk_document
from rag_eval.config import (
    EmbeddingSpec,
    ExperimentConfig,
    TestsetSettings,
    experiment_hash,
    load_config,
)
from rag_eval.embeddings import model_is_downloaded, resolve_device
from rag_eval.generation import GenerationResult, generate_answers
from rag_eval.index import build_collections, ensure_chunks, query_collection
from rag_eval.ingest import load_documents
from rag_eval.judge import JudgeResult, ScoreSpread, judge_answers, judge_consistency
from rag_eval.metrics import (
    ScoredChunk,
    VariantSummary,
    order_within_k,
    overall_order,
    summarize,
)
from rag_eval.retrieval import RERANKERS, collect_results
from rag_eval.storage import (
    latest_run_id,
    start_run,
    write_chunks,
    write_retrieval_results,
    write_variants,
)
from rag_eval.testset import (
    DraftQuestion,
    Passage,
    QuestionType,
    TestItem,
    build_completion,
    generate_testset,
    load_testset,
    select_review,
    write_testset,
)

load_dotenv()

app = typer.Typer(help="Evaluate RAG pipeline variants.", no_args_is_help=True)
console = Console()


@app.command()
def chunk(
    config: Path = typer.Option(Path("configs/experiment.yaml"), "--config"),
) -> None:
    """Chunk raw documents and print length stats per strategy."""
    experiment = load_config(config)
    documents = load_documents(
        experiment.paths.raw_dir,
        experiment.ingest.drop_sections,
        experiment.ingest.toc_pattern,
    )
    if not documents:
        typer.echo(f"No documents in {experiment.paths.raw_dir}")
        raise typer.Exit(code=1)

    embed = _embedder(experiment)

    table = Table(title="Chunk stats")
    for heading in ("strategy", "chunks", "mean", "min", "max"):
        justify = "left" if heading == "strategy" else "right"
        table.add_column(heading, justify=justify)
    for spec in experiment.chunking:
        chunks = [
            piece
            for document in documents
            for piece in chunk_document(document, spec, embed)
        ]
        write_chunks(experiment.paths.results_db, spec.id, chunks)
        lengths = [len(piece.text) for piece in chunks]
        count = len(lengths)
        mean = sum(lengths) / count if count else 0.0
        table.add_row(
            spec.id,
            str(count),
            f"{mean:.1f}",
            str(min(lengths) if lengths else 0),
            str(max(lengths) if lengths else 0),
        )
    console.print(table)


@app.command()
def retrieval(
    config: Path = typer.Option(Path("configs/experiment.yaml"), "--config"),
) -> None:
    """Run retrieval metrics for every grid variant."""
    experiment = load_config(config)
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
        typer.echo(f"No documents in {experiment.paths.raw_dir}")
        raise typer.Exit(code=1)
    if not experiment.paths.testset.exists():
        typer.echo(f"No testset at {experiment.paths.testset}")
        raise typer.Exit(code=1)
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
        getter = client.get_collection
        return query_collection(getter(name), vector, k)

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
        experiment_hash(experiment),
        "retrieval",
    )
    write_variants(experiment.paths.results_db, experiment.variants)
    write_retrieval_results(experiment.paths.results_db, run_id, results)
    summaries = summarize(results, items, experiment.variants)
    render_rankings(summaries, Console(width=max(console.width, 168)))


@app.command()
def generate(
    variant: str | None = typer.Option(
        None,
        "--variant",
        help="Variant id. Defaults to the baseline.",
    ),
    run: str | None = typer.Option(
        None,
        "--run",
        help="Run id. Defaults to the latest run.",
    ),
    config: Path = typer.Option(Path("configs/experiment.yaml"), "--config"),
) -> None:
    """Generate answers for one variant from a stored retrieval run."""
    experiment = load_config(config)
    variant_id = variant if variant is not None else _baseline_variant_id(experiment)
    known = {item.variant_id for item in experiment.variants}
    if variant_id not in known:
        typer.echo(f"Unknown variant {variant_id}")
        raise typer.Exit(code=1)
    if not experiment.paths.testset.exists():
        typer.echo(f"No testset at {experiment.paths.testset}")
        raise typer.Exit(code=1)
    try:
        run_id = run if run is not None else latest_run_id(experiment.paths.results_db)
    except ValueError as exc:
        typer.echo(str(exc))
        raise typer.Exit(code=1) from exc
    items = load_testset(experiment.paths.testset)
    with Progress(
        TextColumn("{task.description}"),
        BarColumn(),
        TextColumn("{task.completed}/{task.total}"),
        TimeElapsedColumn(),
        console=console,
    ) as progress:
        task_id = progress.add_task(variant_id, total=max(len(items), 1))

        def on_progress(done: int, total: int) -> None:
            progress.update(task_id, completed=done, total=max(total, 1))

        try:
            results = generate_answers(
                experiment,
                items,
                variant_id=variant_id,
                run_id=run_id,
                on_progress=on_progress,
            )
        except ValueError as exc:
            typer.echo(str(exc))
            raise typer.Exit(code=1) from exc
    _print_generation(results, items)


@app.command()
def judge(
    variant: str = typer.Option(..., "--variant", help="Variant id."),
    run: str | None = typer.Option(
        None,
        "--run",
        help="Run id. Defaults to the latest run.",
    ),
    consistency: int | None = typer.Option(
        None,
        "--consistency",
        min=1,
        help="Judge the first N answers repeatedly and report the max score spread.",
    ),
    config: Path = typer.Option(Path("configs/experiment.yaml"), "--config"),
) -> None:
    """Score stored answers for one variant."""
    experiment = load_config(config)
    known = {item.variant_id for item in experiment.variants}
    if variant not in known:
        typer.echo(f"Unknown variant {variant}")
        raise typer.Exit(code=1)
    if not experiment.paths.testset.exists():
        typer.echo(f"No testset at {experiment.paths.testset}")
        raise typer.Exit(code=1)
    try:
        run_id = run if run is not None else latest_run_id(experiment.paths.results_db)
    except ValueError as exc:
        typer.echo(str(exc))
        raise typer.Exit(code=1) from exc
    items = load_testset(experiment.paths.testset)
    repeats = experiment.judge.consistency_repeats if consistency is not None else 1
    sample = consistency if consistency is not None else len(items)
    with Progress(
        TextColumn("{task.description}"),
        BarColumn(),
        TextColumn("{task.completed}/{task.total}"),
        TimeElapsedColumn(),
        console=console,
    ) as progress:
        task_id = progress.add_task(variant, total=max(sample * repeats, 1))

        def on_progress(done: int, total: int) -> None:
            progress.update(task_id, completed=done, total=max(total, 1))

        try:
            if consistency is None:
                results = judge_answers(
                    experiment,
                    items,
                    variant_id=variant,
                    run_id=run_id,
                    on_progress=on_progress,
                )
            else:
                spread = judge_consistency(
                    experiment,
                    items,
                    variant_id=variant,
                    run_id=run_id,
                    sample_size=consistency,
                    on_progress=on_progress,
                )
        except ValueError as exc:
            typer.echo(str(exc))
            raise typer.Exit(code=1) from exc
    if consistency is None:
        _print_judge(results)
    else:
        _print_consistency(spread)


@app.command()
def run(top_n: int | None = None) -> None:
    """Run retrieval, then generation and judge for the top variants plus baseline."""
    del top_n
    typer.echo("Not implemented.")


@app.command()
def testset(
    config: Path = typer.Option(Path("configs/experiment.yaml"), "--config"),
    force: bool = typer.Option(
        False,
        "--force",
        help="Regenerate an existing testset file.",
    ),
) -> None:
    """Generate the evaluation question set."""
    experiment = load_config(config)
    destination = experiment.paths.testset
    if destination.exists() and not force:
        _print_testset(load_testset(destination), experiment.testset)
        return
    documents = load_documents(
        experiment.paths.raw_dir,
        experiment.ingest.drop_sections,
        experiment.ingest.toc_pattern,
    )
    if not documents:
        typer.echo(f"No documents in {experiment.paths.raw_dir}")
        raise typer.Exit(code=1)

    def on_progress(done: int, total: int) -> None:
        console.print(f"{done}/{total} questions kept")

    raw_complete = build_completion(experiment)

    def complete(passage: Passage, question_type: QuestionType) -> DraftQuestion:
        try:
            return raw_complete(passage, question_type)
        except ValueError as exc:
            if type(exc) is ValueError:
                console.print(str(exc))
            raise

    try:
        items = generate_testset(
            documents,
            experiment,
            complete,
            on_progress,
        )
    except (RuntimeError, ValueError) as exc:
        typer.echo(str(exc))
        raise typer.Exit(code=1) from exc
    write_testset(destination, items)
    _print_testset(load_testset(destination), experiment.testset)


def _baseline_variant_id(experiment: ExperimentConfig) -> str:
    """Return the single baseline variant id from the grid."""
    for variant in experiment.variants:
        if variant.is_baseline:
            return variant.variant_id
    message = "config has no baseline variant"
    raise ValueError(message)


def _print_generation(results: list[GenerationResult], items: list[TestItem]) -> None:
    refused = sum(1 for row in results if row.refused)
    billed = sum(row.billed_usd for row in results)
    true_cost = sum(row.cost_usd for row in results)
    mean_latency = (
        sum(row.latency_ms for row in results) / len(results) if results else 0.0
    )
    table = Table(title="Generation")
    table.add_column("metric")
    table.add_column("value", justify="right")
    table.add_row("answered", str(len(results) - refused))
    table.add_row("refused", str(refused))
    table.add_row("billed this run", f"${billed:.6f}")
    table.add_row("true cost", f"${true_cost:.6f}")
    table.add_row("mean latency ms", f"{mean_latency:.1f}")
    console.print(table)
    by_id = {item.question_id: item for item in items}
    for row in results[:3]:
        item = by_id[row.question_id]
        marker = " refused" if row.refused else ""
        console.print(
            Panel(
                f"Q: {item.question}\n\nA: {row.answer}",
                title=f"{row.question_id}{marker}",
            )
        )


def _print_judge(results: list[JudgeResult]) -> None:
    table = Table(title="Judge")
    table.add_column("metric")
    table.add_column("value", justify="right")
    count = len(results)
    for name in (
        "faithfulness",
        "answer_relevance",
        "context_recall",
        "answer_correctness",
    ):
        total = sum(getattr(row, name) for row in results)
        mean = total / count if count else 0.0
        table.add_row(name, f"{mean:.3f}")
    billed = sum(row.judge_billed_usd for row in results)
    true_cost = sum(row.judge_cost_usd for row in results)
    table.add_row("billed this run", f"${billed:.6f}")
    table.add_row("true cost", f"${true_cost:.6f}")
    console.print(table)


def _print_consistency(spread: ScoreSpread) -> None:
    table = Table(title="Judge consistency")
    table.add_column("metric")
    table.add_column("value", justify="right")
    table.add_row("answers", str(spread.judged))
    table.add_row("repeats", str(spread.repeats))
    for name in (
        "faithfulness",
        "answer_relevance",
        "context_recall",
        "answer_correctness",
    ):
        table.add_row(name, f"{getattr(spread, name):.3f}")
    table.add_row("billed this run", f"${spread.billed_usd:.6f}")
    table.add_row("true cost", f"${spread.cost_usd:.6f}")
    console.print(table)


def _print_testset(items: list[TestItem], settings: TestsetSettings) -> None:
    counts = Counter(item.question_type for item in items)
    table = Table(title="Testset")
    table.add_column("type")
    table.add_column("count", justify="right")
    for name in ("factual", "multi_hop", "unanswerable"):
        table.add_row(name, str(counts[name]))
    table.add_row("total", str(len(items)))
    console.print(table)
    console.print("Rows marked UNANSWERABLE are excluded from hit@k and MRR.")
    for item in select_review(items, settings.review_sample):
        marker = " UNANSWERABLE" if item.question_type == "unanswerable" else ""
        title = f"{item.question_id}  {item.question_type}{marker}  {item.source_doc}"
        body = (
            f"Q: {item.question}\n\n"
            f"A: {item.ground_truth_answer}\n\n"
            f"Passage [{item.passage_start}:{item.passage_end}]\n"
            f"{item.source_passage}"
        )
        border = "yellow" if item.question_type == "unanswerable" else "cyan"
        console.print(Panel(body, title=title, border_style=border))


def _embedder(experiment: ExperimentConfig) -> EmbedFn:
    """Bind cache, device, and per-model settings for chunking embeddings."""
    device = resolve_device(experiment.device)
    by_model = {spec.model: spec for spec in experiment.embeddings}

    def embed(model_name: str, texts: list[str]) -> list[list[float]]:
        spec = by_model.get(model_name)
        if spec is None:
            message = f"no embedding settings for model {model_name}"
            raise ValueError(message)
        return embed_texts(
            model_name,
            texts,
            experiment.paths.cache_dir,
            normalize=spec.normalize,
            batch_size=spec.batch_size,
            device=device,
        )

    return embed


def render_rankings(summaries: list[VariantSummary], console: Console) -> None:
    """Print the overall ranking and a second table grouped by top-k."""
    ordered = overall_order(summaries)
    table = Table(title="Retrieval ranking")
    for heading, justify in (
        ("rank", "right"),
        ("variant", "left"),
        ("hit@k", "right"),
        ("MRR", "right"),
        ("evidence_recall", "right"),
        ("context_chars", "right"),
        ("latency ms", "right"),
    ):
        table.add_column(
            heading,
            justify=justify,
            min_width=36 if heading == "variant" else None,
            overflow="fold",
        )
    baseline_rank = 0
    baseline_id = ""
    for rank, summary in enumerate(ordered, start=1):
        if summary.is_baseline:
            baseline_rank = rank
            baseline_id = summary.variant_id
        table.add_row(
            str(rank),
            summary.variant_id,
            f"{summary.hit_rate:.3f}",
            f"{summary.mrr:.3f}",
            f"{summary.evidence_recall:.3f}",
            f"{summary.mean_context_chars:.0f}",
            f"{summary.mean_latency_ms:.1f}",
            style="bold yellow" if summary.is_baseline else None,
        )
    console.print(table)
    console.print(
        f"Baseline {baseline_id} overall rank {baseline_rank} of {len(ordered)}"
    )

    grouped = Table(title="Retrieval by top_k")
    for heading, justify in (
        ("k", "right"),
        ("rank", "right"),
        ("variant", "left"),
        ("hit@k", "right"),
        ("MRR", "right"),
        ("evidence_recall", "right"),
        ("context_chars", "right"),
        ("latency ms", "right"),
    ):
        grouped.add_column(
            heading,
            justify=justify,
            min_width=36 if heading == "variant" else None,
            overflow="fold",
        )
    k5_rank = 0
    k5_count = 0
    first_group = True
    for top_k, bucket in order_within_k(summaries).items():
        if not first_group:
            grouped.add_section()
        first_group = False
        if top_k == 5:
            k5_count = len(bucket)
        for rank, summary in enumerate(bucket, start=1):
            if summary.is_baseline and top_k == 5:
                k5_rank = rank
            grouped.add_row(
                str(top_k),
                str(rank),
                summary.variant_id,
                f"{summary.hit_rate:.3f}",
                f"{summary.mrr:.3f}",
                f"{summary.evidence_recall:.3f}",
                f"{summary.mean_context_chars:.0f}",
                f"{summary.mean_latency_ms:.1f}",
                style="bold yellow" if summary.is_baseline else None,
            )
    console.print(grouped)
    console.print(f"Baseline {baseline_id} rank within k=5: {k5_rank} of {k5_count}")
