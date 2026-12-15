"""Command-line interface for the RAG evaluation harness."""

from collections import Counter
from pathlib import Path

import typer
from dotenv import load_dotenv
from rich.console import Console
from rich.panel import Panel
from rich.table import Table

from rag_eval.cache import embed_texts
from rag_eval.chunking import chunk_document
from rag_eval.config import TestsetSettings, load_config
from rag_eval.ingest import load_documents
from rag_eval.storage import write_chunks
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

    def embed(model_name: str, texts: list[str]) -> list[list[float]]:
        return embed_texts(model_name, texts, experiment.paths.cache_dir)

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
def retrieval() -> None:
    """Run retrieval metrics for every grid variant."""
    typer.echo("Not implemented.")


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
