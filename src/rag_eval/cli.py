"""Command-line interface for the RAG evaluation harness."""

from pathlib import Path

import typer
from rich.console import Console
from rich.table import Table

from rag_eval.cache import embed_texts
from rag_eval.chunking import chunk_document
from rag_eval.config import load_config
from rag_eval.ingest import load_documents
from rag_eval.storage import write_chunks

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
def testset() -> None:
    """Generate the evaluation question set."""
    typer.echo("Not implemented.")
