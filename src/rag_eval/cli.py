"""Command-line interface for the RAG evaluation harness."""

import typer

app = typer.Typer(help="Evaluate RAG pipeline variants.", no_args_is_help=True)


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
