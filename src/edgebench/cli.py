"""Minimal CLI entrypoint for EdgeBench."""

import typer

from edgebench import __version__

app = typer.Typer(
    name="edgebench",
    help="Reproducible local LLM inference, quantization, and memory-pressure profiler.",
    no_args_is_help=True,
)


@app.callback()
def main() -> None:
    """EdgeBench command-line interface."""


@app.command()
def version() -> None:
    """Print the installed EdgeBench version."""
    typer.echo(f"edgebench {__version__}")


if __name__ == "__main__":
    app()
