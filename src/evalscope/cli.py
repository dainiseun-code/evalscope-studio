"""Command-line entry point."""

import json

import typer

from .models import EvaluationReport

app = typer.Typer(no_args_is_help=True)


@app.callback()
def main() -> None:
    """Inspect the evalscope public contracts."""


@app.command()
def schema() -> None:
    """Write the public evaluation report JSON Schema to stdout."""
    typer.echo(json.dumps(EvaluationReport.model_json_schema(), indent=2, allow_nan=False))
