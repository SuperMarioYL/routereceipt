"""Command-line entry point.

``plan`` resolves a claim into its two routing manifests without touching a
GPU: it reads the GGUF header, fingerprints the shards, validates the override
and the engine binaries, and prints the argv each profile will run.
"""

from pathlib import Path

import typer

from .claim import ClaimError, PlanError, load_claim, resolve_plan
from .receipt import render_plan

app = typer.Typer(
    add_completion=False,
    no_args_is_help=True,
    rich_markup_mode=None,
    help="Fidelity receipts for local sparse-MoE speed claims.",
)


@app.callback()
def _root() -> None:
    """Fidelity receipts for local sparse-MoE speed claims."""


@app.command()
def plan(
    claim: Path = typer.Option(..., "--claim", "-c", help="Claim YAML to resolve."),
    full_hash: bool = typer.Option(
        False, "--full-hash", help="Print full 64-character fingerprints."
    ),
) -> None:
    """Validate a claim and print both routing manifests.

    Exits 2 when the claim is malformed or a profile cannot be resolved: a
    missing shard, an expert override that is not strictly below the GGUF
    original (or is array-valued, where llama.cpp ignores it), or a missing
    engine or perplexity binary.
    """
    try:
        resolved = resolve_plan(load_claim(claim))
    except (ClaimError, PlanError) as exc:
        typer.echo(f"error: {exc}", err=True)
        raise typer.Exit(code=2) from exc
    typer.echo(render_plan(resolved, full_hash=full_hash))


def main() -> None:
    app()
