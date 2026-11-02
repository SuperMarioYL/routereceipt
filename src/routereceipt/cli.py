"""Command-line entry point.

``plan`` resolves a claim into its two routing manifests without touching a
GPU. ``audit`` runs the suite and both divergence passes, then writes the
receipt. ``verify`` recomputes a receipt from its own cells and can replay a
profile against the current machine.
"""

from pathlib import Path
from typing import Optional

import typer

from .audit import AuditError, audit_claim, replay_receipt
from .claim import ClaimError, PlanError, load_claim, resolve_plan
from .receipt import (
    DEFAULT_RESAMPLES,
    DEFAULT_SEED,
    load_document,
    render_plan,
    verify_integrity,
)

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


@app.command()
def audit(
    claim: Path = typer.Option(..., "--claim", "-c", help="Claim YAML to audit."),
    out: Path = typer.Option(
        Path("receipts"), "--out", help="Directory that receives receipts/<id>/."
    ),
    suite: Optional[Path] = typer.Option(
        None, "--suite", help="Override the claim's suite file."
    ),
    kld_text: Optional[Path] = typer.Option(
        None, "--kld-text", help="Override the claim's KLD text file."
    ),
    resamples: int = typer.Option(
        DEFAULT_RESAMPLES, "--resamples", min=100, help="Bootstrap resamples."
    ),
    seed: int = typer.Option(DEFAULT_SEED, "--seed", help="Bootstrap seed."),
) -> None:
    """Run the suite under both profiles and write receipt.json plus receipt.md.

    The run is sequential: one llama-server session per profile, then two
    llama-perplexity passes. KLD is recorded as unavailable when the pair's
    vocabulary or tokenizer differs, when the base logits do not validate, or
    when the tool prints no summary line; it is never estimated.
    """
    try:
        result = audit_claim(
            claim,
            out_dir=out,
            suite_path=suite,
            kld_text_path=kld_text,
            resamples=resamples,
            seed=seed,
        )
    except (ClaimError, PlanError, AuditError) as exc:
        typer.echo(f"error: {exc}", err=True)
        raise typer.Exit(code=2) from exc
    for line in result.lines:
        typer.echo(line)


@app.command()
def verify(
    receipt: Path = typer.Argument(..., help="receipt.json to verify."),
    replay: bool = typer.Option(
        False, "--replay", help="Re-run a profile and compare output hashes."
    ),
    profile: Optional[str] = typer.Option(
        None, "--profile", help="Profile id to replay (default: the full profile)."
    ),
) -> None:
    """Recompute a receipt from its cells, or replay a profile.

    Integrity mode recomputes every cell, the paired statistics, the verdict
    and the Markdown card; any disagreement is DRIFT and exits 1. Replay mode
    first confirms the model fingerprint and engine build, then re-runs one
    profile and compares the stored output hashes.
    """
    try:
        document = load_document(receipt)
    except ValueError as exc:
        typer.echo(f"error: {exc}", err=True)
        raise typer.Exit(code=2) from exc

    problems = verify_integrity(
        document, markdown_path=receipt.with_suffix(".md")
    )
    if problems:
        for problem in problems:
            typer.echo(f"DRIFT: {problem}")
        raise typer.Exit(code=1)
    typer.echo(f"INTEGRITY OK  {receipt}  verdict {document.get('verdict')}")

    if replay:
        try:
            status, message = replay_receipt(document, profile=profile)
        except AuditError as exc:
            typer.echo(f"error: {exc}", err=True)
            raise typer.Exit(code=2) from exc
        typer.echo(f"REPLAY {status}: {message}")
        if status != "MATCH":
            raise typer.Exit(code=1)


def main() -> None:
    app()
