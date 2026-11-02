"""Command-line entry point.

Scaffold placeholder: the ``plan``, ``audit`` and ``verify`` commands arrive in
the next milestones. This module only keeps the declared console script
runnable so ``routereceipt --help`` is coherent.

Rich help is disabled because Typer 0.12's rich renderer does not work with the
Click version resolved by this project.
"""

import typer

app = typer.Typer(
    add_completion=False,
    no_args_is_help=True,
    rich_markup_mode=None,
    help="Fidelity receipts for local sparse-MoE speed claims.",
)


@app.callback()
def _placeholder() -> None:
    """Scaffold only — commands arrive in the next milestone."""


def main() -> None:
    app()
