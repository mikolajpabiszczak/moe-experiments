"""Command-line wiring for training publication recovery."""

from pathlib import Path
from typing import Annotated

import typer

from moe_experiments.training.publication import recover_publish


def recover_publish_command(
    *,
    tracking_directory: Annotated[
        Path, typer.Option("--tracking-dir", help="Local tracking directory.")
    ],
    run_id: Annotated[
        str, typer.Option("--run-id", help="Training attempt identifier.")
    ],
    confirm_not_running: Annotated[
        bool,
        typer.Option(
            "--confirm-not-running",
            help="Confirm that no process is writing the attempt.",
        ),
    ],
) -> None:
    """Recover a completed training publication without retraining.

    Args:
        tracking_directory: Local directory containing the tracking store.
        run_id: Completed staged training attempt identifier.
        confirm_not_running: Owner confirmation that no process is writing.

    Raises:
        ValueError: If confirmation is absent or recovery evidence is invalid.
        OSError: If local files or storage operations fail.
        RuntimeError: If checkpoint loading or publication verification fails.
        MlflowException: If a tracking or artifact operation fails.
    """
    recover_publish(
        tracking_directory=tracking_directory,
        run_id=run_id,
        confirm_not_running=confirm_not_running,
    )
