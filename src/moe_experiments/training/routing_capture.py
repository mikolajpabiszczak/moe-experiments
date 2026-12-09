"""Standalone routing capture command."""

from pathlib import Path
from typing import Annotated

import typer


def capture_routing(
    *,
    tracking_directory: Annotated[
        Path, typer.Option("--tracking-dir", help="Local tracking directory.")
    ],
    run_id: Annotated[
        str, typer.Option("--run-id", help="Successful staged training run.")
    ],
    root: Annotated[Path, typer.Option(help="Prepared CIFAR-100 root.")],
    confirm_not_running: Annotated[
        bool, typer.Option(help="Confirm the previous attempt is inactive.")
    ] = False,
    retry_inference: Annotated[
        bool, typer.Option(help="Explicitly repeat an incomplete capture.")
    ] = False,
) -> None:
    """Capture routing from a training run's Best checkpoint.

    Args:
        tracking_directory: Local directory containing the tracking store.
        run_id: Successful staged training run ID.
        root: Prepared dataset root.
        confirm_not_running: Owner confirmation that the attempt is inactive.
        retry_inference: Request a new pass when no complete trace survives.
    """
