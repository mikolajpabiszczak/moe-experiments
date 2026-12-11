"""Command-line wiring for routing capture."""

from pathlib import Path
from typing import Annotated

import typer

from moe_experiments.training.routing_capture import capture_routing


def capture_routing_command(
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

    Raises:
        ValueError: If the source, evidence or retry request is invalid.
        OSError: If data, tracking or staging files cannot be accessed.
        RuntimeError: If execution, checkpoint loading or publication fails.
        MlflowException: If tracking or artifact operations fail.
    """
    capture_routing(
        tracking_directory=tracking_directory,
        run_id=run_id,
        root=root,
        confirm_not_running=confirm_not_running,
        retry_inference=retry_inference,
    )
