"""Command-line wiring for final test evaluation."""

from pathlib import Path
from typing import Annotated

import typer

from moe_experiments.training.staged_evaluation import (
    evaluate,
    recover_evaluation,
)


def evaluate_command(
    *,
    tracking_directory: Annotated[
        Path, typer.Option("--tracking-dir", help="Local tracking directory.")
    ],
    run_id: Annotated[
        str, typer.Option("--run-id", help="Successful staged training run.")
    ],
    root: Annotated[Path, typer.Option(help="Prepared CIFAR-100 root.")],
    repository: Annotated[
        Path, typer.Option(help="Git provenance repository.")
    ],
) -> None:
    """Evaluate a training run's Best weights once on the full test set.

    Args:
        tracking_directory: Local directory containing the tracking store.
        run_id: FINISHED staged-v1 training run to evaluate.
        root: Prepared official dataset root, never downloaded.
        repository: Directory used for read-only Git provenance.

    Raises:
        ValueError: If the source, publication, reservation, or results are
            invalid.
        RuntimeError: If device setup, inference, or publication fails.
        OSError: If storage, data, or repository paths cannot be accessed.
    """
    evaluate(
        tracking_directory=tracking_directory,
        run_id=run_id,
        root=root,
        repository=repository,
    )


def recover_evaluation_command(
    *,
    tracking_directory: Annotated[
        Path, typer.Option("--tracking-dir", help="Local tracking directory.")
    ],
    run_id: Annotated[
        str,
        typer.Option("--run-id", help="Latest evaluation attempt identifier."),
    ],
    confirm_not_running: Annotated[
        bool,
        typer.Option(
            "--confirm-not-running",
            help="Confirm that no process is writing the attempt.",
        ),
    ],
    retry_inference: Annotated[
        bool,
        typer.Option(
            "--retry-inference",
            help="Repeat full-test inference after an incomplete attempt.",
        ),
    ] = False,
    root: Annotated[
        Path | None,
        typer.Option(help="Prepared CIFAR-100 root for a retry."),
    ] = None,
    repository: Annotated[
        Path | None,
        typer.Option(help="Git provenance repository for a retry."),
    ] = None,
) -> None:
    """Recover an evaluation attempt's publication or explicitly retry it.

    Args:
        tracking_directory: Local directory containing the tracking store.
        run_id: Evaluation attempt; must be its source's latest attempt.
        confirm_not_running: Owner confirmation that no process is writing.
        retry_inference: Create a new attempt and repeat inference.
        root: Prepared dataset root, required with `retry_inference`.
        repository: Provenance repository, required with `retry_inference`.

    Raises:
        ValueError: If confirmation, attempt history, or recovery evidence
            is invalid.
        RuntimeError: If device setup, inference, or publication fails.
        OSError: If storage, data, or repository paths cannot be accessed.
    """
    recover_evaluation(
        tracking_directory=tracking_directory,
        run_id=run_id,
        confirm_not_running=confirm_not_running,
        retry_inference=retry_inference,
        root=root,
        repository=repository,
    )
