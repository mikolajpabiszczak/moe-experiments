"""Once-only staged-v1 final-test evaluation and its recovery."""

from pathlib import Path
from typing import Annotated

import typer


def evaluate(
    *,
    tracking_directory: Annotated[
        Path, typer.Option("--tracking-dir", help="Local tracking directory.")
    ],
    run_id: Annotated[
        str,
        typer.Option("--run-id", help="Successful staged training run."),
    ],
    root: Annotated[Path, typer.Option(help="Prepared CIFAR-100 root.")],
    repository: Annotated[
        Path, typer.Option(help="Git provenance repository.")
    ],
) -> None:
    """Evaluate a training run's Best weights once on the full test set.

    A verified successful evaluation of the source is skipped; any other
    reserved state stops for `recover evaluation`.

    Args:
        tracking_directory: Local directory containing the tracking store.
        run_id: FINISHED staged-v1 training run to evaluate.
        root: Prepared official dataset root, never downloaded.
        repository: Directory used for read-only Git provenance.

    Raises:
        NotImplementedError: Always; the S12.6 lifecycle is not implemented.
    """
    raise NotImplementedError("Staged evaluation is not implemented")


def recover_evaluation(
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
        NotImplementedError: Always; the S12.6 lifecycle is not implemented.
    """
    raise NotImplementedError("Evaluation recovery is not implemented")
