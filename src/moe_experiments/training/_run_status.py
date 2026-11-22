from typing import Literal

from loguru import logger
from mlflow.tracking.client import MlflowClient


def record_run_failure(
    *,
    client: MlflowClient,
    run_id: str,
    interrupted: bool,
    known_running: bool = False,
) -> None:
    """Record failure without replacing the caller's original error.

    Args:
        client: Client connected to the run's tracking store.
        run_id: Identifier to use for both updates and diagnostics.
        interrupted: Whether the failure was a keyboard interrupt.
        known_running: Whether the caller has established RUNNING and no
            termination has been attempted since then.
    """
    try:
        # A termination write can commit before reporting an error.
        if not known_running and (
            client.get_run(run_id=run_id).info.status != "RUNNING"
        ):
            return
        status = "KILLED" if interrupted else "FAILED"
        client.set_terminated(run_id=run_id, status=status)
    except Exception as cleanup_error:
        logger.exception(
            "Could not record failure for run {}: {}", run_id, cleanup_error
        )


def finish_run(
    *,
    client: MlflowClient,
    run_id: str,
    run_kind: Literal["Training", "Evaluation"],
) -> None:
    """Write and confirm FINISHED after the caller verifies publication.

    Args:
        client: Client connected to the run's tracking store.
        run_id: Identifier of the verified run to finish.
        run_kind: Run kind used in the status confirmation error.

    Raises:
        MlflowException: If the status write or read fails in MLflow.
        RuntimeError: If the reread status is not FINISHED.
    """
    client.set_terminated(run_id=run_id, status="FINISHED")
    if client.get_run(run_id=run_id).info.status != "FINISHED":
        raise RuntimeError(f"{run_kind} run status could not be verified")
