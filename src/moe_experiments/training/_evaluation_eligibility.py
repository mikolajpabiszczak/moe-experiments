"""Decide what a source's evaluation reservation and attempt records allow."""

from itertools import pairwise
from pathlib import Path

from mlflow.entities import Run


def _linked_attempts(*, runs: list[Run], reservation: str) -> list[Run]:
    if any(run.info.lifecycle_stage != "active" for run in runs):
        raise ValueError(
            "Evaluation attempts include deleted runs; "
            "inspect them before proceeding"
        )
    attempts = sorted(
        runs, key=lambda run: int(run.data.tags["evaluation_attempt"])
    )
    numbers = [int(run.data.tags["evaluation_attempt"]) for run in attempts]
    if (
        numbers != list(range(1, len(attempts) + 1))
        or not attempts
        or attempts[0].info.run_id != reservation
    ):
        raise ValueError("Evaluation attempts do not match the reservation")
    for previous, attempt in pairwise(attempts):
        if (
            attempt.data.tags.get("previous_evaluation_run_id")
            != previous.info.run_id
        ):
            raise ValueError("Evaluation attempts are not linked in order")
    return attempts


def finished_evaluation(*, source: Run, runs: list[Run]) -> Run | None:
    """Select the attempt to verify, or allow the first evaluation.

    Args:
        source: Verified training source with its reservation tags.
        runs: All matching attempt records, including deleted runs.

    Returns:
        The finished attempt to verify, or None for an unreserved source
        without any attempts.

    Raises:
        ValueError: If the attempts are inconsistent, incomplete, or orphaned.
        KeyError: If a reserved attempt lacks its attempt-number tag.
    """
    if "evaluation_run_id" not in source.data.tags:
        if runs:
            names = ", ".join(sorted(run.info.run_id for run in runs))
            raise ValueError(
                f"Source {source.info.run_id} has no reservation but has "
                f"evaluation runs {names}; inspect them before evaluating"
            )
        return None

    attempts = _linked_attempts(
        runs=runs, reservation=source.data.tags["evaluation_run_id"]
    )
    finished = [run for run in attempts if run.info.status == "FINISHED"]
    if not finished:
        raise ValueError(
            f"Source {source.info.run_id} has an incomplete evaluation; "
            "inspect it and use `recover evaluation`"
        )
    if len(finished) != 1 or finished[0] is not attempts[-1]:
        raise ValueError("Source has inconsistent finished attempts")
    return finished[0]


def recovery_history(
    *, source: Run, runs: list[Run], run_id: str
) -> list[Run]:
    """Require a linked history whose latest attempt is the requested run.

    Args:
        source: Verified training source with its reservation tags.
        runs: All matching attempt records if reserved, including deleted runs.
        run_id: Attempt ID requested for recovery.

    Returns:
        Attempt records in ascending attempt-number order.

    Raises:
        ValueError: If the source is unreserved, the history is inconsistent,
            or the request does not name the latest attempt.
        KeyError: If a reserved attempt lacks its attempt-number tag.
    """
    if "evaluation_run_id" not in source.data.tags:
        raise ValueError("Source has no evaluation reservation")
    attempts = _linked_attempts(
        runs=runs, reservation=source.data.tags["evaluation_run_id"]
    )
    if attempts[-1].info.run_id != run_id:
        raise ValueError("Only the latest evaluation attempt is recoverable")
    return attempts


def verify_finished_recovery(
    *, attempt: Run, history: list[Run], retry_inference: bool
) -> bool:
    """Decide whether recovery must verify an already-finished attempt.

    Args:
        attempt: The requested attempt record.
        history: The validated attempt history for the source.
        retry_inference: Whether the owner requested another inference.

    Returns:
        True for verification only, False to inspect staged results.

    Raises:
        ValueError: If retry is requested for a finished attempt, or an earlier
            attempt has already finished.
    """
    if attempt.info.status == "FINISHED":
        if retry_inference:
            raise ValueError("A finished evaluation cannot be retried")
        return True
    if any(run.info.status == "FINISHED" for run in history):
        raise ValueError("Source already has a finished evaluation")
    return False


def retry_recovery(
    *,
    attempt: Run,
    staged_results: bool,
    retry_inference: bool,
    retry_paths: tuple[Path, Path] | None,
    source_run_id: str,
    best_sha256: str,
    best_artifact: str,
) -> tuple[Path, Path] | None:
    """Decide between staged publication and retry for an unfinished attempt.

    Args:
        attempt: The requested attempt record.
        staged_results: Whether the staging path is occupied, even if invalid.
        retry_inference: Whether the owner requested another inference.
        retry_paths: Dataset root and provenance repository, if both supplied.
        source_run_id: Verified training source ID.
        best_sha256: Digest of the source's verified Best checkpoint.
        best_artifact: Artifact path of the source's verified Best checkpoint.

    Returns:
        The approved retry paths, or None to verify and publish staged results.

    Raises:
        ValueError: If the request or attempt evidence does not permit either
            publication or retry.
    """
    if staged_results:
        if retry_inference:
            raise ValueError(
                "Staged results exist; recover without --retry-inference"
            )
        return None
    if not retry_inference:
        raise ValueError(
            "Attempt has no staged results; inspect it and use "
            "--retry-inference to repeat inference"
        )
    if retry_paths is None:
        raise ValueError("--retry-inference requires --root and --repository")
    if attempt.data.tags.get("mlflow.parentRunId") != source_run_id:
        raise ValueError(
            "Attempt parent does not match the verified evaluation source"
        )
    if (
        attempt.data.tags.get("checkpoint_sha256") != best_sha256
        or attempt.data.tags.get("checkpoint_artifact") != best_artifact
    ):
        raise ValueError("Attempt checkpoint does not match source Best")
    return retry_paths
