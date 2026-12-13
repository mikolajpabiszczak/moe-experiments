"""Once-only staged-v1 final-test evaluation and recovery."""

from pathlib import Path


def evaluate(
    *, tracking_directory: Path, run_id: str, root: Path, repository: Path
) -> None:
    """Evaluate a training run's Best weights on the full test set once.

    Args:
        tracking_directory: Local directory containing the tracking store.
        run_id: FINISHED staged-v1 training run to evaluate.
        root: Prepared official dataset root.
        repository: Directory used for read-only Git provenance.

    Raises:
        NotImplementedError: Until the post-training implementation is moved.
    """
    raise NotImplementedError


def recover_evaluation(
    *,
    tracking_directory: Path,
    run_id: str,
    confirm_not_running: bool,
    retry_inference: bool = False,
    root: Path | None = None,
    repository: Path | None = None,
) -> None:
    """Recover an evaluation publication or explicitly retry inference.

    Args:
        tracking_directory: Local directory containing the tracking store.
        run_id: Latest evaluation attempt identifier.
        confirm_not_running: Owner confirmation that no process is writing.
        retry_inference: Create a new attempt and repeat inference.
        root: Prepared dataset root, required with `retry_inference`.
        repository: Provenance repository, required with `retry_inference`.

    Raises:
        NotImplementedError: Until the post-training implementation is moved.
    """
    raise NotImplementedError
