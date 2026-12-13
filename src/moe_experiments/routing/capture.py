"""Standalone routing capture command."""

from pathlib import Path


def capture_routing(
    *,
    tracking_directory: Path,
    run_id: str,
    root: Path,
    confirm_not_running: bool = False,
    retry_inference: bool = False,
) -> None:
    """Capture routing from a training run's Best checkpoint.

    Args:
        tracking_directory: Local directory containing the tracking store.
        run_id: Successful staged training run ID.
        root: Prepared dataset root.
        confirm_not_running: Owner confirmation that the attempt is inactive.
        retry_inference: Request a new pass when no complete trace survives.

    Raises:
        NotImplementedError: Until the post-training implementation is moved.
    """
    raise NotImplementedError
