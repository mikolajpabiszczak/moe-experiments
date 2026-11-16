from pathlib import Path

from lightning.pytorch import Trainer


def record_training_completion(
    *, trainer: Trainer, tracking_directory: Path, run_id: str
) -> None:
    """Provide the interface for recording a completed fit.

    Args:
        trainer: Trainer that executed the fit.
        tracking_directory: Directory containing the local tracking store.
        run_id: Training attempt identifier.
    """


def publish_training(*, tracking_directory: Path, run_id: str) -> None:
    """Provide the interface for publishing a completed training attempt.

    Args:
        tracking_directory: Directory containing the local tracking store.
        run_id: Training attempt identifier.
    """


def recover_publish(
    *, tracking_directory: Path, run_id: str, confirm_not_running: bool
) -> None:
    """Provide the interface for recovering training publication.

    Args:
        tracking_directory: Directory containing the local tracking store.
        run_id: Training attempt identifier.
        confirm_not_running: Owner confirmation that no process is writing.
    """
