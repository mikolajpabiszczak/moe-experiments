from pathlib import Path

from lightning.pytorch.callbacks import Checkpoint

from moe_experiments.training.fingerprint import FingerprintResult


class EpochBoundaryCheckpoint(Checkpoint):
    """Hold the explicit inputs for epoch-boundary checkpoint staging.

    Args:
        tracking_directory: Local directory containing the tracking store.
        run_id: MLflow attempt identifier for the staging workspace.
        fingerprint: Material-input digest and its schema-versioned payload.
    """

    def __init__(
        self,
        *,
        tracking_directory: Path,
        run_id: str,
        fingerprint: FingerprintResult,
    ) -> None:
        super().__init__()
        self.tracking_directory = tracking_directory
        self.run_id = run_id
        self.fingerprint = fingerprint
