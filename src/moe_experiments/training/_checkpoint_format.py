"""Record schemas and selection rules for staged training checkpoints."""

from typing import Literal

from pydantic import BaseModel, ConfigDict, Field

# Keep this literal stable even if the callback is renamed or moved.
EPOCH_BOUNDARY_STATE_KEY: str = "EpochBoundaryCheckpoint"

type CheckpointRole = Literal["best", "latest"]


class ValidationPoint(BaseModel):
    """Validation accuracy and optimizer progress at a completed epoch."""

    model_config = ConfigDict(strict=True, extra="forbid", allow_inf_nan=False)

    epoch: int = Field(ge=0)
    global_step: int = Field(gt=0)
    val_accuracy: float = Field(ge=0.0, le=1.0)


class CheckpointRecord(ValidationPoint):
    """Schema-version-1 identity of a staged training checkpoint."""

    schema_version: int = Field(ge=1, le=1)
    role: CheckpointRole
    run_id: str
    fingerprint: str = Field(pattern=r"^[0-9a-f]{64}$")
    checkpoint: str
    checkpoint_sha256: str = Field(pattern=r"^[0-9a-f]{64}$")
    checkpoint_bytes: int = Field(gt=0)

    def validate_binding(self, *, run_id: str, digest: str) -> None:
        """Check ownership and the canonical relative checkpoint path.

        Args:
            run_id: Expected run identifier.
            digest: Expected training fingerprint digest.

        Raises:
            ValueError: If the record names a different run, digest, or path.
        """
        expected = checkpoint_path(role=self.role, epoch=self.epoch)
        if (
            self.run_id != run_id
            or self.fingerprint != digest
            or self.checkpoint != expected
        ):
            raise ValueError("Recovery record has invalid ownership or path")


class LatestCheckpointRecord(CheckpointRecord):
    """Latest checkpoint identity together with its committed Best record."""

    role: Literal["latest"]
    best: CheckpointRecord


def checkpoint_path(*, role: CheckpointRole, epoch: int) -> str:
    """Name a checkpoint relative to staging or the published artifact root.

    Args:
        role: Best or Latest checkpoint role.
        epoch: Zero-based epoch that produced the checkpoint.

    Returns:
        The canonical staged-v1 checkpoint path.
    """
    return f"checkpoints/{role}-{epoch:06}.ckpt"


def select_best(
    *, incumbent: ValidationPoint, candidate: ValidationPoint
) -> ValidationPoint:
    """Keep the earlier Best unless the new point strictly improves it.

    Args:
        incumbent: Best before the candidate epoch.
        candidate: Validation point from the later epoch.

    Returns:
        The candidate on strict improvement; otherwise the incumbent.
    """
    return (
        candidate
        if candidate.val_accuracy > incumbent.val_accuracy
        else incumbent
    )
