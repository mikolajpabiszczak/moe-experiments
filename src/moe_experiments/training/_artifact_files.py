"""Measure local files and artifacts read back from MLflow."""

import hashlib
from pathlib import Path

from mlflow.tracking.client import MlflowClient
from pydantic import BaseModel, ConfigDict, Field


class ArtifactIdentity(BaseModel):
    """Digest and size of a file included in training publication."""

    model_config = ConfigDict(strict=True, extra="forbid")

    sha256: str = Field(pattern=r"^[0-9a-f]{64}$")
    bytes: int = Field(gt=0)


def measure_file(*, path: Path) -> tuple[str, int]:
    """Measure a file without applying the artifact schema's constraints.

    Args:
        path: Local file to measure.

    Returns:
        Lowercase SHA-256 digest and byte count. Empty files have size zero.

    Raises:
        OSError: If the file cannot be statted or read.
    """
    size = path.stat().st_size
    with path.open(mode="rb") as stream:
        digest = hashlib.file_digest(stream, "sha256").hexdigest()
    return digest, size


def identify_file(*, path: Path) -> ArtifactIdentity:
    """Measure a local file as a publication artifact.

    Args:
        path: Local artifact file to measure.

    Returns:
        Validated digest and size of the file.

    Raises:
        OSError: If the file cannot be statted or read.
        ValidationError: If the measured identity is invalid.
    """
    digest, size = measure_file(path=path)
    return ArtifactIdentity(sha256=digest, bytes=size)


def read_artifact(
    *, client: MlflowClient, run_id: str, artifact: str, destination: Path
) -> tuple[Path, ArtifactIdentity]:
    """Download an artifact file and measure the local copy.

    Args:
        client: MLflow client for the run's tracking store.
        run_id: MLflow run that owns the artifact.
        artifact: Run-relative path already checked by the caller if untrusted.
        destination: Existing directory for the download.

    Returns:
        Downloaded file's path and validated identity.

    Raises:
        MlflowException: If MLflow cannot download the artifact.
        OSError: If the downloaded file cannot be statted or read.
        ValidationError: If the measured identity is invalid.
    """
    path = Path(
        client.download_artifacts(
            run_id=run_id, path=artifact, dst_path=str(object=destination)
        )
    )
    return path, identify_file(path=path)
