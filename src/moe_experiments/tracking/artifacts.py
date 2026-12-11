from collections.abc import Mapping
from pathlib import Path

from pydantic import BaseModel, ConfigDict, Field

from moe_experiments.tracking.store import LocalStore


class ArtifactIdentity(BaseModel):
    """Digest and byte count for one publication artifact."""

    model_config = ConfigDict(strict=True, extra="forbid")

    sha256: str = Field(pattern=r"^[0-9a-f]{64}$")
    bytes: int = Field(ge=0)


def measure_file(*, path: Path) -> tuple[str, int]:
    """Measure one local file's SHA-256 digest and byte count."""
    raise NotImplementedError


class ArtifactPublisher:
    """Publish and verify files in one run's isolated local MLflow artifacts.

    Args:
        store: Validated local tracking store.
    """

    def __init__(self, *, store: LocalStore) -> None:
        raise NotImplementedError

    def publish(
        self,
        *,
        run_id: str,
        files: Mapping[str, Path],
        replace_mismatched: bool = True,
    ) -> dict[str, ArtifactIdentity]:
        """Upload missing or mismatched local files and return identities."""
        raise NotImplementedError

    def verify(
        self,
        *,
        run_id: str,
        expected: Mapping[str, ArtifactIdentity],
    ) -> dict[str, ArtifactIdentity]:
        """Verify artifact readbacks in a fresh directory per file."""
        raise NotImplementedError

    def commit(
        self,
        *,
        run_id: str,
        evidence_tags: Mapping[str, str],
        run_kind: str,
    ) -> None:
        """Record verified tags, finish the run, and remove staging."""
        raise NotImplementedError
