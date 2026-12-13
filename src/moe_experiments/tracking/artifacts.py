import hashlib
import tempfile
from collections.abc import Mapping
from pathlib import Path, PurePosixPath

from mlflow.entities import Run
from mlflow.tracking.client import MlflowClient
from pydantic import BaseModel, ConfigDict, Field

from moe_experiments.tracking.store import LocalStore


class ArtifactIdentity(BaseModel):
    """Digest and byte count for one publication artifact."""

    model_config = ConfigDict(strict=True, extra="forbid")

    sha256: str = Field(pattern=r"^[0-9a-f]{64}$")
    bytes: int = Field(ge=0)


def measure_file(*, path: Path) -> tuple[str, int]:
    """Measure one local file's SHA-256 digest and byte count.

    Args:
        path: Regular local file to measure.

    Returns:
        Lowercase SHA-256 digest and byte count.

    Raises:
        OSError: If the file cannot be statted or read.
    """
    size = path.stat().st_size
    with path.open(mode="rb") as stream:
        digest = hashlib.file_digest(stream, "sha256").hexdigest()
    return digest, size


def file_identity(*, path: Path) -> ArtifactIdentity:
    """Measure one local file as an artifact identity.

    Args:
        path: Regular local file to measure.

    Returns:
        SHA-256 digest and byte count for the file.

    Raises:
        OSError: If the file cannot be statted or read.
    """
    digest, size = measure_file(path=path)
    return ArtifactIdentity(sha256=digest, bytes=size)


def _artifact_path(*, artifact: str) -> PurePosixPath:
    path = PurePosixPath(artifact)
    if (
        not artifact
        or not path.parts
        or path.as_posix() != artifact
        or path.is_absolute()
        or any(part in ("", ".", "..") for part in path.parts)
        or "\\" in artifact
    ):
        raise ValueError("Artifact path must be a safe run-relative path")
    return path


class ArtifactPublisher:
    """Publish and verify files in one run's isolated local MLflow artifacts.

    Args:
        store: Validated local tracking store.
    """

    def __init__(self, *, store: LocalStore) -> None:
        self.store = store

    def _readback(
        self, *, client: MlflowClient, run_id: str, artifact: str
    ) -> ArtifactIdentity:
        with tempfile.TemporaryDirectory(
            prefix="mlflow-readback-"
        ) as directory:
            destination = Path(directory)
            downloaded = Path(
                client.download_artifacts(
                    run_id=run_id,
                    path=artifact,
                    dst_path=str(object=destination),
                )
            )
            if downloaded.is_symlink() or not downloaded.is_file():
                raise RuntimeError("Downloaded artifact is not a regular file")
            return file_identity(path=downloaded)

    def _stored_identity(
        self, *, run: Run, artifact: str
    ) -> ArtifactIdentity | None:
        path = (
            self.store.artifact_root / run.info.run_id / "artifacts" / artifact
        )
        if path.is_symlink() or (path.exists() and not path.is_file()):
            raise ValueError(
                f"Stored artifact is not a regular file: {artifact}"
            )
        if not path.exists():
            return None
        return file_identity(path=path)

    def publish(
        self,
        *,
        run_id: str,
        files: Mapping[str, Path],
        replace_mismatched: bool = True,
        expected: Mapping[str, ArtifactIdentity] | None = None,
    ) -> dict[str, ArtifactIdentity]:
        """Upload missing or mismatched local files and return identities.

        Args:
            run_id: Isolated local MLflow run receiving the artifacts.
            files: Run-relative artifact paths mapped to local source files.
            replace_mismatched: Whether existing mismatched bytes may be
                replaced from their local sources.
            expected: Optional identities that each source must match at
                upload.

        Returns:
            Verified desired identities keyed by artifact path.

        Raises:
            MlflowException: If MLflow cannot read or upload artifacts.
            OSError: If a local or stored file cannot be read.
            RuntimeError: If an uploaded artifact fails readback verification.
            ValueError: If paths or local sources are invalid, or replacement
                is disabled for a mismatched artifact.
        """
        run = self.store.isolated_run(run_id=run_id)
        identities: dict[str, ArtifactIdentity] = {}
        for artifact, source in files.items():
            relative = _artifact_path(artifact=artifact)
            if source.is_symlink() or not source.is_file():
                raise ValueError(
                    f"Artifact source is not a regular file: {source}"
                )
            if source.name != relative.name:
                raise ValueError(
                    "Artifact source filename must match the artifact path: "
                    f"{source.name} != {relative.name}"
                )
            desired = file_identity(path=source)
            if expected is not None and desired != expected.get(artifact):
                raise RuntimeError(
                    f"Artifact source changed during publication: {artifact}"
                )
            stored = self._stored_identity(run=run, artifact=artifact)
            if stored != desired:
                if stored is not None and not replace_mismatched:
                    raise ValueError(
                        f"Stored artifact does not match and replacement is "
                        f"disabled: {artifact}"
                    )
                parent = (
                    ""
                    if str(object=relative.parent) == "."
                    else str(object=relative.parent)
                )
                self.store.client.log_artifact(
                    run_id=run_id,
                    local_path=str(object=source),
                    artifact_path=parent or None,
                )
                actual = self._readback(
                    client=self.store.client, run_id=run_id, artifact=artifact
                )
                if actual != desired:
                    raise RuntimeError(
                        f"Published artifact failed readback verification: "
                        f"{artifact}"
                    )
            identities[artifact] = desired
        return identities

    def verify(
        self,
        *,
        run_id: str,
        expected: Mapping[str, ArtifactIdentity],
    ) -> dict[str, ArtifactIdentity]:
        """Verify artifact readbacks in a fresh directory per file.

        Args:
            run_id: Isolated local MLflow run owning the artifacts.
            expected: Run-relative paths mapped to expected identities.

        Returns:
            The reread identities, preserving `expected` key order.

        Raises:
            MlflowException: If MLflow cannot download an artifact.
            RuntimeError: If a readback differs from its expected identity.
            ValueError: If an artifact path or run location is unsafe.
        """
        self.store.isolated_run(run_id=run_id)
        verified: dict[str, ArtifactIdentity] = {}
        for artifact, identity in expected.items():
            _artifact_path(artifact=artifact)
            actual = self._readback(
                client=self.store.client, run_id=run_id, artifact=artifact
            )
            if actual != identity:
                message = (
                    "Published artifact failed readback verification: "
                    f"{artifact}"
                )
                raise RuntimeError(message)
            verified[artifact] = actual
        return verified

    def download_verified(
        self,
        *,
        run_id: str,
        expected: Mapping[str, ArtifactIdentity],
        destination: Path,
    ) -> dict[str, Path]:
        """Download and verify files into isolated directories per artifact.

        Args:
            run_id: Isolated local MLflow run owning the artifacts.
            expected: Run-relative paths mapped to expected identities.
            destination: Existing directory containing per-artifact subfolders.

        Returns:
            Exact verified download paths keyed by artifact path.

        Raises:
            MlflowException: If MLflow cannot download an artifact.
            RuntimeError: If a download differs from its expected identity.
            ValueError: If an artifact path, run, or download is unsafe.
        """
        self.store.isolated_run(run_id=run_id)
        downloaded: dict[str, Path] = {}
        for artifact, identity in expected.items():
            _artifact_path(artifact=artifact)
            directory = Path(
                tempfile.mkdtemp(dir=destination, prefix="verified-")
            )
            path = Path(
                self.store.client.download_artifacts(
                    run_id=run_id,
                    path=artifact,
                    dst_path=str(object=directory),
                )
            )
            if path.is_symlink() or not path.is_file():
                raise RuntimeError("Downloaded artifact is not a regular file")
            if file_identity(path=path) != identity:
                raise RuntimeError(
                    "Published artifact failed readback verification: "
                    f"{artifact}"
                )
            downloaded[artifact] = path
        return downloaded

    def commit(
        self,
        *,
        run_id: str,
        evidence_tags: Mapping[str, str],
        run_kind: str,
    ) -> None:
        """Record verified tags, finish the run, and remove staging.

        Args:
            run_id: Isolated run whose publication evidence is already valid.
            evidence_tags: Evidence tags to write before publication state.
            run_kind: Human-readable run kind used in error messages.

        Raises:
            MlflowException: If tag or status updates fail.
            OSError: If successful staging cleanup fails.
            RuntimeError: If written tags or FINISHED status cannot be reread.
            ValueError: If the run's artifact location is unsafe.
        """
        self.store.isolated_run(run_id=run_id)
        tags = {**evidence_tags, "publication_state": "verified"}
        for key, value in tags.items():
            self.store.client.set_tag(
                run_id=run_id, key=key, value=value, synchronous=True
            )
        run = self.store.client.get_run(run_id=run_id)
        if any(run.data.tags.get(key) != value for key, value in tags.items()):
            raise RuntimeError(
                f"{run_kind} publication tags could not be verified"
            )
        self.store.client.set_terminated(run_id=run_id, status="FINISHED")
        if self.store.client.get_run(run_id=run_id).info.status != "FINISHED":
            raise RuntimeError(f"{run_kind} run status could not be verified")
        self.store.remove_workspace(run_id=run_id)
