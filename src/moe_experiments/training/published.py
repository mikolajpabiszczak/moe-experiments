"""Read-only verification of published training evidence."""

import hashlib
import json
import tempfile
from dataclasses import dataclass
from pathlib import Path, PurePosixPath
from typing import Any, Final, cast

from mlflow.entities import Run
from mlflow.tracking.client import MlflowClient
from pydantic import BaseModel, ConfigDict, Field

from moe_experiments.config.experiment import ExperimentConfig
from moe_experiments.tracking import (
    ArtifactPublisher,
    LocalStore,
    canonical_json_bytes,
    measure_file,
)
from moe_experiments.tracking.artifacts import ArtifactIdentity
from moe_experiments.tracking.files import JsonValue
from moe_experiments.training.checkpoints import (
    CheckpointRecord,
    validate_best_checkpoint,
)
from moe_experiments.training.fingerprint import FingerprintResult
from moe_experiments.training.tracking import local_training_run

CONFIG_ARTIFACT: Final = "config/resolved.json"
FINGERPRINT_ARTIFACT: Final = "fingerprint/inputs.json"
BEST_RECORD_ARTIFACT: Final = "recovery/best.json"
LATEST_RECORD_ARTIFACT: Final = "recovery/latest.json"
COMPLETION_ARTIFACT: Final = "recovery/completion.json"
MANIFEST_ARTIFACT: Final = "publication/manifest.json"

_REQUIRED: Final = frozenset(
    {
        CONFIG_ARTIFACT,
        FINGERPRINT_ARTIFACT,
        BEST_RECORD_ARTIFACT,
        LATEST_RECORD_ARTIFACT,
        COMPLETION_ARTIFACT,
    }
)


class PublicationManifest(BaseModel):
    """Schema-version-1 inventory of the other published training artifacts."""

    model_config = ConfigDict(strict=True, extra="forbid")

    schema_version: int = Field(ge=1, le=1)
    run_id: str
    files: dict[str, ArtifactIdentity]

    def encode(self) -> str:
        """Encode using the existing manifest format.

        Returns:
            Sorted JSON text used for publication and digesting.
        """
        return json.dumps(obj=self.model_dump(mode="json"), sort_keys=True)

    def validate_checkpoints(self, *, best: str, latest: str) -> None:
        """Require the exact artifact set once Best and Latest are known.

        Args:
            best: Validated Best checkpoint artifact path.
            latest: Validated Latest checkpoint artifact path.

        Raises:
            ValueError: If manifest entries do not match the recovery records.
        """
        if set(self.files) != _REQUIRED | {best, latest}:
            raise ValueError(
                "Published manifest does not match recovery records"
            )


@dataclass(frozen=True)
class PublishedTraining:
    """Verified published training evidence selected for evaluation.

    Attributes:
        run_id: FINISHED staged-v1 training run identifier.
        fingerprint: Verified training fingerprint digest.
        config: Published resolved training configuration.
        best_artifact: Run-relative Best checkpoint artifact path.
        best_checkpoint: Downloaded, verified Best checkpoint file.
        best_sha256: Best checkpoint SHA-256 digest.
        best_epoch: Zero-based epoch that produced Best.
        best_global_step: Optimizer updates completed at Best.
        state_dict: Verified model state loaded from the Best checkpoint.
    """

    run_id: str
    fingerprint: str
    config: ExperimentConfig
    best_artifact: str
    best_checkpoint: Path
    best_sha256: str
    best_epoch: int
    best_global_step: int
    state_dict: dict[str, Any]


def read_published_object(*, path: Path) -> dict[str, JsonValue]:
    """Read one regular JSON object from a downloaded publication.

    Args:
        path: Downloaded JSON file.

    Returns:
        Decoded JSON object.

    Raises:
        ValueError: If the path or decoded value is invalid.
        OSError: If the file cannot be read.
    """
    if path.is_symlink() or not path.is_file():
        raise ValueError(f"Expected a regular file: {path}")
    value = json.loads(s=path.read_text(encoding="utf-8"))
    if not isinstance(value, dict):
        raise ValueError(f"Expected a JSON object: {path}")
    return cast(dict[str, JsonValue], value)


def parse_published_fingerprint(
    *, payload: dict[str, JsonValue], digest: str
) -> tuple[FingerprintResult, ExperimentConfig]:
    """Validate a downloaded fingerprint and recover its configuration.

    Args:
        payload: Decoded fingerprint payload.
        digest: Fingerprint digest claimed by the training run tag.

    Returns:
        Validated fingerprint and its resolved configuration.

    Raises:
        ValueError: If the payload or digest is invalid.
    """
    if (
        set(payload)
        != {
            "schema_version",
            "config",
            "split",
            "dataset",
            "code",
            "environment",
        }
        or type(payload["schema_version"]) is not int
        or payload["schema_version"] != 2
    ):
        raise ValueError("Invalid fingerprint payload schema")
    if (
        hashlib.sha256(canonical_json_bytes(payload=payload)).hexdigest()
        != digest
    ):
        raise ValueError("Fingerprint payload digest does not match")
    values = payload["config"]
    if not isinstance(values, dict) or "name" in values:
        raise ValueError("Fingerprint lacks its resolved configuration")
    config = ExperimentConfig.model_validate(obj={**values, "name": "staged"})
    if config.model_dump(mode="json", exclude={"name"}) != values:
        raise ValueError(
            "Fingerprint configuration is not complete and resolved"
        )
    return FingerprintResult(digest=digest, payload=payload), config


def load_published_fingerprint(
    *, run: Run, path: Path
) -> tuple[FingerprintResult, ExperimentConfig]:
    """Load and authenticate a published fingerprint artifact.

    Args:
        run: Training run expected to own the fingerprint.
        path: Verified local fingerprint artifact.

    Returns:
        Validated fingerprint and its resolved configuration.

    Raises:
        ValueError: If the tag, schema, digest, or canonical bytes are invalid.
        OSError: If the artifact cannot be read.
    """
    digest = run.data.tags.get("fingerprint")
    if not isinstance(digest, str):
        raise ValueError("Finished run lacks fingerprint tag")
    payload = read_published_object(path=path)
    fingerprint, config = parse_published_fingerprint(
        payload=payload, digest=digest
    )
    if path.read_bytes() != canonical_json_bytes(payload=payload):
        raise ValueError("Published fingerprint payload is not canonical")
    return fingerprint, config


def parse_manifest_for_download(
    *, data: object, run_id: str
) -> PublicationManifest:
    """Validate run ownership and artifact paths before file downloads.

    Args:
        data: Decoded manifest JSON object.
        run_id: Run expected to own the manifest.

    Returns:
        Manifest that can be used to locate files.

    Raises:
        ValueError: If the manifest is invalid or belongs to another run.
    """
    manifest = PublicationManifest.model_validate(obj=data)
    if manifest.run_id != run_id:
        raise ValueError("Published manifest belongs to another run")
    for artifact in manifest.files:
        path = PurePosixPath(artifact)
        if (
            str(object=path) != artifact
            or "\\" in artifact
            or path.is_absolute()
            or ".." in path.parts
            or len(path.parts) != 2
            or path.parts[0]
            not in {"config", "fingerprint", "recovery", "checkpoints"}
        ):
            raise ValueError(
                "Published manifest contains an unsafe artifact path"
            )
    if (
        not _REQUIRED.issubset(manifest.files)
        or len(manifest.files) != len(_REQUIRED) + 2
    ):
        raise ValueError("Published manifest lacks the required artifact set")
    return manifest


def manifest_for_run(
    *, client: MlflowClient, run: Run, destination: Path
) -> PublicationManifest:
    """Authenticate and parse the publication manifest for a training run.

    Args:
        client: Client connected to the run's tracking store.
        run: Training run whose manifest is being authenticated.
        destination: Existing directory receiving the manifest download.

    Returns:
        Validated publication manifest.

    Raises:
        ValueError: If tags, identity, ownership, or paths are invalid.
        OSError: If the manifest cannot be read.
        MlflowException: If the artifact cannot be downloaded.
    """
    run_id = run.info.run_id
    tags = run.data.tags
    if (
        tags.get("publication_state") != "verified"
        or tags.get("fingerprint_schema_version") != "2"
    ):
        raise ValueError("Finished run lacks verified publication tags")
    directory = Path(tempfile.mkdtemp(dir=destination))
    path = Path(
        client.download_artifacts(
            run_id=run_id,
            path=MANIFEST_ARTIFACT,
            dst_path=str(object=directory),
        )
    )
    digest, _ = measure_file(path=path)
    if tags.get("publication_manifest_sha256") != digest:
        raise ValueError("Published manifest digest does not match its tag")
    return parse_manifest_for_download(
        data=read_published_object(path=path), run_id=run_id
    )


def validate_published_run(
    *,
    run: Run,
    fingerprint_config: ExperimentConfig,
    config: ExperimentConfig,
) -> None:
    """Validate config consistency and Git provenance shared by consumers.

    Args:
        run: Training run carrying publication evidence.
        fingerprint_config: Configuration recovered from the fingerprint.
        config: Logged resolved configuration.

    Raises:
        ValueError: If configuration or Git provenance is invalid.
    """
    if config.model_dump(mode="json", exclude={"name"}) != (
        fingerprint_config.model_dump(mode="json", exclude={"name"})
    ):
        raise ValueError("Logged configuration does not match fingerprint")
    if not run.data.tags.get("git_commit") or run.data.tags.get(
        "git_dirty"
    ) not in {"true", "false"}:
        raise ValueError("Run lacks Git provenance")


def verify_published_training(
    *, tracking_directory: Path, run_id: str, destination: Path
) -> PublishedTraining:
    """Read-only verification of a FINISHED staged-v1 training publication.

    Training staging is never modified.

    Args:
        tracking_directory: Local directory containing the tracking store.
        run_id: FINISHED staged-v1 training run identifier.
        destination: Existing directory receiving verified downloads.

    Returns:
        The verified Best checkpoint and its published configuration.

    Raises:
        FileNotFoundError: If the tracking directory does not exist.
        ValueError: If the run is not a FINISHED staged-v1 training run or
            its published evidence is invalid.
        OSError: If local files or storage operations fail.
        RuntimeError: If a checkpoint cannot be loaded.
        MlflowException: If a tracking or artifact operation fails.
    """
    store = LocalStore(directory=tracking_directory)
    run = local_training_run(store=store, run_id=run_id)
    if (
        run.info.status != "FINISHED"
        or run.data.tags.get("storage_protocol") != "staged-v1"
    ):
        raise ValueError("Source must be a FINISHED staged-v1 training run")
    manifest = manifest_for_run(
        client=store.client, run=run, destination=destination
    )
    initial = ArtifactPublisher(store=store).download_verified(
        run_id=run_id,
        expected={
            artifact: manifest.files[artifact]
            for artifact in (
                CONFIG_ARTIFACT,
                FINGERPRINT_ARTIFACT,
                BEST_RECORD_ARTIFACT,
            )
        },
        destination=destination,
    )
    fingerprint, fingerprint_config = load_published_fingerprint(
        run=run, path=initial[FINGERPRINT_ARTIFACT]
    )
    config = ExperimentConfig.model_validate_json(
        json_data=initial[CONFIG_ARTIFACT].read_text(encoding="utf-8")
    )
    validate_published_run(
        run=run, fingerprint_config=fingerprint_config, config=config
    )
    best = CheckpointRecord.model_validate(
        obj=read_published_object(path=initial[BEST_RECORD_ARTIFACT])
    )
    best.validate_binding(run_id=run_id, digest=fingerprint.digest)
    if best.role != "best":
        raise ValueError("Recovery record has invalid role")
    checkpoint_paths = [
        artifact
        for artifact in manifest.files
        if artifact.startswith("checkpoints/")
    ]
    if len(checkpoint_paths) != 2 or best.checkpoint not in checkpoint_paths:
        raise ValueError("Published manifest does not match recovery records")
    latest_checkpoint = (set(checkpoint_paths) - {best.checkpoint}).pop()
    manifest.validate_checkpoints(
        best=best.checkpoint, latest=latest_checkpoint
    )
    manifest_identity = manifest.files[best.checkpoint]
    if (
        manifest_identity.sha256 != best.checkpoint_sha256
        or manifest_identity.bytes != best.checkpoint_bytes
    ):
        raise ValueError("Published manifest does not match recovery records")
    checkpoint_path = ArtifactPublisher(store=store).download_verified(
        run_id=run_id,
        expected={best.checkpoint: manifest.files[best.checkpoint]},
        destination=destination,
    )[best.checkpoint]
    moe = config.model.moe
    checkpoint = validate_best_checkpoint(
        best=best,
        path=checkpoint_path,
        requires_accelerator_rng=config.runtime.device in {"mps", "cuda"},
        requires_soft_temperature=(
            moe is not None and moe.routing_mode == "soft_moe"
        ),
        identity_verified=True,
    )
    state_dict = checkpoint["state_dict"]
    if not isinstance(state_dict, dict):
        raise ValueError("Checkpoint lacks model state")
    return PublishedTraining(
        run_id=run_id,
        fingerprint=fingerprint.digest,
        config=config,
        best_artifact=best.checkpoint,
        best_checkpoint=checkpoint_path,
        best_sha256=best.checkpoint_sha256,
        best_epoch=best.epoch,
        best_global_step=best.global_step,
        state_dict=state_dict,
    )
