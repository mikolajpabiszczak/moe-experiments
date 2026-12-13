import hashlib
import json
import os
import tempfile
from dataclasses import dataclass
from pathlib import Path
from typing import Any, cast

from lightning.pytorch import Trainer
from lightning.pytorch.trainer.states import TrainerFn, TrainerStatus
from loguru import logger
from mlflow.entities import Run
from mlflow.tracking.client import MlflowClient
from pydantic import BaseModel, ConfigDict, Field

from moe_experiments.config.experiment import ExperimentConfig
from moe_experiments.tracking import (
    ArtifactPublisher,
    LocalStore,
    canonical_json_bytes,
    failure_guard,
    flush_and_sync,
    measure_file,
    sync_directory,
)
from moe_experiments.tracking.artifacts import ArtifactIdentity
from moe_experiments.tracking.files import JsonValue
from moe_experiments.training._checkpoint_evidence import (
    validate_best_checkpoint,
    validate_completed_checkpoints,
)
from moe_experiments.training._checkpoint_format import (
    CheckpointRecord,
    LatestCheckpointRecord,
    ValidationPoint,
)
from moe_experiments.training._epoch_metrics import (
    accuracy_name,
    required_training_names,
)
from moe_experiments.training._publication_manifest import (
    BEST_RECORD_ARTIFACT,
    COMPLETION_ARTIFACT,
    CONFIG_ARTIFACT,
    FINGERPRINT_ARTIFACT,
    LATEST_RECORD_ARTIFACT,
    MANIFEST_ARTIFACT,
    PublicationManifest,
    parse_manifest_for_download,
)
from moe_experiments.training.fingerprint import FingerprintResult
from moe_experiments.training.staging import EpochBoundaryCheckpoint
from moe_experiments.training.tracking import (
    DeferredPublicationMLFlowLogger,
    _local_training_run,
)


class _Completion(BaseModel):
    model_config = ConfigDict(strict=True, extra="forbid")

    schema_version: int = Field(ge=1, le=1)
    run_id: str
    fingerprint: str = Field(pattern=r"^[0-9a-f]{64}$")
    epochs: int = Field(gt=0)
    best_epoch: int = Field(ge=0)
    best_checkpoint_sha256: str = Field(pattern=r"^[0-9a-f]{64}$")
    latest_checkpoint_sha256: str = Field(pattern=r"^[0-9a-f]{64}$")


@dataclass(frozen=True)
class _Bundle:
    fingerprint: FingerprintResult
    config: ExperimentConfig
    best: CheckpointRecord
    latest: LatestCheckpointRecord
    completion: _Completion
    history: list[ValidationPoint]
    paths: dict[str, Path]


@dataclass(frozen=True)
class _PublicationFile:
    artifact: str
    source: Path
    identity: ArtifactIdentity


def _read_object(*, path: Path) -> dict[str, JsonValue]:
    if path.is_symlink() or not path.is_file():
        raise ValueError(f"Expected a regular file: {path}")
    value = json.loads(s=path.read_text(encoding="utf-8"))
    if not isinstance(value, dict):
        raise ValueError(f"Expected a JSON object: {path}")
    return cast(dict[str, JsonValue], value)


def _fingerprint(
    *, payload: dict[str, JsonValue], digest: str
) -> tuple[FingerprintResult, ExperimentConfig]:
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


def _read_checkpoint_records(
    *, best_file: Path, latest_file: Path, run_id: str, digest: str
) -> tuple[CheckpointRecord, LatestCheckpointRecord]:
    best = CheckpointRecord.model_validate(obj=_read_object(path=best_file))
    latest = LatestCheckpointRecord.model_validate(
        obj=_read_object(path=latest_file)
    )
    best.validate_binding(run_id=run_id, digest=digest)
    latest.validate_binding(run_id=run_id, digest=digest)
    return best, latest


def _validate_bundle(
    *,
    run_id: str,
    fingerprint: FingerprintResult,
    config: ExperimentConfig,
    best: CheckpointRecord,
    latest: LatestCheckpointRecord,
    completion: _Completion | None,
    paths: dict[str, Path],
) -> _Bundle:
    epochs = config.optim.epochs
    moe = config.model.moe
    history = validate_completed_checkpoints(
        best=best,
        latest=latest,
        paths=paths,
        epochs=epochs,
        requires_accelerator_rng=config.runtime.device in {"mps", "cuda"},
        requires_soft_temperature=(
            moe is not None and moe.routing_mode == "soft_moe"
        ),
    )
    expected = _Completion(
        schema_version=1,
        run_id=run_id,
        fingerprint=fingerprint.digest,
        epochs=epochs,
        best_epoch=best.epoch,
        best_checkpoint_sha256=best.checkpoint_sha256,
        latest_checkpoint_sha256=latest.checkpoint_sha256,
    )
    if completion is not None and completion != expected:
        raise ValueError("Completion marker does not match recovery records")
    return _Bundle(
        fingerprint=fingerprint,
        config=config,
        best=best,
        latest=latest,
        completion=expected,
        history=history,
        paths=paths,
    )


def _staged_bundle(
    *, directory: Path, run_id: str, require_completion: bool
) -> _Bundle:
    workspace = LocalStore(directory=directory).workspace(run_id=run_id)
    if not workspace.is_dir() or (workspace / "checkpoints").is_symlink():
        raise ValueError("Training staging workspace is missing or unsafe")
    fingerprint_file = _read_object(path=workspace / "fingerprint.json")
    payload = fingerprint_file.get("payload")
    digest = fingerprint_file.get("digest")
    if (
        set(fingerprint_file) != {"payload", "digest"}
        or not isinstance(payload, dict)
        or not isinstance(digest, str)
    ):
        raise ValueError("Invalid staged fingerprint")
    fingerprint, config = _fingerprint(payload=payload, digest=digest)
    best, latest = _read_checkpoint_records(
        best_file=workspace / "best.json",
        latest_file=workspace / "latest.json",
        run_id=run_id,
        digest=digest,
    )
    marker_path = workspace / "completion.json"
    if require_completion:
        completion = _Completion.model_validate(
            obj=_read_object(path=marker_path)
        )
    else:
        if marker_path.exists() or marker_path.is_symlink():
            raise FileExistsError(
                f"Completion marker already exists: {marker_path}"
            )
        completion = None
    paths = {
        best.checkpoint: workspace / best.checkpoint,
        latest.checkpoint: workspace / latest.checkpoint,
        BEST_RECORD_ARTIFACT: workspace / "best.json",
        LATEST_RECORD_ARTIFACT: workspace / "latest.json",
        COMPLETION_ARTIFACT: marker_path,
    }
    return _validate_bundle(
        run_id=run_id,
        fingerprint=fingerprint,
        config=config,
        best=best,
        latest=latest,
        completion=completion,
        paths=paths,
    )


def _write_completion(*, path: Path, completion: _Completion) -> None:
    temporary: Path | None = None
    linked = False
    try:
        with tempfile.NamedTemporaryFile(
            mode="w",
            encoding="utf-8",
            dir=path.parent,
            prefix=".completion.",
            suffix=".tmp",
            delete=False,
        ) as stream:
            temporary = Path(stream.name)
            json.dump(obj=completion.model_dump(), fp=stream, sort_keys=True)
            flush_and_sync(stream=stream.file)
        os.link(src=temporary, dst=path)
        linked = True
        sync_directory(path=path.parent)
    except BaseException:
        if linked:
            try:
                path.unlink()
                sync_directory(path=path.parent)
            except OSError as cleanup_error:
                logger.exception(
                    "Could not remove uncertain completion marker: {}",
                    cleanup_error,
                )
        raise
    finally:
        if temporary is not None:
            temporary.unlink(missing_ok=True)


def record_training_completion(
    *, trainer: Trainer, tracking_directory: Path, run_id: str
) -> None:
    """Record a successfully returned fit after validating its staged boundary.

    Args:
        trainer: Trainer whose fit returned successfully.
        tracking_directory: Local directory containing the tracking store.
        run_id: Existing staged training attempt identifier.

    Raises:
        ValueError: If the fit, run, history or staged files are inconsistent.
        FileExistsError: If the completion marker already exists.
        OSError: If staged files or the marker cannot be read or written.
        RuntimeError: If a checkpoint cannot be loaded.
        MlflowException: If the training run cannot be read.
    """
    store = LocalStore(directory=tracking_directory)
    run = _local_training_run(store=store, run_id=run_id)
    directory = store.directory
    if (
        run.info.status != "RUNNING"
        or run.data.tags.get("storage_protocol") != "staged-v1"
        or run.data.tags.get("publication_state") != "pending"
    ):
        raise ValueError("Training run is not awaiting completion")
    loggers = [
        item
        for item in trainer.loggers
        if isinstance(item, DeferredPublicationMLFlowLogger)
        and item.run_id == run_id
        and item.tracking_directory == directory
    ]
    callbacks = [
        item
        for item in trainer.checkpoint_callbacks
        if isinstance(item, EpochBoundaryCheckpoint)
        and item.run_id == run_id
        and item.tracking_directory.resolve() == directory
    ]
    if (
        trainer.state.fn != TrainerFn.FITTING
        or trainer.state.status != TrainerStatus.FINISHED
        or len(loggers) != 1
        or len(callbacks) != 1
    ):
        raise ValueError(
            "Completion requires the matching successfully returned fit"
        )
    bundle = _staged_bundle(
        directory=directory, run_id=run_id, require_completion=False
    )
    if (
        callbacks[0].fingerprint.digest != bundle.fingerprint.digest
        or trainer.current_epoch != bundle.config.optim.epochs
        or trainer.global_step != bundle.latest.global_step
        or trainer.estimated_stepping_batches != trainer.global_step
    ):
        raise ValueError(
            "Fit did not complete its configured epoch and update budget"
        )
    _write_completion(
        path=store.workspace(run_id=run_id) / "completion.json",
        completion=bundle.completion,
    )


def _validate_run_contents(
    *, client: MlflowClient, run: Run, bundle: _Bundle, config_path: Path
) -> None:
    values = _read_object(path=config_path)
    config = ExperimentConfig.model_validate(obj=values)
    if (
        config.model_dump(mode="json", exclude={"name"})
        != bundle.fingerprint.payload["config"]
    ):
        raise ValueError("Logged configuration does not match fingerprint")
    if not run.data.tags.get("git_commit") or run.data.tags.get(
        "git_dirty"
    ) not in {"true", "false"}:
        raise ValueError("Run lacks Git provenance")
    expected_steps = [point.global_step - 1 for point in bundle.history]
    moe = bundle.config.model.moe
    names = required_training_names(
        routing_mode=moe.routing_mode if moe is not None else None,
        num_layers=bundle.config.model.num_layers,
        num_experts=moe.num_experts if moe is not None else 0,
        auxiliary_training=moe is not None and moe.aux_loss_weight > 0.0,
    )
    val_accuracy = accuracy_name(stage="val")
    for name in sorted(names):
        metrics = sorted(
            client.get_metric_history(run_id=run.info.run_id, key=name),
            key=lambda metric: metric.step,
        )
        if [metric.step for metric in metrics] != expected_steps:
            raise ValueError(f"Run lacks complete metric history: {name}")
        if name == val_accuracy and any(
            metric.value != point.val_accuracy
            for metric, point in zip(metrics, bundle.history, strict=True)
        ):
            raise ValueError("Validation metrics disagree with staged history")


def _publish_files(
    *,
    publisher: ArtifactPublisher,
    run_id: str,
    bundle: _Bundle,
    run: Run,
    temporary: Path,
) -> None:
    client = publisher.store.client
    sources = temporary / "sources"
    sources.mkdir()
    config_path = Path(
        client.download_artifacts(
            run_id=run_id, path=CONFIG_ARTIFACT, dst_path=str(object=sources)
        )
    )
    _validate_run_contents(
        client=client, run=run, bundle=bundle, config_path=config_path
    )
    inputs = sources / FINGERPRINT_ARTIFACT
    inputs.parent.mkdir()
    inputs.write_bytes(
        data=canonical_json_bytes(payload=bundle.fingerprint.payload)
    )
    source_files = {
        **bundle.paths,
        FINGERPRINT_ARTIFACT: inputs,
        CONFIG_ARTIFACT: config_path,
    }
    files = []
    for artifact, source in source_files.items():
        digest, size = measure_file(path=source)
        files.append(
            _PublicationFile(
                artifact=artifact,
                source=source,
                identity=ArtifactIdentity(sha256=digest, bytes=size),
            )
        )
    manifest = PublicationManifest(
        schema_version=1,
        run_id=run_id,
        files={file.artifact: file.identity for file in files},
    )
    manifest.validate_checkpoints(
        best=bundle.best.checkpoint, latest=bundle.latest.checkpoint
    )
    manifest_path = sources / MANIFEST_ARTIFACT
    manifest_path.parent.mkdir()
    manifest_path.write_text(
        data=manifest.encode(),
        encoding="utf-8",
    )
    manifest_digest, manifest_size = measure_file(path=manifest_path)
    manifest_file = _PublicationFile(
        artifact=MANIFEST_ARTIFACT,
        source=manifest_path,
        identity=ArtifactIdentity(sha256=manifest_digest, bytes=manifest_size),
    )
    files.append(manifest_file)
    client.set_tag(
        run_id=run_id,
        key="publication_state",
        value="publishing",
        synchronous=True,
    )
    try:
        identities = publisher.publish(
            run_id=run_id,
            files={file.artifact: file.source for file in files},
            expected={file.artifact: file.identity for file in files},
        )
        publisher.verify(run_id=run_id, expected=identities)
    except RuntimeError as error:
        if "Published artifact failed readback verification" in str(error):
            raise RuntimeError(
                str(error).replace("readback verification", "verification")
            ) from error
        raise
    for file in files:
        digest, size = measure_file(path=file.source)
        if digest != file.identity.sha256 or size != file.identity.bytes:
            raise RuntimeError(
                f"Staged artifact changed during publication: {file.artifact}"
            )
    publisher.commit(
        run_id=run_id,
        evidence_tags={
            "fingerprint": bundle.fingerprint.digest,
            "fingerprint_schema_version": "2",
            "publication_manifest_sha256": manifest_file.identity.sha256,
        },
        run_kind="Training",
    )


def _published_bundle(
    *, publisher: ArtifactPublisher, run: Run, destination: Path
) -> _Bundle:
    client = publisher.store.client
    run_id = run.info.run_id
    tags = run.data.tags
    if (
        tags.get("publication_state") != "verified"
        or tags.get("fingerprint_schema_version") != "2"
    ):
        raise ValueError("Finished run lacks verified publication tags")
    manifest_directory = Path(tempfile.mkdtemp(dir=destination))
    manifest_path = Path(
        client.download_artifacts(
            run_id=run_id,
            path=MANIFEST_ARTIFACT,
            dst_path=str(object=manifest_directory),
        )
    )
    manifest_digest, manifest_size = measure_file(path=manifest_path)
    manifest_identity = ArtifactIdentity(
        sha256=manifest_digest, bytes=manifest_size
    )
    if tags.get("publication_manifest_sha256") != manifest_identity.sha256:
        raise ValueError("Published manifest digest does not match its tag")
    manifest = parse_manifest_for_download(
        data=_read_object(path=manifest_path), run_id=run_id
    )
    paths = publisher.download_verified(
        run_id=run_id,
        expected=manifest.files,
        destination=destination,
    )
    payload = _read_object(path=paths[FINGERPRINT_ARTIFACT])
    digest = tags.get("fingerprint")
    if not isinstance(digest, str):
        raise ValueError("Finished run lacks fingerprint tag")
    fingerprint, config = _fingerprint(payload=payload, digest=digest)
    if paths[FINGERPRINT_ARTIFACT].read_bytes() != canonical_json_bytes(
        payload=payload
    ):
        raise ValueError("Published fingerprint payload is not canonical")
    best, latest = _read_checkpoint_records(
        best_file=paths[BEST_RECORD_ARTIFACT],
        latest_file=paths[LATEST_RECORD_ARTIFACT],
        run_id=run_id,
        digest=digest,
    )
    completion = _Completion.model_validate(
        obj=_read_object(path=paths[COMPLETION_ARTIFACT])
    )
    manifest.validate_checkpoints(
        best=best.checkpoint, latest=latest.checkpoint
    )
    bundle = _validate_bundle(
        run_id=run_id,
        fingerprint=fingerprint,
        config=config,
        best=best,
        latest=latest,
        completion=completion,
        paths=paths,
    )
    _validate_run_contents(
        client=client,
        run=run,
        bundle=bundle,
        config_path=paths[CONFIG_ARTIFACT],
    )
    return bundle


def _publish(*, store: LocalStore, run: Run) -> None:
    run_id = run.info.run_id
    client = store.client
    publisher = ArtifactPublisher(store=store)
    if run.data.tags.get("storage_protocol") != "staged-v1":
        raise ValueError("Run does not use staged publication")
    if run.info.status not in {"RUNNING", "FAILED", "KILLED", "FINISHED"}:
        raise ValueError("Run status does not permit publication recovery")
    if run.info.status != "FINISHED" and run.data.tags.get(
        "publication_state"
    ) not in {"pending", "publishing", "verified"}:
        raise ValueError("Run lacks a valid publication state")
    with (
        failure_guard(client=client, run_id=run_id),
        tempfile.TemporaryDirectory(
            dir=store.directory, prefix=".publication-"
        ) as temporary_name,
    ):
        temporary = Path(temporary_name)
        if run.info.status == "FINISHED":
            _published_bundle(
                publisher=publisher,
                run=run,
                destination=temporary,
            )
        else:
            bundle = _staged_bundle(
                directory=store.directory,
                run_id=run_id,
                require_completion=True,
            )
            _publish_files(
                publisher=publisher,
                run_id=run_id,
                bundle=bundle,
                run=run,
                temporary=temporary,
            )
        if run.info.status == "FINISHED":
            store.remove_workspace(run_id=run_id)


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


def _manifest_for_run(
    *, client: MlflowClient, run: Run, destination: Path
) -> PublicationManifest:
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
        data=_read_object(path=path), run_id=run_id
    )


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
    run = _local_training_run(store=store, run_id=run_id)
    if (
        run.info.status != "FINISHED"
        or run.data.tags.get("storage_protocol") != "staged-v1"
    ):
        raise ValueError("Source must be a FINISHED staged-v1 training run")
    client = store.client
    manifest = _manifest_for_run(
        client=client, run=run, destination=destination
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
    fingerprint_tag = run.data.tags.get("fingerprint")
    if not isinstance(fingerprint_tag, str):
        raise ValueError("Finished run lacks fingerprint tag")
    payload = _read_object(path=initial[FINGERPRINT_ARTIFACT])
    fingerprint, fingerprint_config = _fingerprint(
        payload=payload, digest=fingerprint_tag
    )
    if initial[FINGERPRINT_ARTIFACT].read_bytes() != canonical_json_bytes(
        payload=payload
    ):
        raise ValueError("Published fingerprint payload is not canonical")
    config = ExperimentConfig.model_validate_json(
        json_data=initial[CONFIG_ARTIFACT].read_text(encoding="utf-8")
    )
    logged_config = config.model_dump(mode="json", exclude={"name"})
    fingerprint_values = fingerprint_config.model_dump(
        mode="json", exclude={"name"}
    )
    if logged_config != fingerprint_values:
        raise ValueError("Logged configuration does not match fingerprint")
    if not run.data.tags.get("git_commit") or run.data.tags.get(
        "git_dirty"
    ) not in {"true", "false"}:
        raise ValueError("Run lacks Git provenance")
    best = CheckpointRecord.model_validate(
        obj=_read_object(path=initial[BEST_RECORD_ARTIFACT])
    )
    best.validate_binding(run_id=run_id, digest=fingerprint.digest)
    if best.role != "best":
        raise ValueError("Recovery record has invalid role")
    checkpoint_paths = [
        artifact
        for artifact in manifest.files
        if artifact.startswith("checkpoints/")
    ]
    if best.checkpoint not in checkpoint_paths:
        raise ValueError("Published manifest does not match recovery records")
    manifest.validate_checkpoints(
        best=best.checkpoint,
        latest=(set(checkpoint_paths) - {best.checkpoint}).pop(),
    )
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


def publish_training(*, tracking_directory: Path, run_id: str) -> None:
    """Verify and publish a completed staged training attempt.

    Args:
        tracking_directory: Local directory containing the tracking store.
        run_id: Completed staged training attempt identifier.

    Raises:
        ValueError: If run, staging, metadata or artifacts are inconsistent.
        OSError: If local files or storage operations fail.
        RuntimeError: If checkpoint loading or publication verification fails.
        MlflowException: If a tracking or artifact operation fails.
    """
    store = LocalStore(directory=tracking_directory)
    run = _local_training_run(store=store, run_id=run_id)
    _publish(store=store, run=run)


def recover_publish(
    *, tracking_directory: Path, run_id: str, confirm_not_running: bool
) -> None:
    """Recover a completed publication without retraining.

    Args:
        tracking_directory: Local directory containing the tracking store.
        run_id: Completed staged training attempt identifier.
        confirm_not_running: Owner confirmation that no process is writing.

    Raises:
        ValueError: If confirmation is absent or recovery evidence is invalid.
        OSError: If local files or storage operations fail.
        RuntimeError: If checkpoint loading or publication verification fails.
        MlflowException: If a tracking or artifact operation fails.
    """
    if not confirm_not_running:
        raise ValueError(
            "Recovery requires confirmation that no process is writing"
        )
    publish_training(tracking_directory=tracking_directory, run_id=run_id)
