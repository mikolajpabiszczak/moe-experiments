import hashlib
import json
import math
import os
import shutil
import tempfile
from dataclasses import dataclass
from itertools import pairwise
from pathlib import Path, PurePosixPath
from typing import Annotated, Literal, cast

import torch
import typer
from lightning.pytorch import Trainer
from lightning.pytorch.trainer.states import TrainerFn, TrainerStatus
from loguru import logger
from mlflow.entities import Run
from mlflow.tracking.client import MlflowClient
from pydantic import BaseModel, ConfigDict, Field

from moe_experiments.config.experiment import ExperimentConfig
from moe_experiments.training._durable_files import (
    flush_and_sync,
    sync_directory,
)
from moe_experiments.training.fingerprint import (
    FingerprintResult,
    JsonValue,
    _canonical_json_bytes,
)
from moe_experiments.training.staging import (
    EpochBoundaryCheckpoint,
    _file_identity,
)
from moe_experiments.training.tracking import (
    DeferredPublicationMLFlowLogger,
    _local_training_run,
)


class _Record(BaseModel):
    model_config = ConfigDict(strict=True, extra="forbid", allow_inf_nan=False)

    schema_version: int = Field(ge=1, le=1)
    role: Literal["best", "latest"]
    run_id: str
    fingerprint: str = Field(pattern=r"^[0-9a-f]{64}$")
    epoch: int = Field(ge=0)
    global_step: int = Field(gt=0)
    val_accuracy: float = Field(ge=0.0, le=1.0)
    checkpoint: str
    checkpoint_sha256: str = Field(pattern=r"^[0-9a-f]{64}$")
    checkpoint_bytes: int = Field(gt=0)


class _LatestRecord(_Record):
    role: Literal["latest"]
    best: _Record


class _Completion(BaseModel):
    model_config = ConfigDict(strict=True, extra="forbid")

    schema_version: int = Field(ge=1, le=1)
    run_id: str
    fingerprint: str = Field(pattern=r"^[0-9a-f]{64}$")
    epochs: int = Field(gt=0)
    best_epoch: int = Field(ge=0)
    best_checkpoint_sha256: str = Field(pattern=r"^[0-9a-f]{64}$")
    latest_checkpoint_sha256: str = Field(pattern=r"^[0-9a-f]{64}$")


class _HistoryPoint(BaseModel):
    model_config = ConfigDict(strict=True, extra="forbid", allow_inf_nan=False)

    epoch: int = Field(ge=0)
    global_step: int = Field(gt=0)
    val_accuracy: float = Field(ge=0.0, le=1.0)


class _Identity(BaseModel):
    model_config = ConfigDict(strict=True, extra="forbid")

    sha256: str = Field(pattern=r"^[0-9a-f]{64}$")
    bytes: int = Field(gt=0)


class _Manifest(BaseModel):
    model_config = ConfigDict(strict=True, extra="forbid")

    schema_version: int = Field(ge=1, le=1)
    run_id: str
    files: dict[str, _Identity]


@dataclass(frozen=True)
class _Bundle:
    fingerprint: FingerprintResult
    config: ExperimentConfig
    best: _Record
    latest: _LatestRecord
    completion: _Completion
    history: list[_HistoryPoint]
    paths: dict[str, Path]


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
        hashlib.sha256(_canonical_json_bytes(payload=payload)).hexdigest()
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


def _workspace(*, directory: Path, run_id: str) -> Path:
    staging = directory / "staging"
    workspace = staging / run_id
    if staging.is_symlink() or workspace.is_symlink():
        raise ValueError("Staging directories must not be symlinks")
    return workspace


def _record_path(*, record: _Record, run_id: str, digest: str) -> str:
    expected = f"checkpoints/{record.role}-{record.epoch:06}.ckpt"
    if (
        record.run_id != run_id
        or record.fingerprint != digest
        or record.checkpoint != expected
    ):
        raise ValueError("Recovery record has invalid ownership or path")
    return expected


def _checkpoint(
    *, path: Path, record: _Record, config: ExperimentConfig
) -> dict[str, object]:
    if path.is_symlink() or not path.is_file():
        raise ValueError(f"Checkpoint is not a regular file: {path}")
    if _file_identity(path=path) != (
        record.checkpoint_sha256,
        record.checkpoint_bytes,
    ):
        raise ValueError("Checkpoint size or digest does not match its record")
    saved = torch.load(f=path, map_location="cpu", weights_only=True)
    if not isinstance(saved, dict):
        raise ValueError("Checkpoint is not a mapping")
    if (
        saved.get("epoch") != record.epoch
        or saved.get("global_step") != record.global_step
    ):
        raise ValueError("Checkpoint boundary does not match its record")
    state = saved.get("state_dict")
    optimizers = saved.get("optimizer_states")
    schedulers = saved.get("lr_schedulers")
    callbacks = saved.get("callbacks")
    rng = saved.get("recovery_rng")
    data = saved.get("CIFAR100DataModule")
    if (
        not isinstance(state, dict)
        or not state
        or not isinstance(optimizers, list)
        or len(optimizers) != 1
        or not isinstance(optimizers[0], dict)
        or not optimizers[0]
        or not isinstance(schedulers, list)
        or len(schedulers) != 1
        or not isinstance(schedulers[0], dict)
        or not schedulers[0]
        or not isinstance(callbacks, dict)
        or not isinstance(rng, dict)
        or "python" not in rng
        or not isinstance(rng.get("torch_cpu"), torch.Tensor)
        or not isinstance(data, dict)
        or not isinstance(data.get("generators"), dict)
        or set(data["generators"]) != {"train", "val", "test"}
        or not all(
            isinstance(value, torch.Tensor)
            for value in data["generators"].values()
        )
    ):
        raise ValueError("Checkpoint lacks full recovery state")
    if config.runtime.device in {"mps", "cuda"} and not isinstance(
        rng.get("accelerator"), torch.Tensor
    ):
        raise ValueError("Checkpoint lacks accelerator RNG state")
    moe = config.model.moe
    if moe is not None and moe.routing_mode == "soft_moe":
        alpha = state.get("soft_alpha")
        if (
            not isinstance(alpha, torch.Tensor)
            or alpha.numel() != 1
            or not math.isfinite(float(alpha.item()))
            or float(alpha.item()) <= 0.0
        ):
            raise ValueError("Checkpoint lacks valid soft temperature")
    return cast(dict[str, object], saved)


def _callback_state(
    *, saved: dict[str, object], callback_key: str
) -> dict[str, object]:
    callbacks = saved.get("callbacks")
    if not isinstance(callbacks, dict):
        raise ValueError("Checkpoint lacks callback state")
    state = callbacks.get(callback_key)
    if not isinstance(state, dict):
        raise ValueError("Checkpoint lacks epoch-boundary selection state")
    return cast(dict[str, object], state)


def _history(*, state: dict[str, object]) -> list[_HistoryPoint]:
    values = state.get("history")
    if not isinstance(values, list):
        raise ValueError("Checkpoint lacks validation history")
    return [_HistoryPoint.model_validate(obj=value) for value in values]


def _validate_bundle(
    *,
    run_id: str,
    fingerprint: FingerprintResult,
    config: ExperimentConfig,
    best: _Record,
    latest: _LatestRecord,
    completion: _Completion | None,
    paths: dict[str, Path],
    callback_key: str,
) -> _Bundle:
    if best.role != "best" or latest.best.role != "best":
        raise ValueError("Recovery records have invalid roles")
    best_path = _record_path(
        record=best, run_id=run_id, digest=fingerprint.digest
    )
    latest_path = _record_path(
        record=latest, run_id=run_id, digest=fingerprint.digest
    )
    _record_path(record=latest.best, run_id=run_id, digest=fingerprint.digest)
    if latest.best != best or best.epoch > latest.epoch:
        raise ValueError("Latest does not bind the committed Best record")
    if best_path not in paths or latest_path not in paths:
        raise ValueError("Recovery checkpoints are missing")
    best_saved = _checkpoint(path=paths[best_path], record=best, config=config)
    latest_saved = _checkpoint(
        path=paths[latest_path], record=latest, config=config
    )
    latest_state = _callback_state(
        saved=latest_saved, callback_key=callback_key
    )
    history = _history(state=latest_state)
    epochs = config.optim.epochs
    if (
        len(history) != epochs
        or [point.epoch for point in history] != list(range(epochs))
        or any(
            left.global_step >= right.global_step
            for left, right in pairwise(history)
        )
        or latest.epoch != epochs - 1
    ):
        raise ValueError(
            "Checkpoint lacks a complete ordered validation history"
        )
    last = history[-1]
    if (last.epoch, last.global_step, last.val_accuracy) != (
        latest.epoch,
        latest.global_step,
        latest.val_accuracy,
    ):
        raise ValueError("Latest record disagrees with checkpoint history")
    selected = max(history, key=lambda point: point.val_accuracy)
    if (
        (selected.epoch, selected.global_step, selected.val_accuracy)
        != (best.epoch, best.global_step, best.val_accuracy)
        or latest_state.get("selection") != selected.model_dump()
        or latest_state.get("best") != best.model_dump()
    ):
        raise ValueError("Checkpoint selection does not match earliest Best")
    best_state = _callback_state(saved=best_saved, callback_key=callback_key)
    if (
        _history(state=best_state) != history[: best.epoch + 1]
        or best_state.get("selection") != selected.model_dump()
    ):
        raise ValueError("Best checkpoint selection does not match history")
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
    workspace = _workspace(directory=directory, run_id=run_id)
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
    best = _Record.model_validate(
        obj=_read_object(path=workspace / "best.json")
    )
    latest = _LatestRecord.model_validate(
        obj=_read_object(path=workspace / "latest.json")
    )
    best_path = _record_path(record=best, run_id=run_id, digest=digest)
    latest_path = _record_path(record=latest, run_id=run_id, digest=digest)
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
    callback_key = EpochBoundaryCheckpoint(
        tracking_directory=directory, run_id=run_id, fingerprint=fingerprint
    ).state_key
    paths = {
        best_path: workspace / best_path,
        latest_path: workspace / latest_path,
        "recovery/best.json": workspace / "best.json",
        "recovery/latest.json": workspace / "latest.json",
        "recovery/completion.json": marker_path,
    }
    return _validate_bundle(
        run_id=run_id,
        fingerprint=fingerprint,
        config=config,
        best=best,
        latest=latest,
        completion=completion,
        paths=paths,
        callback_key=callback_key,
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
    directory, _, run = _local_training_run(
        tracking_directory=tracking_directory, run_id=run_id
    )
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
        path=_workspace(directory=directory, run_id=run_id)
        / "completion.json",
        completion=bundle.completion,
    )


def _metric_names(*, config: ExperimentConfig) -> set[str]:
    names = {
        f"{stage}_{metric}"
        for stage in ("train", "val")
        for metric in ("loss", "accuracy")
    }
    moe = config.model.moe
    if moe is None:
        return names
    if moe.routing_mode == "top_k" and moe.aux_loss_weight > 0.0:
        names.update({"train_classification_loss", "train_aux_loss"})
    for stage in ("train", "val"):
        for layer in range(config.model.num_layers):
            prefix = f"{stage}_moe_layer_{layer}_"
            if moe.routing_mode == "soft_moe":
                names.update(
                    prefix + name
                    for name in (
                        "mean_active_experts",
                        "k",
                        "router_entropy",
                        "tokens_dropped",
                    )
                )
            else:
                names.update(
                    prefix + name
                    for name in (
                        "router_entropy",
                        "aux_loss",
                        "tokens_dropped",
                    )
                )
                for expert in range(moe.num_experts):
                    names.add(f"{prefix}expert_fraction_expert_{expert}")
                    names.add(f"{prefix}mean_router_prob_expert_{expert}")
            for expert in range(moe.num_experts):
                names.add(f"{prefix}capacity_overflow_expert_{expert}")
    return names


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
    for name in sorted(_metric_names(config=bundle.config)):
        metrics = sorted(
            client.get_metric_history(run_id=run.info.run_id, key=name),
            key=lambda metric: metric.step,
        )
        if [metric.step for metric in metrics] != expected_steps:
            raise ValueError(f"Run lacks complete metric history: {name}")
        if name == "val_accuracy" and any(
            metric.value != point.val_accuracy
            for metric, point in zip(metrics, bundle.history, strict=True)
        ):
            raise ValueError("Validation metrics disagree with staged history")


def _identity(*, path: Path) -> _Identity:
    digest, size = _file_identity(path=path)
    return _Identity(sha256=digest, bytes=size)


def _download(
    *, client: MlflowClient, run_id: str, artifact: str, destination: Path
) -> Path:
    return Path(
        client.download_artifacts(
            run_id=run_id, path=artifact, dst_path=str(object=destination)
        )
    )


def _artifact_exists(
    *, client: MlflowClient, run_id: str, artifact: str
) -> bool:
    path = PurePosixPath(artifact)
    return any(
        item.path == artifact and not item.is_dir
        for item in client.list_artifacts(
            run_id=run_id, path=str(object=path.parent)
        )
    )


def _matches(
    *,
    client: MlflowClient,
    run_id: str,
    artifact: str,
    identity: _Identity,
    destination: Path,
) -> bool:
    if not _artifact_exists(client=client, run_id=run_id, artifact=artifact):
        return False
    downloaded = _download(
        client=client,
        run_id=run_id,
        artifact=artifact,
        destination=destination,
    )
    return _identity(path=downloaded) == identity


def _publish_files(
    *,
    client: MlflowClient,
    run_id: str,
    bundle: _Bundle,
    run: Run,
    temporary: Path,
) -> None:
    sources = temporary / "sources"
    downloads = temporary / "downloads"
    sources.mkdir()
    downloads.mkdir()
    config_path = _download(
        client=client,
        run_id=run_id,
        artifact="config/resolved.json",
        destination=sources,
    )
    _validate_run_contents(
        client=client, run=run, bundle=bundle, config_path=config_path
    )
    inputs = sources / "fingerprint" / "inputs.json"
    inputs.parent.mkdir()
    inputs.write_bytes(
        data=_canonical_json_bytes(payload=bundle.fingerprint.payload)
    )
    paths = {
        **bundle.paths,
        "fingerprint/inputs.json": inputs,
        "config/resolved.json": config_path,
    }
    manifest = _Manifest(
        schema_version=1,
        run_id=run_id,
        files={path: _identity(path=source) for path, source in paths.items()},
    )
    manifest_path = sources / "publication" / "manifest.json"
    manifest_path.parent.mkdir()
    manifest_path.write_text(
        data=json.dumps(obj=manifest.model_dump(mode="json"), sort_keys=True),
        encoding="utf-8",
    )
    manifest_identity = _identity(path=manifest_path)
    paths["publication/manifest.json"] = manifest_path
    identities = {
        **manifest.files,
        "publication/manifest.json": manifest_identity,
    }
    client.set_tag(run_id=run_id, key="publication_state", value="publishing")
    for artifact, source in paths.items():
        identity = identities[artifact]
        if not _matches(
            client=client,
            run_id=run_id,
            artifact=artifact,
            identity=identity,
            destination=downloads,
        ):
            client.log_artifact(
                run_id=run_id,
                local_path=str(object=source),
                artifact_path=str(object=PurePosixPath(artifact).parent),
            )
    for artifact, identity in identities.items():
        if not _matches(
            client=client,
            run_id=run_id,
            artifact=artifact,
            identity=identity,
            destination=downloads,
        ):
            raise RuntimeError(
                f"Published artifact failed verification: {artifact}"
            )
        if _identity(path=paths[artifact]) != identity:
            raise RuntimeError(
                f"Staged artifact changed during publication: {artifact}"
            )
    client.set_tag(
        run_id=run_id, key="fingerprint", value=bundle.fingerprint.digest
    )
    client.set_tag(run_id=run_id, key="fingerprint_schema_version", value="2")
    client.set_tag(
        run_id=run_id,
        key="publication_manifest_sha256",
        value=manifest_identity.sha256,
    )
    client.set_tag(run_id=run_id, key="publication_state", value="verified")
    tagged = client.get_run(run_id=run_id)
    if (
        tagged.data.tags.get("fingerprint") != bundle.fingerprint.digest
        or tagged.data.tags.get("fingerprint_schema_version") != "2"
        or tagged.data.tags.get("publication_manifest_sha256")
        != manifest_identity.sha256
        or tagged.data.tags.get("publication_state") != "verified"
    ):
        raise RuntimeError("Publication tags could not be verified")
    client.set_terminated(run_id=run_id, status="FINISHED")
    if client.get_run(run_id=run_id).info.status != "FINISHED":
        raise RuntimeError("Training run status could not be verified")


def _published_bundle(
    *, client: MlflowClient, run: Run, directory: Path, temporary: Path
) -> _Bundle:
    run_id = run.info.run_id
    tags = run.data.tags
    if (
        tags.get("publication_state") != "verified"
        or tags.get("fingerprint_schema_version") != "2"
    ):
        raise ValueError("Finished run lacks verified publication tags")
    manifest_path = _download(
        client=client,
        run_id=run_id,
        artifact="publication/manifest.json",
        destination=temporary,
    )
    manifest_digest = _identity(path=manifest_path).sha256
    if tags.get("publication_manifest_sha256") != manifest_digest:
        raise ValueError("Published manifest digest does not match its tag")
    manifest = _Manifest.model_validate(obj=_read_object(path=manifest_path))
    if manifest.run_id != run_id:
        raise ValueError("Published manifest belongs to another run")
    required = {
        "config/resolved.json",
        "fingerprint/inputs.json",
        "recovery/best.json",
        "recovery/latest.json",
        "recovery/completion.json",
    }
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
        not required.issubset(manifest.files)
        or len(manifest.files) != len(required) + 2
    ):
        raise ValueError("Published manifest lacks the required artifact set")
    paths: dict[str, Path] = {}
    for artifact, identity in manifest.files.items():
        path = _download(
            client=client,
            run_id=run_id,
            artifact=artifact,
            destination=temporary,
        )
        if _identity(path=path) != identity:
            raise ValueError(
                f"Published artifact failed verification: {artifact}"
            )
        paths[artifact] = path
    payload = _read_object(path=paths["fingerprint/inputs.json"])
    digest = tags.get("fingerprint")
    if not isinstance(digest, str):
        raise ValueError("Finished run lacks fingerprint tag")
    fingerprint, config = _fingerprint(payload=payload, digest=digest)
    if paths["fingerprint/inputs.json"].read_bytes() != _canonical_json_bytes(
        payload=payload
    ):
        raise ValueError("Published fingerprint payload is not canonical")
    best = _Record.model_validate(
        obj=_read_object(path=paths["recovery/best.json"])
    )
    latest = _LatestRecord.model_validate(
        obj=_read_object(path=paths["recovery/latest.json"])
    )
    completion = _Completion.model_validate(
        obj=_read_object(path=paths["recovery/completion.json"])
    )
    best_path = _record_path(record=best, run_id=run_id, digest=digest)
    latest_path = _record_path(record=latest, run_id=run_id, digest=digest)
    if set(manifest.files) != required | {best_path, latest_path}:
        raise ValueError("Published manifest does not match recovery records")
    callback_key = EpochBoundaryCheckpoint(
        tracking_directory=directory, run_id=run_id, fingerprint=fingerprint
    ).state_key
    bundle = _validate_bundle(
        run_id=run_id,
        fingerprint=fingerprint,
        config=config,
        best=best,
        latest=latest,
        completion=completion,
        paths=paths,
        callback_key=callback_key,
    )
    _validate_run_contents(
        client=client,
        run=run,
        bundle=bundle,
        config_path=paths["config/resolved.json"],
    )
    return bundle


def _mark_failed(
    *, client: MlflowClient, run_id: str, error: BaseException
) -> None:
    try:
        run = client.get_run(run_id=run_id)
        if run.info.status == "RUNNING":
            client.set_terminated(
                run_id=run_id,
                status="KILLED"
                if isinstance(error, KeyboardInterrupt)
                else "FAILED",
            )
    except Exception as cleanup_error:
        logger.exception(
            "Could not record publication failure for run {}: {}",
            run_id,
            cleanup_error,
        )


def _publish(*, directory: Path, client: MlflowClient, run: Run) -> None:
    run_id = run.info.run_id
    if run.data.tags.get("storage_protocol") != "staged-v1":
        raise ValueError("Run does not use staged publication")
    if run.info.status not in {"RUNNING", "FAILED", "KILLED", "FINISHED"}:
        raise ValueError("Run status does not permit publication recovery")
    if run.info.status != "FINISHED" and run.data.tags.get(
        "publication_state"
    ) not in {"pending", "publishing", "verified"}:
        raise ValueError("Run lacks a valid publication state")
    workspace = _workspace(directory=directory, run_id=run_id)
    try:
        with tempfile.TemporaryDirectory(
            dir=directory, prefix=".publication-"
        ) as temporary_name:
            temporary = Path(temporary_name)
            if run.info.status == "FINISHED":
                _published_bundle(
                    client=client,
                    run=run,
                    directory=directory,
                    temporary=temporary,
                )
            else:
                bundle = _staged_bundle(
                    directory=directory, run_id=run_id, require_completion=True
                )
                _publish_files(
                    client=client,
                    run_id=run_id,
                    bundle=bundle,
                    run=run,
                    temporary=temporary,
                )
        if workspace.exists():
            shutil.rmtree(path=workspace)
            sync_directory(path=workspace.parent)
    except BaseException as error:
        _mark_failed(client=client, run_id=run_id, error=error)
        raise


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
    directory, client, run = _local_training_run(
        tracking_directory=tracking_directory, run_id=run_id
    )
    if (
        run.info.status != "FINISHED"
        or run.data.tags.get("storage_protocol") != "staged-v1"
    ):
        raise ValueError("Source must be a FINISHED staged-v1 training run")
    bundle = _published_bundle(
        client=client, run=run, directory=directory, temporary=destination
    )
    config = ExperimentConfig.model_validate_json(
        json_data=bundle.paths["config/resolved.json"].read_text(
            encoding="utf-8"
        )
    )
    return PublishedTraining(
        run_id=run_id,
        fingerprint=bundle.fingerprint.digest,
        config=config,
        best_artifact=bundle.best.checkpoint,
        best_checkpoint=bundle.paths[bundle.best.checkpoint],
        best_sha256=bundle.best.checkpoint_sha256,
        best_epoch=bundle.best.epoch,
        best_global_step=bundle.best.global_step,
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
    directory, client, run = _local_training_run(
        tracking_directory=tracking_directory, run_id=run_id
    )
    _publish(directory=directory, client=client, run=run)


def recover_publish(
    *,
    tracking_directory: Annotated[
        Path, typer.Option("--tracking-dir", help="Local tracking directory.")
    ],
    run_id: Annotated[
        str, typer.Option("--run-id", help="Training attempt identifier.")
    ],
    confirm_not_running: Annotated[
        bool,
        typer.Option(
            "--confirm-not-running",
            help="Confirm that no process is writing the attempt.",
        ),
    ],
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
