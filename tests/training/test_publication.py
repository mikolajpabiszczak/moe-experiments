import hashlib
import json
import shutil
import signal
import sqlite3
from collections.abc import Callable
from contextlib import closing
from dataclasses import dataclass
from io import StringIO
from pathlib import Path, PurePosixPath
from typing import Literal, override
from urllib.parse import unquote, urlparse

import pytest
import torch
from lightning.pytorch import (
    Callback,
    LightningModule,
    Trainer,
    seed_everything,
)
from lightning.pytorch.callbacks import LearningRateMonitor
from loguru import logger as loguru_logger
from mlflow.entities import Metric
from mlflow.tracking.client import MlflowClient

from moe_experiments.config.moe import MoEConfig
from moe_experiments.data.datamodule import CIFAR100DataModule
from moe_experiments.data.split import DataSplit
from moe_experiments.evaluation.inference import prepare_inference
from moe_experiments.training.build import build_classification_module
from moe_experiments.training.fingerprint import compute_fingerprint
from moe_experiments.training.publication import (
    publish_training,
    record_training_completion,
    recover_publish,
)
from moe_experiments.training.published import verify_published_training
from moe_experiments.training.staging import EpochBoundaryCheckpoint
from moe_experiments.training.tracking import (
    MLFlowInterruptCallback,
)
from tests.data.conftest import CifarArchive
from tests.data.conftest import cifar_archive as cifar_archive
from tests.data.test_datamodule import DatasetBoundary
from tests.data.test_datamodule import dataset_boundary as dataset_boundary
from tests.data.test_datamodule import make_module as make_module
from tests.training.conftest import device_advisories, loader_advisory
from tests.training.test_staging import FitValidation, StagingCase, make_case
from tests.training.test_tracking import (
    capture_sqlalchemy_deprecation as capture_sqlalchemy_deprecation,
)


@dataclass
class PublicationCase:
    staged: StagingCase
    trainer: Trainer
    validation: FitValidation
    client: MlflowClient
    run_id: str
    tracking_directory: Path


class StopAfterFirstEpoch(Callback):
    @override
    def on_train_epoch_end(
        self, trainer: Trainer, pl_module: LightningModule
    ) -> None:
        if trainer.current_epoch == 0:
            trainer.should_stop = True


class FailAfterFinalEpoch(Callback):
    @override
    def on_fit_end(self, trainer: Trainer, pl_module: LightningModule) -> None:
        raise RuntimeError("fit teardown failed")


class InterruptAtFitStart(Callback):
    @override
    def on_train_epoch_start(
        self, trainer: Trainer, pl_module: LightningModule
    ) -> None:
        raise KeyboardInterrupt


@pytest.fixture
def make_publication_case(
    tmp_path: Path,
    cifar_archive: CifarArchive,
    dataset_boundary: DatasetBoundary,
    make_module: Callable[..., CIFAR100DataModule],
    device: torch.device,
) -> Callable[..., PublicationCase]:
    def build(
        *,
        model: Literal["dense", "top_k", "soft"] = "dense",
        stop_early: bool = False,
        fail_at_fit_end: bool = False,
        interrupt_fit: bool = False,
        attach_interrupt_callback: bool = True,
        fail_during_prepare: bool = False,
    ) -> PublicationCase:
        case = make_case(
            tmp_path=tmp_path,
            cifar_archive=cifar_archive,
            make_module=make_module,
            device=device,
            soft=model == "soft",
        )
        tracking_directory = tmp_path / "tracking"
        run_id = case.tracking.run_id
        assert isinstance(run_id, str)
        client = MlflowClient(
            tracking_uri=f"sqlite:///{tracking_directory / 'mlflow.db'}"
        )
        if model == "top_k":
            moe = MoEConfig(
                num_experts=3,
                expert_hidden_dim=7,
                top_k=1,
                capacity_factor=0.75,
                aux_loss_weight=0.01,
            )
            model_config = case.config.model.model_copy(update={"moe": moe})
            case.config = case.config.model_copy(
                update={"model": model_config}
            )
            split = DataSplit(
                split_seed=case.config.data.split_seed,
                train_indices=list(range(6)),
                val_indices=list(range(6, 50000)),
            )
            fingerprint = compute_fingerprint(
                config=case.config,
                split=split,
                data_root=cifar_archive.root,
                repository=tmp_path / "repository",
            )
            case.boundary = EpochBoundaryCheckpoint(
                tracking_directory=tracking_directory,
                run_id=run_id,
                fingerprint=fingerprint,
            )
            seed_everything(seed=case.config.seed, workers=True)
            case.module = build_classification_module(config=case.config)
            client.log_dict(
                run_id=run_id,
                dictionary=case.config.model_dump(mode="json"),
                artifact_file="config/resolved.json",
            )
        if fail_during_prepare:
            case.data.root = tmp_path / "missing-data"
        validation = FitValidation(correct_epochs=(True, False, False))
        callbacks: list[Callback] = [validation]
        if attach_interrupt_callback:
            callbacks.append(MLFlowInterruptCallback())
        callbacks.extend(
            [
                LearningRateMonitor(logging_interval="step"),
                case.boundary,
            ]
        )
        if stop_early:
            callbacks.append(StopAfterFirstEpoch())
        if fail_at_fit_end:
            callbacks.append(FailAfterFinalEpoch())
        if interrupt_fit:
            callbacks.append(InterruptAtFitStart())
        with device_advisories(device=device), loader_advisory(stage="train"):
            trainer = Trainer(
                accelerator=case.config.runtime.device,
                devices=1,
                max_epochs=case.config.optim.epochs,
                limit_train_batches=case.config.runtime.limit_train_batches,
                limit_val_batches=case.config.runtime.limit_val_batches,
                precision=case.config.runtime.precision,
                accumulate_grad_batches=(
                    case.config.optim.accumulate_grad_batches
                ),
                gradient_clip_val=case.config.optim.gradient_clip_val,
                gradient_clip_algorithm="norm",
                num_sanity_val_steps=0,
                log_every_n_steps=case.config.runtime.log_every_n_steps,
                logger=case.tracking,
                callbacks=callbacks,
                enable_checkpointing=True,
                enable_progress_bar=False,
                enable_model_summary=False,
            )
            if fail_at_fit_end:
                with pytest.raises(RuntimeError, match="fit teardown failed"):
                    trainer.fit(model=case.module, datamodule=case.data)
            elif interrupt_fit:
                previous_handler = signal.getsignal(signalnum=signal.SIGINT)
                try:
                    with pytest.raises(SystemExit) as exit_info:
                        trainer.fit(model=case.module, datamodule=case.data)
                finally:
                    signal.signal(
                        signalnum=signal.SIGINT, handler=previous_handler
                    )
                assert exit_info.value.code == 1
            elif fail_during_prepare:
                with pytest.raises(
                    RuntimeError, match="CIFAR-100 files missing or corrupt"
                ):
                    trainer.fit(model=case.module, datamodule=case.data)
            else:
                trainer.fit(model=case.module, datamodule=case.data)
        expected_dataset_calls = [] if fail_during_prepare else [True, True]
        assert dataset_boundary.calls == expected_dataset_calls
        assert not cifar_archive.requests
        return PublicationCase(
            staged=case,
            trainer=trainer,
            validation=validation,
            client=client,
            run_id=run_id,
            tracking_directory=tracking_directory,
        )

    return build


def read_json(*, path: Path) -> dict[str, object]:
    value = json.loads(s=path.read_text(encoding="utf-8"))
    assert isinstance(value, dict)
    return value


def marker_values(*, case: PublicationCase) -> dict[str, object]:
    best = read_json(path=case.staged.workspace / "best.json")
    latest = read_json(path=case.staged.workspace / "latest.json")
    return {
        "schema_version": 1,
        "run_id": case.run_id,
        "fingerprint": best["fingerprint"],
        "epochs": case.staged.config.optim.epochs,
        "best_epoch": best["epoch"],
        "best_checkpoint_sha256": best["checkpoint_sha256"],
        "latest_checkpoint_sha256": latest["checkpoint_sha256"],
    }


def write_marker(*, case: PublicationCase) -> None:
    (case.staged.workspace / "completion.json").write_text(
        data=json.dumps(obj=marker_values(case=case)), encoding="utf-8"
    )


def downloaded(*, case: PublicationCase, artifact: str, root: Path) -> bytes:
    root.mkdir(exist_ok=True)
    path = case.client.download_artifacts(
        run_id=case.run_id, path=artifact, dst_path=str(object=root)
    )
    return Path(path).read_bytes()


def staged_bytes(*, case: PublicationCase) -> dict[str, bytes]:
    workspace = case.staged.workspace
    best = read_json(path=workspace / "best.json")
    latest = read_json(path=workspace / "latest.json")
    best_path = best["checkpoint"]
    latest_path = latest["checkpoint"]
    assert isinstance(best_path, str)
    assert isinstance(latest_path, str)
    fingerprint = read_json(path=workspace / "fingerprint.json")
    payload = fingerprint["payload"]
    encoded = json.dumps(
        obj=payload,
        sort_keys=True,
        separators=(",", ":"),
        ensure_ascii=False,
        allow_nan=False,
    ).encode(encoding="utf-8")
    return {
        best_path: (workspace / best_path).read_bytes(),
        latest_path: (workspace / latest_path).read_bytes(),
        "recovery/best.json": (workspace / "best.json").read_bytes(),
        "recovery/latest.json": (workspace / "latest.json").read_bytes(),
        "recovery/completion.json": (
            workspace / "completion.json"
        ).read_bytes(),
        "fingerprint/inputs.json": encoded,
    }


def test_fit_success_does_not_finish_run_before_publication(
    make_publication_case: Callable[..., PublicationCase],
) -> None:
    # Regression: finalization must not certify unpublished artifacts.
    case = make_publication_case()
    run = case.client.get_run(run_id=case.run_id)
    assert run.info.status == "RUNNING"
    assert run.data.tags["storage_protocol"] == "staged-v1"
    assert run.data.tags["publication_state"] == "pending"
    assert not (case.staged.workspace / "completion.json").exists()


def test_completion_marker_binds_committed_best_and_latest(
    make_publication_case: Callable[..., PublicationCase],
) -> None:
    # Regression: epoch files alone do not prove fit returned successfully.
    case = make_publication_case()
    expected = marker_values(case=case)
    record_training_completion(
        trainer=case.trainer,
        tracking_directory=case.tracking_directory,
        run_id=case.run_id,
    )
    marker = case.staged.workspace / "completion.json"
    assert marker.is_file()
    assert read_json(path=marker) == expected
    assert expected["best_epoch"] == 0
    before = marker.read_bytes()
    with pytest.raises((FileExistsError, ValueError)):
        record_training_completion(
            trainer=case.trainer,
            tracking_directory=case.tracking_directory,
            run_id=case.run_id,
        )
    assert marker.read_bytes() == before


@pytest.mark.parametrize(argnames="failure", argvalues=["early", "teardown"])
def test_completion_rejects_unsuccessful_or_incomplete_fit(
    make_publication_case: Callable[..., PublicationCase], failure: str
) -> None:
    # Regression: even the final staged epoch cannot certify a failed teardown.
    case = make_publication_case(
        stop_early=failure == "early", fail_at_fit_end=failure == "teardown"
    )
    assert (case.staged.workspace / "latest.json").is_file()
    with pytest.raises((ValueError, RuntimeError)):
        record_training_completion(
            trainer=case.trainer,
            tracking_directory=case.tracking_directory,
            run_id=case.run_id,
        )
    assert not (case.staged.workspace / "completion.json").exists()


def test_fit_interruption_is_killed_without_optional_callback(
    make_publication_case: Callable[..., PublicationCase],
) -> None:
    # Regression: deferred logging must not depend on an optional callback.
    case = make_publication_case(
        interrupt_fit=True, attach_interrupt_callback=False
    )
    run = case.client.get_run(run_id=case.run_id)
    assert run.info.status == "KILLED"
    assert case.staged.workspace.exists()
    assert not (case.staged.workspace / "completion.json").exists()


def test_early_fit_failure_terminates_uninitialized_deferred_run(
    make_publication_case: Callable[..., PublicationCase],
) -> None:
    # Regression: Lightning may finalize before initializing its MLflow logger.
    case = make_publication_case(fail_during_prepare=True)
    run = case.client.get_run(run_id=case.run_id)
    assert run.info.status == "FAILED"


def test_fit_error_survives_failed_termination(
    tmp_path: Path,
    cifar_archive: CifarArchive,
    dataset_boundary: DatasetBoundary,
    make_module: Callable[..., CIFAR100DataModule],
    device: torch.device,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # Regression: Lightning finalizes loggers before reraising a fit error.
    case = make_case(
        tmp_path=tmp_path,
        cifar_archive=cifar_archive,
        make_module=make_module,
        device=device,
        soft=False,
    )
    target_run_id = case.tracking.run_id
    assert isinstance(target_run_id, str)
    fit_error = RuntimeError("fit start failed")

    class FailAtFitStart(Callback):
        @override
        def on_fit_start(
            self, trainer: Trainer, pl_module: LightningModule
        ) -> None:
            raise fit_error

    original = MlflowClient.set_terminated

    def fail_termination(
        self: MlflowClient,
        run_id: str,
        status: str | None = None,
        end_time: int | None = None,
    ) -> None:
        if run_id == target_run_id and status == "FAILED":
            raise RuntimeError("termination unavailable")
        original(self, run_id=run_id, status=status, end_time=end_time)

    monkeypatch.setattr(
        target=MlflowClient, name="set_terminated", value=fail_termination
    )
    output = StringIO()
    handler = loguru_logger.add(sink=output, format="{level} {message}")
    try:
        with device_advisories(device=device), loader_advisory(stage="train"):
            trainer = Trainer(
                accelerator=device.type,
                devices=1,
                max_epochs=case.config.optim.epochs,
                log_every_n_steps=case.config.runtime.log_every_n_steps,
                logger=case.tracking,
                callbacks=[FailAtFitStart()],
                enable_checkpointing=False,
                enable_progress_bar=False,
                enable_model_summary=False,
            )
            with pytest.raises(expected_exception=RuntimeError) as caught:
                trainer.fit(model=case.module, datamodule=case.data)
    finally:
        loguru_logger.remove(handler_id=handler)

    assert caught.value is fit_error
    assert target_run_id in output.getvalue()
    assert "termination unavailable" in output.getvalue()


def test_publication_verifies_artifacts_before_success_and_cleans_staging(
    tmp_path: Path, make_publication_case: Callable[..., PublicationCase]
) -> None:
    # Regression: a successful status must certify both checkpoint roles.
    case = make_publication_case()
    write_marker(case=case)
    expected = staged_bytes(case=case)
    config = downloaded(
        case=case, artifact="config/resolved.json", root=tmp_path / "before"
    )
    expected["config/resolved.json"] = config
    fingerprint = case.staged.boundary.fingerprint.digest
    publish_training(
        tracking_directory=case.tracking_directory, run_id=case.run_id
    )
    run = case.client.get_run(run_id=case.run_id)
    assert run.info.status == "FINISHED"
    assert run.data.tags["publication_state"] == "verified"
    assert run.data.tags["fingerprint"] == fingerprint
    assert run.data.tags["fingerprint_schema_version"] == "2"
    assert not case.staged.workspace.exists()
    destination = tmp_path / "after"
    for path, contents in expected.items():
        assert (
            downloaded(case=case, artifact=path, root=destination) == contents
        )
    manifest_bytes = downloaded(
        case=case, artifact="publication/manifest.json", root=destination
    )
    manifest = json.loads(s=manifest_bytes)
    assert manifest["schema_version"] == 1
    assert manifest["run_id"] == case.run_id
    assert manifest["files"] == {
        path: {
            "sha256": hashlib.sha256(contents).hexdigest(),
            "bytes": len(contents),
        }
        for path, contents in expected.items()
    }
    assert (
        run.data.tags["publication_manifest_sha256"]
        == hashlib.sha256(manifest_bytes).hexdigest()
    )
    history = case.client.get_metric_history(
        run_id=case.run_id, key="val_accuracy"
    )
    assert [metric.value for metric in history] == pytest.approx(
        expected=case.validation.expected_accuracies
    )


@pytest.mark.parametrize(
    argnames="corruption",
    argvalues=[
        "missing_marker",
        "best_owner",
        "bound_best",
        "checkpoint",
        "history",
        "fingerprint",
        "unsafe_path",
    ],
)
def test_publication_rejects_invalid_completion_evidence(
    make_publication_case: Callable[..., PublicationCase], corruption: str
) -> None:
    # Regression: inconsistent staged data must never become success.
    case = make_publication_case()
    workspace = case.staged.workspace
    write_marker(case=case)
    best_path = workspace / "best.json"
    latest_path = workspace / "latest.json"
    if corruption == "missing_marker":
        (workspace / "completion.json").unlink()
    elif corruption == "best_owner":
        best = read_json(path=best_path)
        best["run_id"] = "another-run"
        best_path.write_text(data=json.dumps(obj=best), encoding="utf-8")
    elif corruption == "bound_best":
        latest = read_json(path=latest_path)
        best = latest["best"]
        assert isinstance(best, dict)
        best["epoch"] = 1
        latest_path.write_text(data=json.dumps(obj=latest), encoding="utf-8")
    elif corruption == "checkpoint":
        latest = read_json(path=latest_path)
        checkpoint = latest["checkpoint"]
        assert isinstance(checkpoint, str)
        (workspace / checkpoint).write_bytes(data=b"corrupted checkpoint")
    elif corruption == "history":
        latest = read_json(path=latest_path)
        checkpoint = latest["checkpoint"]
        assert isinstance(checkpoint, str)
        path = workspace / checkpoint
        saved = torch.load(f=path, map_location="cpu", weights_only=True)
        history = saved["callbacks"][case.staged.boundary.state_key]["history"]
        history[1]["epoch"] = 0
        torch.save(obj=saved, f=path)
        contents = path.read_bytes()
        latest["checkpoint_sha256"] = hashlib.sha256(contents).hexdigest()
        latest["checkpoint_bytes"] = len(contents)
        latest_path.write_text(data=json.dumps(obj=latest), encoding="utf-8")
        marker = marker_values(case=case)
        (workspace / "completion.json").write_text(
            data=json.dumps(obj=marker), encoding="utf-8"
        )
    elif corruption == "fingerprint":
        path = workspace / "fingerprint.json"
        fingerprint = read_json(path=path)
        payload = fingerprint["payload"]
        assert isinstance(payload, dict)
        payload["code"] = "b" * 40
        path.write_text(data=json.dumps(obj=fingerprint), encoding="utf-8")
    else:
        latest = read_json(path=latest_path)
        latest["checkpoint"] = "../outside.ckpt"
        latest_path.write_text(data=json.dumps(obj=latest), encoding="utf-8")
    with pytest.raises((ValueError, OSError, RuntimeError)):
        publish_training(
            tracking_directory=case.tracking_directory, run_id=case.run_id
        )
    assert workspace.exists()
    assert case.client.get_run(run_id=case.run_id).info.status != "FINISHED"


@pytest.mark.parametrize(
    argnames=("model", "missing_metric"),
    argvalues=[
        ("dense", "train_loss"),
        ("top_k", "val_moe_layer_0_expert_fraction_expert_0"),
        ("soft", "train_moe_layer_0_mean_active_experts"),
    ],
)
def test_publication_rejects_missing_required_metric_history(
    make_publication_case: Callable[..., PublicationCase],
    model: str,
    missing_metric: str,
) -> None:
    # Regression: checkpoints cannot replace missing metric history.
    case = make_publication_case(model=model)
    write_marker(case=case)
    with (
        closing(
            sqlite3.connect(database=case.tracking_directory / "mlflow.db")
        ) as database,
        database,
    ):
        removed = database.execute(
            "DELETE FROM metrics WHERE run_uuid = ? AND key = ?",
            (case.run_id, missing_metric),
        ).rowcount
    assert removed > 0
    with pytest.raises((ValueError, RuntimeError)):
        publish_training(
            tracking_directory=case.tracking_directory, run_id=case.run_id
        )
    assert case.staged.workspace.exists()
    assert case.client.get_run(run_id=case.run_id).info.status != "FINISHED"


@pytest.mark.parametrize(
    argnames="history_corruption", argvalues=["misaligned", "duplicate"]
)
def test_publication_rejects_misaligned_or_duplicate_metric_steps(
    make_publication_case: Callable[..., PublicationCase],
    history_corruption: str,
) -> None:
    # Regression: complete metric counts do not prove aligned epoch history.
    case = make_publication_case()
    write_marker(case=case)
    history = case.client.get_metric_history(
        run_id=case.run_id, key="val_accuracy"
    )
    assert len(history) == case.staged.config.optim.epochs
    invalid_step = (
        history[0].step
        if history_corruption == "duplicate"
        else max(metric.step for metric in history) + 1
    )
    with (
        closing(
            sqlite3.connect(database=case.tracking_directory / "mlflow.db")
        ) as database,
        database,
    ):
        changed = database.execute(
            "UPDATE metrics SET step = ? "
            "WHERE run_uuid = ? AND key = ? AND step = ?",
            (invalid_step, case.run_id, "val_accuracy", history[1].step),
        ).rowcount
    assert changed == 1

    with pytest.raises(ValueError, match="metric history"):
        publish_training(
            tracking_directory=case.tracking_directory, run_id=case.run_id
        )

    assert case.staged.workspace.exists()
    assert case.client.get_run(run_id=case.run_id).info.status != "FINISHED"


def test_partial_upload_recovers_without_retraining(
    tmp_path: Path,
    make_publication_case: Callable[..., PublicationCase],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # Regression: an upload failure must leave the completed fit recoverable.
    case = make_publication_case()
    write_marker(case=case)
    expected = staged_bytes(case=case)
    original = MlflowClient.log_artifact

    def fail_latest(
        self: MlflowClient,
        run_id: str,
        local_path: str,
        artifact_path: str | None = None,
    ) -> None:
        if artifact_path == "checkpoints" and Path(local_path).name.startswith(
            "latest-"
        ):
            raise OSError("injected upload failure")
        original(
            self,
            run_id=run_id,
            local_path=local_path,
            artifact_path=artifact_path,
        )

    with monkeypatch.context() as patch:
        patch.setattr(
            target=MlflowClient, name="log_artifact", value=fail_latest
        )
        with pytest.raises(OSError, match="injected upload failure"):
            publish_training(
                tracking_directory=case.tracking_directory, run_id=case.run_id
            )
    assert case.staged.workspace.exists()
    assert staged_bytes(case=case) == expected
    assert case.client.get_run(run_id=case.run_id).info.status == "FAILED"
    steps = case.trainer.global_step
    recover_publish(
        tracking_directory=case.tracking_directory,
        run_id=case.run_id,
        confirm_not_running=True,
    )
    assert case.trainer.global_step == steps
    assert case.client.get_run(run_id=case.run_id).info.status == "FINISHED"
    assert not case.staged.workspace.exists()
    for path, contents in expected.items():
        assert (
            downloaded(case=case, artifact=path, root=tmp_path / "recovered")
            == contents
        )


@pytest.mark.parametrize(
    argnames="stored_bytes",
    argvalues=[b"mismatched stored checkpoint", b""],
    ids=["non-empty", "empty"],
)
def test_unfinished_recovery_replaces_mismatched_stored_artifact(
    tmp_path: Path,
    make_publication_case: Callable[..., PublicationCase],
    stored_bytes: bytes,
) -> None:
    # Regression: an empty stored file used to raise before repair.
    case = make_publication_case()
    write_marker(case=case)
    latest = read_json(path=case.staged.workspace / "latest.json")
    artifact = latest["checkpoint"]
    assert isinstance(artifact, str)
    expected = (case.staged.workspace / artifact).read_bytes()
    required_path = PurePosixPath(artifact)
    wrong = tmp_path / required_path.name
    wrong.write_bytes(data=stored_bytes)
    case.client.log_artifact(
        run_id=case.run_id,
        local_path=str(object=wrong),
        artifact_path=str(object=required_path.parent),
    )
    case.client.set_terminated(run_id=case.run_id, status="FAILED")
    assert (
        downloaded(case=case, artifact=artifact, root=tmp_path / "before")
        == stored_bytes
    )

    recover_publish(
        tracking_directory=case.tracking_directory,
        run_id=case.run_id,
        confirm_not_running=True,
    )

    assert (
        downloaded(case=case, artifact=artifact, root=tmp_path / "recovered")
        == expected
    )
    assert case.client.get_run(run_id=case.run_id).info.status == "FINISHED"
    assert not case.staged.workspace.exists()


@pytest.mark.parametrize(
    argnames="readback_bytes",
    argvalues=[b"corrupted readback", b""],
    ids=["non-empty", "empty"],
)
def test_corrupt_readback_fails_before_success_and_recovers(
    tmp_path: Path,
    make_publication_case: Callable[..., PublicationCase],
    monkeypatch: pytest.MonkeyPatch,
    readback_bytes: bytes,
) -> None:
    # Regression: empty readback must fail verification, not schema validation.
    case = make_publication_case()
    write_marker(case=case)
    expected = staged_bytes(case=case)
    latest = read_json(path=case.staged.workspace / "latest.json")
    latest_path = latest["checkpoint"]
    assert isinstance(latest_path, str)
    original = MlflowClient.download_artifacts

    def corrupt_readback(
        self: MlflowClient,
        run_id: str,
        path: str,
        dst_path: str | None = None,
    ) -> str:
        result = original(self, run_id=run_id, path=path, dst_path=dst_path)
        if path == latest_path:
            Path(result).write_bytes(data=readback_bytes)
        return result

    with monkeypatch.context() as patch:
        patch.setattr(
            target=MlflowClient,
            name="download_artifacts",
            value=corrupt_readback,
        )
        with pytest.raises(
            RuntimeError, match="Published artifact failed verification"
        ):
            publish_training(
                tracking_directory=case.tracking_directory, run_id=case.run_id
            )
    assert case.staged.workspace.exists()
    assert staged_bytes(case=case) == expected
    assert case.client.get_run(run_id=case.run_id).info.status != "FINISHED"
    recover_publish(
        tracking_directory=case.tracking_directory,
        run_id=case.run_id,
        confirm_not_running=True,
    )
    assert (
        downloaded(
            case=case, artifact=latest_path, root=tmp_path / "recovered"
        )
        == expected[latest_path]
    )


def test_verified_tag_alone_does_not_authorize_recovery(
    make_publication_case: Callable[..., PublicationCase],
) -> None:
    # Regression: the verified tag is not successful status or proof by itself.
    case = make_publication_case()
    write_marker(case=case)
    latest = read_json(path=case.staged.workspace / "latest.json")
    checkpoint = latest["checkpoint"]
    assert isinstance(checkpoint, str)
    (case.staged.workspace / checkpoint).write_bytes(data=b"corrupted")
    case.client.set_tag(
        run_id=case.run_id, key="publication_state", value="verified"
    )
    case.client.set_terminated(run_id=case.run_id, status="FAILED")
    with pytest.raises((ValueError, RuntimeError, OSError)):
        recover_publish(
            tracking_directory=case.tracking_directory,
            run_id=case.run_id,
            confirm_not_running=True,
        )
    assert case.staged.workspace.exists()
    assert case.client.get_run(run_id=case.run_id).info.status == "FAILED"


def test_ambiguous_finish_is_not_downgraded(
    make_publication_case: Callable[..., PublicationCase],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # Regression: a successful status write can report failure to its caller.
    case = make_publication_case()
    write_marker(case=case)
    original = MlflowClient.set_terminated

    def lost_reply(
        self: MlflowClient,
        run_id: str,
        status: str | None = None,
        end_time: int | None = None,
    ) -> None:
        original(self, run_id=run_id, status=status, end_time=end_time)
        if status == "FINISHED":
            raise OSError("injected lost reply")

    with monkeypatch.context() as patch:
        patch.setattr(
            target=MlflowClient, name="set_terminated", value=lost_reply
        )
        with pytest.raises(OSError, match="injected lost reply"):
            publish_training(
                tracking_directory=case.tracking_directory, run_id=case.run_id
            )
    assert case.client.get_run(run_id=case.run_id).info.status == "FINISHED"
    assert case.staged.workspace.exists()
    recover_publish(
        tracking_directory=case.tracking_directory,
        run_id=case.run_id,
        confirm_not_running=True,
    )
    assert not case.staged.workspace.exists()
    assert case.client.get_run(run_id=case.run_id).info.status == "FINISHED"


def test_finished_cleanup_recovery_does_not_require_staging_marker(
    make_publication_case: Callable[..., PublicationCase],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # Regression: interrupted cleanup may already have removed completion.json.
    case = make_publication_case()
    write_marker(case=case)
    original = shutil.rmtree

    def fail_cleanup(
        path: str | Path,
        ignore_errors: bool = False,
        *,
        onexc: Callable[..., object] | None = None,
        dir_fd: int | None = None,
    ) -> None:
        if Path(path) == case.staged.workspace:
            (case.staged.workspace / "completion.json").unlink()
            raise OSError("injected cleanup failure")
        original(path, ignore_errors=ignore_errors, onexc=onexc, dir_fd=dir_fd)

    with monkeypatch.context() as patch:
        patch.setattr(target=shutil, name="rmtree", value=fail_cleanup)
        with pytest.raises(OSError, match="injected cleanup failure"):
            publish_training(
                tracking_directory=case.tracking_directory, run_id=case.run_id
            )
    assert case.client.get_run(run_id=case.run_id).info.status == "FINISHED"
    assert not (case.staged.workspace / "completion.json").exists()
    recover_publish(
        tracking_directory=case.tracking_directory,
        run_id=case.run_id,
        confirm_not_running=True,
    )
    assert not case.staged.workspace.exists()
    recover_publish(
        tracking_directory=case.tracking_directory,
        run_id=case.run_id,
        confirm_not_running=True,
    )
    assert case.client.get_run(run_id=case.run_id).info.status == "FINISHED"


def test_downstream_verification_reads_best_once_without_latest_or_metrics(
    tmp_path: Path,
    make_publication_case: Callable[..., PublicationCase],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # Regression: read-only consumers reloaded Latest and all metric histories.
    case = make_publication_case()
    write_marker(case=case)
    publish_training(
        tracking_directory=case.tracking_directory, run_id=case.run_id
    )
    best = (
        read_json(path=case.staged.workspace / "best.json")
        if (case.staged.workspace.exists())
        else None
    )
    assert best is None
    record = json.loads(
        s=downloaded(
            case=case,
            artifact="recovery/best.json",
            root=tmp_path / "record",
        )
    )
    latest = json.loads(
        s=downloaded(
            case=case,
            artifact="recovery/latest.json",
            root=tmp_path / "latest-record",
        )
    )
    downloads: list[str] = []
    loads: list[Path] = []
    metric_queries: list[str] = []
    original_download = MlflowClient.download_artifacts
    original_load = torch.load
    original_history = MlflowClient.get_metric_history

    def observe_download(
        self: MlflowClient,
        run_id: str,
        path: str,
        dst_path: str | None = None,
    ) -> str:
        downloads.append(path)
        return original_download(
            self, run_id=run_id, path=path, dst_path=dst_path
        )

    def observe_load(
        *, f: Path, map_location: str, weights_only: bool
    ) -> object:
        loads.append(f)
        return original_load(
            f=f, map_location=map_location, weights_only=weights_only
        )

    def observe_history(
        self: MlflowClient, run_id: str, key: str
    ) -> list[Metric]:
        metric_queries.append(key)
        return original_history(self, run_id=run_id, key=key)

    destination = tmp_path / "downstream"
    destination.mkdir()
    with monkeypatch.context() as patch:
        patch.setattr(
            target=MlflowClient,
            name="download_artifacts",
            value=observe_download,
        )
        patch.setattr(target=torch, name="load", value=observe_load)
        patch.setattr(
            target=MlflowClient,
            name="get_metric_history",
            value=observe_history,
        )
        published = verify_published_training(
            tracking_directory=case.tracking_directory,
            run_id=case.run_id,
            destination=destination,
        )
        module, _ = prepare_inference(
            published=published, root=case.staged.data.root
        )

    assert published.best_artifact == record["checkpoint"]
    for name, expected in module.state_dict().items():
        torch.testing.assert_close(
            actual=expected,
            expected=published.state_dict[name],
            rtol=0.0,
            atol=0.0,
        )
    assert latest["checkpoint"] not in downloads
    assert "recovery/latest.json" not in downloads
    assert metric_queries == []
    assert len(loads) == 1
    assert loads[0] == published.best_checkpoint


@pytest.mark.parametrize(
    argnames="defect",
    argvalues=[
        "manifest-tag",
        "manifest-bytes",
        "config-bytes",
        "missing-tag",
        "missing-state-tag",
        "single-checkpoint",
        "best-checkpoint",
    ],
)
def test_downstream_verification_rejects_tampered_or_missing_evidence(
    tmp_path: Path,
    make_publication_case: Callable[..., PublicationCase],
    defect: str,
) -> None:
    # Regression: optimization must not turn evidence defects into success.
    case = make_publication_case()
    write_marker(case=case)
    publish_training(
        tracking_directory=case.tracking_directory, run_id=case.run_id
    )
    record = json.loads(
        s=downloaded(
            case=case,
            artifact="recovery/best.json",
            root=tmp_path / "record",
        )
    )
    run = case.client.get_run(run_id=case.run_id)
    root = Path(unquote(string=urlparse(url=run.info.artifact_uri).path))
    if defect == "manifest-tag":
        case.client.set_tag(
            run_id=case.run_id,
            key="publication_manifest_sha256",
            value="0" * 64,
        )
    elif defect == "manifest-bytes":
        (root / "publication" / "manifest.json").write_bytes(
            data=b"corrupted manifest"
        )
    elif defect == "config-bytes":
        (root / "config" / "resolved.json").write_bytes(
            data=b"corrupted configuration"
        )
    elif defect == "missing-tag":
        case.client.delete_tag(
            run_id=case.run_id, key="publication_manifest_sha256"
        )
    elif defect == "missing-state-tag":
        case.client.delete_tag(run_id=case.run_id, key="publication_state")
    elif defect == "single-checkpoint":
        manifest_path = root / "publication" / "manifest.json"
        manifest = json.loads(s=manifest_path.read_text(encoding="utf-8"))
        latest = (
            read_json(path=case.staged.workspace / "latest.json")
            if (case.staged.workspace.exists())
            else json.loads(
                s=downloaded(
                    case=case,
                    artifact="recovery/latest.json",
                    root=tmp_path / "latest-record",
                )
            )
        )
        extra_identity = manifest["files"].pop(latest["checkpoint"])
        manifest["files"]["config/extra.json"] = extra_identity
        encoded = json.dumps(obj=manifest, sort_keys=True).encode()
        manifest_path.write_bytes(data=encoded)
        case.client.set_tag(
            run_id=case.run_id,
            key="publication_manifest_sha256",
            value=hashlib.sha256(encoded).hexdigest(),
        )
    else:
        checkpoint = root / record["checkpoint"]
        checkpoint.write_bytes(data=b"corrupted checkpoint")
    destination = tmp_path / "downstream"
    destination.mkdir()

    expected = (
        pytest.raises(
            ValueError,
            match="Published manifest does not match recovery records",
        )
        if defect == "single-checkpoint"
        else pytest.raises((ValueError, RuntimeError, OSError))
    )
    with expected:
        verify_published_training(
            tracking_directory=case.tracking_directory,
            run_id=case.run_id,
            destination=destination,
        )


def test_recovery_requires_owner_confirmation_and_completion_marker(
    make_publication_case: Callable[..., PublicationCase],
) -> None:
    # Regression: recovery must not assume a process is gone or invent success.
    case = make_publication_case()
    with pytest.raises(ValueError, match="confirm"):
        recover_publish(
            tracking_directory=case.tracking_directory,
            run_id=case.run_id,
            confirm_not_running=False,
        )
    with pytest.raises((ValueError, OSError)):
        recover_publish(
            tracking_directory=case.tracking_directory,
            run_id=case.run_id,
            confirm_not_running=True,
        )
    assert case.staged.workspace.exists()
    assert not (case.staged.workspace / "completion.json").exists()


def test_publication_interrupt_marks_killed_and_can_be_recovered(
    make_publication_case: Callable[..., PublicationCase],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # Regression: a post-fit interruption is not observed by Lightning's hook.
    case = make_publication_case()
    write_marker(case=case)

    def interrupt_upload(
        self: MlflowClient,
        run_id: str,
        local_path: str,
        artifact_path: str | None = None,
    ) -> None:
        raise KeyboardInterrupt

    with monkeypatch.context() as patch:
        patch.setattr(
            target=MlflowClient, name="log_artifact", value=interrupt_upload
        )
        with pytest.raises(KeyboardInterrupt):
            publish_training(
                tracking_directory=case.tracking_directory, run_id=case.run_id
            )
    assert case.client.get_run(run_id=case.run_id).info.status == "KILLED"
    assert case.staged.workspace.exists()
    recover_publish(
        tracking_directory=case.tracking_directory,
        run_id=case.run_id,
        confirm_not_running=True,
    )
    assert case.client.get_run(run_id=case.run_id).info.status == "FINISHED"


def test_finished_recovery_rejects_corrupted_published_checkpoint(
    make_publication_case: Callable[..., PublicationCase],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # Regression: recovery must not overwrite artifacts of a finished run.
    case = make_publication_case()
    write_marker(case=case)
    best = read_json(path=case.staged.workspace / "best.json")
    artifact = best["checkpoint"]
    assert isinstance(artifact, str)
    original = shutil.rmtree

    def fail_cleanup(
        path: str | Path,
        ignore_errors: bool = False,
        *,
        onexc: Callable[..., object] | None = None,
        dir_fd: int | None = None,
    ) -> None:
        if Path(path) == case.staged.workspace:
            raise OSError("injected cleanup failure")
        original(path, ignore_errors=ignore_errors, onexc=onexc, dir_fd=dir_fd)

    with monkeypatch.context() as patch:
        patch.setattr(target=shutil, name="rmtree", value=fail_cleanup)
        with pytest.raises(OSError, match="injected cleanup failure"):
            publish_training(
                tracking_directory=case.tracking_directory, run_id=case.run_id
            )
    run = case.client.get_run(run_id=case.run_id)
    assert run.info.status == "FINISHED"
    assert case.staged.workspace.is_dir()
    assert artifact in {
        item.path
        for item in case.client.list_artifacts(
            run_id=case.run_id, path="checkpoints"
        )
    }
    uri = urlparse(url=run.info.artifact_uri)
    assert uri.scheme == "file"
    assert uri.netloc in ("", "localhost")
    root = Path(unquote(string=uri.path)).resolve()
    assert root.is_relative_to(
        other=(case.tracking_directory / "artifacts").resolve()
    )
    relative = PurePosixPath(artifact)
    assert not relative.is_absolute()
    assert len(relative.parts) == 2
    assert relative.parts[0] == "checkpoints"
    assert ".." not in relative.parts
    published = root / relative
    assert not published.is_symlink()
    assert published.is_file()
    published = published.resolve()
    assert published.is_relative_to(other=root)
    published.write_bytes(data=b"corrupted published checkpoint")
    with pytest.raises((ValueError, RuntimeError, OSError)):
        recover_publish(
            tracking_directory=case.tracking_directory,
            run_id=case.run_id,
            confirm_not_running=True,
        )
    assert published.read_bytes() == b"corrupted published checkpoint"
    assert case.staged.workspace.is_dir()
    assert case.client.get_run(run_id=case.run_id).info.status == "FINISHED"


def test_recovery_rejects_finished_run_without_verified_tag(
    make_publication_case: Callable[..., PublicationCase],
) -> None:
    # Regression: a prematurely finished run must not gain invented success.
    case = make_publication_case()
    write_marker(case=case)
    case.client.set_terminated(run_id=case.run_id, status="FINISHED")
    with pytest.raises((ValueError, RuntimeError)):
        recover_publish(
            tracking_directory=case.tracking_directory,
            run_id=case.run_id,
            confirm_not_running=True,
        )
    assert case.staged.workspace.exists()
    assert case.client.get_run(run_id=case.run_id).info.status == "FINISHED"


def test_recovery_rejects_evaluation_run(
    make_publication_case: Callable[..., PublicationCase],
) -> None:
    # Regression: an evaluation child is never a training publication source.
    case = make_publication_case()
    write_marker(case=case)
    case.client.set_tag(
        run_id=case.run_id, key="source_run_id", value="training-source"
    )
    with pytest.raises((ValueError, RuntimeError)):
        recover_publish(
            tracking_directory=case.tracking_directory,
            run_id=case.run_id,
            confirm_not_running=True,
        )
    assert case.staged.workspace.exists()
