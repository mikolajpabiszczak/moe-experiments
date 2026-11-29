import hashlib
import json
import random
import shutil
import sys
from collections import Counter
from collections.abc import Callable
from dataclasses import dataclass
from inspect import unwrap
from pathlib import Path
from types import FrameType
from typing import override

import pytest
import torch
from lightning.pytorch import (
    Callback,
    LightningModule,
    Trainer,
    seed_everything,
)
from lightning.pytorch.callbacks import Checkpoint
from mlflow.tracking.client import MlflowClient

from moe_experiments.config.data import DataConfig
from moe_experiments.config.experiment import ExperimentConfig
from moe_experiments.data.datamodule import CIFAR100DataModule
from moe_experiments.data.split import DataSplit
from moe_experiments.training._artifact_files import measure_file
from moe_experiments.training._durable_files import sync_directory, sync_file
from moe_experiments.training.build import build_classification_module
from moe_experiments.training.fingerprint import compute_fingerprint
from moe_experiments.training.module import ClassificationModule
from moe_experiments.training.staging import EpochBoundaryCheckpoint
from moe_experiments.training.tracking import (
    DeferredPublicationMLFlowLogger,
    create_deferred_training_run,
    prepare_training_store,
)
from tests.data.conftest import CifarArchive
from tests.data.conftest import cifar_archive as cifar_archive
from tests.data.test_datamodule import DatasetBoundary
from tests.data.test_datamodule import dataset_boundary as dataset_boundary
from tests.data.test_datamodule import make_module as make_module
from tests.training.conftest import device_advisories, loader_advisory
from tests.training.test_entrypoint import (
    ControlledValidation,
    EpochReference,
    assert_selected_state,
)
from tests.training.test_fingerprint import create_git_repository
from tests.training.test_tracking import (
    capture_sqlalchemy_deprecation as capture_sqlalchemy_deprecation,
)


class FitValidation(ControlledValidation):
    @override
    def on_validation_epoch_start(
        self, trainer: Trainer, pl_module: LightningModule
    ) -> None:
        if not trainer.sanity_checking:
            super().on_validation_epoch_start(
                trainer=trainer, pl_module=pl_module
            )


class FitReference(EpochReference):
    @override
    def on_validation_end(
        self, trainer: Trainer, pl_module: LightningModule
    ) -> None:
        if not trainer.sanity_checking:
            super().on_validation_end(trainer=trainer, pl_module=pl_module)


class FingerprintReference(Callback):
    def __init__(self, *, workspace: Path) -> None:
        self.workspace = workspace
        self.value: dict[str, object] | None = None

    @override
    def on_train_start(
        self, trainer: Trainer, pl_module: LightningModule
    ) -> None:
        path = self.workspace / "fingerprint.json"
        if path.is_file():
            self.value = read_record(path=path)


@dataclass
class RandomState:
    python: object
    torch_cpu: torch.Tensor
    accelerator: torch.Tensor | None


class RandomReference(Checkpoint):
    def __init__(self) -> None:
        self.states: list[RandomState] = []

    @override
    def on_train_epoch_end(
        self, trainer: Trainer, pl_module: LightningModule
    ) -> None:
        accelerator = None
        if pl_module.device.type == "mps":
            accelerator = torch.mps.get_rng_state()
        elif pl_module.device.type == "cuda":
            accelerator = torch.cuda.get_rng_state(device=pl_module.device)
        self.states.append(
            RandomState(
                python=random.getstate(),
                torch_cpu=torch.get_rng_state(),
                accelerator=accelerator,
            )
        )


@dataclass
class StagingCase:
    config: ExperimentConfig
    data: CIFAR100DataModule
    module: ClassificationModule
    tracking: DeferredPublicationMLFlowLogger
    boundary: EpochBoundaryCheckpoint
    workspace: Path
    device: torch.device


def make_case(
    *,
    tmp_path: Path,
    cifar_archive: CifarArchive,
    make_module: Callable[..., CIFAR100DataModule],
    device: torch.device,
    soft: bool,
) -> StagingCase:
    shutil.copytree(
        src=cifar_archive.source / "cifar-100-python",
        dst=cifar_archive.root / "cifar-100-python",
    )
    repository = create_git_repository(
        repository=tmp_path / "repository", files={"README.md": "test\n"}
    )
    data = DataConfig(train_size=6, val_size=49994, batch_size=2)
    model: dict[str, object] = {
        "patch_size": 16,
        "d_model": 8,
        "num_layers": 1,
        "num_heads": 2,
        "ffn_hidden_dim": 16,
    }
    if soft:
        model["moe"] = {
            "num_experts": 3,
            "expert_hidden_dim": 7,
            "top_k": 1,
            "capacity_factor": 0.75,
            "aux_loss_weight": 0.0,
            "routing_mode": "soft_moe",
            "k_target": 1.25,
            "alpha_start": 4.0,
            "alpha_end": 1.0,
            "tau": 0.75,
            "hard_threshold_coeff": 2.0,
            "learn_k": True,
        }
    config = ExperimentConfig.model_validate(
        obj={
            "name": "staging-test",
            "seed": 67,
            "model": model,
            "data": data.model_dump(mode="json"),
            "optim": {"epochs": 3, "warmup_epochs": 1},
            "runtime": {
                "device": device.type,
                "limit_train_batches": 2,
                "limit_val_batches": 2,
                "log_every_n_steps": 1,
            },
        }
    )
    split = DataSplit(
        split_seed=data.split_seed,
        train_indices=list(range(6)),
        val_indices=list(range(6, 50000)),
    )
    fingerprint = compute_fingerprint(
        config=config,
        split=split,
        data_root=cifar_archive.root,
        repository=repository,
    )
    tracking_directory, client, experiment_id = prepare_training_store(
        tracking_directory=tmp_path / "tracking",
        experiment_name="staging-tests",
    )
    tracking, run_id = create_deferred_training_run(
        client=client,
        experiment_id=experiment_id,
        tracking_directory=tracking_directory,
        run_name=config.name,
        repository_path=repository,
        resolved_config=config.model_dump(mode="json"),
        fingerprint=fingerprint,
    )
    boundary = EpochBoundaryCheckpoint(
        tracking_directory=tracking_directory,
        run_id=run_id,
        fingerprint=fingerprint,
    )
    seed_everything(seed=config.seed, workers=True)
    return StagingCase(
        config=config,
        data=make_module(data=data, seed=config.seed, root=cifar_archive.root),
        module=build_classification_module(config=config),
        tracking=tracking,
        boundary=boundary,
        workspace=tracking_directory / "staging" / run_id,
        device=device,
    )


def fit_case(
    *,
    case: StagingCase,
    callbacks: list[Callback],
    sanity_steps: int = 0,
    val_check_interval: float = 1.0,
) -> None:
    with device_advisories(device=case.device), loader_advisory(stage="train"):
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
            val_check_interval=val_check_interval,
            num_sanity_val_steps=sanity_steps,
            log_every_n_steps=case.config.runtime.log_every_n_steps,
            logger=case.tracking,
            callbacks=[*callbacks, case.boundary],
            enable_checkpointing=True,
            enable_progress_bar=False,
            enable_model_summary=False,
        )
        trainer.fit(model=case.module, datamodule=case.data)


def read_record(*, path: Path) -> dict[str, object]:
    return json.loads(s=path.read_text(encoding="utf-8"))


def assert_record_file(*, workspace: Path, record: dict[str, object]) -> Path:
    relative = record["checkpoint"]
    assert isinstance(relative, str)
    path = workspace / relative
    contents = path.read_bytes()
    assert record["checkpoint_bytes"] == len(contents)
    assert record["checkpoint_sha256"] == hashlib.sha256(contents).hexdigest()
    return path


def test_staged_checkpoints_are_measured_once_after_sync(
    tmp_path: Path,
    cifar_archive: CifarArchive,
    dataset_boundary: DatasetBoundary,
    make_module: Callable[..., CIFAR100DataModule],
    device: torch.device,
) -> None:
    case = make_case(
        tmp_path=tmp_path,
        cifar_archive=cifar_archive,
        make_module=make_module,
        device=device,
        soft=False,
    )
    checkpoints = case.workspace / "checkpoints"
    events: list[tuple[str, Path]] = []
    observed_calls = {
        ("return", unwrap(func=sync_file).__code__): "file sync",
        ("return", unwrap(func=sync_directory).__code__): "directory sync",
        ("call", unwrap(func=measure_file).__code__): "measure",
    }

    def observe(frame: FrameType, event: str, arg: object) -> None:
        action = observed_calls.get((event, frame.f_code))
        if action is not None:
            path = frame.f_locals["path"]
            if path == checkpoints or path.parent == checkpoints:
                events.append((action, path))

    previous_profiler = sys.getprofile()
    sys.setprofile(observe)
    try:
        fit_case(case=case, callbacks=[])
    finally:
        sys.setprofile(previous_profiler)

    synced = Counter(path for action, path in events if action == "file sync")
    measured = Counter(path for action, path in events if action == "measure")
    # Regression: measuring twice rereads the full checkpoint at each save.
    assert measured == synced == dict.fromkeys(synced, 1)
    for index, (action, path) in enumerate(events):
        if action == "measure":
            assert events[index - 2 : index] == [
                ("file sync", path),
                ("directory sync", checkpoints),
            ]
    for role in ("best", "latest"):
        record = read_record(path=case.workspace / f"{role}.json")
        path = assert_record_file(workspace=case.workspace, record=record)
        assert path in measured


@pytest.mark.parametrize(
    argnames=("correct_epochs", "best_epoch", "soft"),
    argvalues=[
        ((True, False, False), 0, False),
        ((False, True, False), 1, False),
        ((False, True, True), 1, True),
    ],
    ids=["worsening", "improvement", "soft-later-tie"],
)
def test_epoch_records_bind_best_and_full_latest_state(
    tmp_path: Path,
    cifar_archive: CifarArchive,
    dataset_boundary: DatasetBoundary,
    make_module: Callable[..., CIFAR100DataModule],
    device: torch.device,
    correct_epochs: tuple[bool, ...],
    best_epoch: int,
    soft: bool,
) -> None:
    # Regression: a latest checkpoint must advance even without a new best.
    case = make_case(
        tmp_path=tmp_path,
        cifar_archive=cifar_archive,
        make_module=make_module,
        device=device,
        soft=soft,
    )
    control = FitValidation(correct_epochs=correct_epochs)
    reference = FitReference()
    rng_reference = RandomReference()
    fingerprint_reference = FingerprintReference(workspace=case.workspace)
    fit_case(
        case=case,
        callbacks=[control, reference, rng_reference, fingerprint_reference],
        sanity_steps=1,
    )

    expected_fingerprint = {
        "digest": case.boundary.fingerprint.digest,
        "payload": case.boundary.fingerprint.payload,
    }
    assert fingerprint_reference.value == expected_fingerprint, (
        "Fingerprint must be staged before fit"
    )
    fingerprint_path = case.workspace / "fingerprint.json"
    assert read_record(path=fingerprint_path) == expected_fingerprint
    best = read_record(path=case.workspace / "best.json")
    latest = read_record(path=case.workspace / "latest.json")
    assert latest["best"] == best
    assert best["epoch"] == best_epoch
    assert latest["epoch"] == 2
    assert (
        max(
            range(len(control.expected_accuracies)),
            key=lambda index: control.expected_accuracies[index],
        )
        == best_epoch
    )
    assert best["val_accuracy"] == pytest.approx(
        expected=control.expected_accuracies[best_epoch]
    )
    assert latest["val_accuracy"] == pytest.approx(
        expected=control.expected_accuracies[-1]
    )
    assert best["run_id"] == latest["run_id"] == case.tracking.run_id
    assert (
        best["fingerprint"]
        == latest["fingerprint"]
        == (case.boundary.fingerprint.digest)
    )
    assert best["role"] == "best"
    assert latest["role"] == "latest"
    assert best["schema_version"] == latest["schema_version"] == 1
    assert best["checkpoint"] == f"checkpoints/best-{best_epoch:06}.ckpt"
    assert latest["checkpoint"] == "checkpoints/latest-000002.ckpt"

    best_path = assert_record_file(workspace=case.workspace, record=best)
    latest_path = assert_record_file(workspace=case.workspace, record=latest)
    assert len(reference.states) == 3
    assert best["global_step"] == reference.states[best_epoch].global_step
    assert latest["global_step"] == reference.states[-1].global_step
    assert {
        path.name for path in (case.workspace / "checkpoints").iterdir()
    } == {
        best_path.name,
        latest_path.name,
    }
    assert_selected_state(
        checkpoint=best_path, expected=reference.states[best_epoch]
    )
    assert_selected_state(
        checkpoint=latest_path, expected=reference.states[-1]
    )
    checkpoint = torch.load(
        f=latest_path, map_location="cpu", weights_only=True
    )
    callback_state = checkpoint["callbacks"][case.boundary.state_key]
    assert callback_state["best"] == best
    selection = callback_state["selection"]
    assert selection["epoch"] == best_epoch
    assert selection["global_step"] == reference.states[best_epoch].global_step
    assert selection["val_accuracy"] == pytest.approx(
        expected=control.expected_accuracies[best_epoch]
    )
    history = callback_state["history"]
    assert [point["epoch"] for point in history] == [0, 1, 2]
    assert [point["global_step"] for point in history] == [
        state.global_step for state in reference.states
    ]
    assert [point["val_accuracy"] for point in history] == pytest.approx(
        expected=control.expected_accuracies
    )
    assert checkpoint["CIFAR100DataModule"]
    rng = checkpoint["recovery_rng"]
    assert rng["python"] == rng_reference.states[-1].python
    torch.testing.assert_close(
        actual=rng["torch_cpu"],
        expected=rng_reference.states[-1].torch_cpu,
        rtol=0.0,
        atol=0.0,
    )
    if rng_reference.states[-1].accelerator is not None:
        torch.testing.assert_close(
            actual=rng["accelerator"],
            expected=rng_reference.states[-1].accelerator,
            rtol=0.0,
            atol=0.0,
        )
    if soft:
        assert checkpoint["state_dict"]["soft_alpha"] is not None
    assert dataset_boundary.calls == [True, True]
    assert not cifar_archive.requests


def test_non_fit_validation_does_not_create_staging(
    tmp_path: Path,
    cifar_archive: CifarArchive,
    dataset_boundary: DatasetBoundary,
    make_module: Callable[..., CIFAR100DataModule],
    device: torch.device,
) -> None:
    # Regression: evaluation alone is not a training recovery boundary.
    case = make_case(
        tmp_path=tmp_path,
        cifar_archive=cifar_archive,
        make_module=make_module,
        device=device,
        soft=False,
    )
    with device_advisories(device=device), loader_advisory(stage="val"):
        trainer = Trainer(
            accelerator=device.type,
            devices=1,
            limit_val_batches=2,
            logger=case.tracking,
            callbacks=[case.boundary],
            enable_checkpointing=True,
            enable_progress_bar=False,
            enable_model_summary=False,
        )
        trainer.validate(
            model=case.module, datamodule=case.data, verbose=False
        )
    assert not case.workspace.exists()
    assert dataset_boundary.calls == [True]
    assert not cifar_archive.requests


def test_mid_epoch_validation_is_rejected(
    tmp_path: Path,
    cifar_archive: CifarArchive,
    dataset_boundary: DatasetBoundary,
    make_module: Callable[..., CIFAR100DataModule],
    device: torch.device,
) -> None:
    # Regression: a mid-epoch metric must not become an epoch boundary.
    case = make_case(
        tmp_path=tmp_path,
        cifar_archive=cifar_archive,
        make_module=make_module,
        device=device,
        soft=False,
    )
    with pytest.raises(expected_exception=ValueError, match="epoch"):
        fit_case(case=case, callbacks=[], val_check_interval=0.5)
    assert not (case.workspace / "latest.json").exists()
    assert not cifar_archive.requests


class BlockFirstLatest(Callback):
    def __init__(self, *, workspace: Path) -> None:
        self.workspace = workspace

    @override
    def on_train_start(
        self, trainer: Trainer, pl_module: LightningModule
    ) -> None:
        checkpoints = self.workspace / "checkpoints"
        assert checkpoints.is_dir(), "Staging must exist before training"
        (checkpoints / "latest-000000.ckpt").mkdir()


def test_failure_before_first_latest_has_no_recovery_boundary(
    tmp_path: Path,
    cifar_archive: CifarArchive,
    dataset_boundary: DatasetBoundary,
    make_module: Callable[..., CIFAR100DataModule],
    device: torch.device,
) -> None:
    # Regression: an ahead Best alone is not a recoverable epoch.
    case = make_case(
        tmp_path=tmp_path,
        cifar_archive=cifar_archive,
        make_module=make_module,
        device=device,
        soft=False,
    )
    control = FitValidation(correct_epochs=(True, False, False))
    with pytest.raises(
        expected_exception=OSError, match=r"latest-000000[.]ckpt"
    ):
        fit_case(
            case=case,
            callbacks=[control, BlockFirstLatest(workspace=case.workspace)],
        )
    assert not (case.workspace / "latest.json").exists()
    best = read_record(path=case.workspace / "best.json")
    assert best["epoch"] == 0
    assert_record_file(workspace=case.workspace, record=best)
    assert dataset_boundary.calls == [True, True]
    assert not cifar_archive.requests


class BlockNextCheckpoint(Callback):
    def __init__(self, *, workspace: Path, role: str) -> None:
        self.workspace = workspace
        self.role = role
        self.previous: dict[str, object] = {}
        self.previous_bytes = b""

    @override
    def on_train_epoch_start(
        self, trainer: Trainer, pl_module: LightningModule
    ) -> None:
        if trainer.current_epoch != 1:
            return
        latest_path = self.workspace / "latest.json"
        assert latest_path.is_file(), "First epoch must commit Latest"
        self.previous = read_record(path=latest_path)
        best = self.previous["best"]
        assert isinstance(best, dict)
        self.previous_bytes = assert_record_file(
            workspace=self.workspace, record=best
        ).read_bytes()
        (self.workspace / "checkpoints" / f"{self.role}-000001.ckpt").mkdir()


@pytest.mark.parametrize(argnames="blocked_role", argvalues=["best", "latest"])
def test_failed_checkpoint_preserves_previous_committed_pair(
    tmp_path: Path,
    cifar_archive: CifarArchive,
    dataset_boundary: DatasetBoundary,
    make_module: Callable[..., CIFAR100DataModule],
    device: torch.device,
    blocked_role: str,
) -> None:
    # Regression: Best must not destroy the pair bound to committed Latest.
    case = make_case(
        tmp_path=tmp_path,
        cifar_archive=cifar_archive,
        make_module=make_module,
        device=device,
        soft=False,
    )
    blocker = BlockNextCheckpoint(workspace=case.workspace, role=blocked_role)
    control = FitValidation(correct_epochs=(False, True, True))
    with pytest.raises(
        expected_exception=OSError,
        match=rf"{blocked_role}-000001[.]ckpt",
    ):
        fit_case(case=case, callbacks=[control, blocker])
    latest = read_record(path=case.workspace / "latest.json")
    assert latest == blocker.previous
    bound = latest["best"]
    assert isinstance(bound, dict)
    assert assert_record_file(
        workspace=case.workspace, record=bound
    ).read_bytes() == (blocker.previous_bytes)
    assert_record_file(workspace=case.workspace, record=latest)
    current_best = read_record(path=case.workspace / "best.json")
    if blocked_role == "best":
        assert current_best == bound
    else:
        assert current_best["epoch"] == 1
        assert_record_file(workspace=case.workspace, record=current_best)
    client = MlflowClient(
        tracking_uri=f"sqlite:///{tmp_path / 'tracking' / 'mlflow.db'}"
    )
    run_id = case.tracking.run_id
    assert isinstance(run_id, str)
    assert client.get_run(run_id=run_id).info.status == "FAILED"
    assert dataset_boundary.calls == [True, True]
    assert not cifar_archive.requests
