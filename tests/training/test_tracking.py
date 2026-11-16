import json
import math
import signal
import sqlite3
import subprocess
import warnings
from collections.abc import Iterator, Sequence
from contextlib import closing
from io import StringIO
from pathlib import Path
from typing import Literal, override
from urllib.parse import quote

import pytest
import torch
from lightning.pytorch import Callback, LightningModule, Trainer
from lightning.pytorch.callbacks import LearningRateMonitor, ModelCheckpoint
from lightning.pytorch.loggers import MLFlowLogger
from loguru import logger as loguru_logger
from mlflow.tracking.client import MlflowClient
from torch import Tensor
from torch.optim import Optimizer
from torch.utils.data import DataLoader, TensorDataset
from torchmetrics.classification import MulticlassAccuracy

from moe_experiments.config.experiment import ExperimentConfig
from moe_experiments.config.model import ModelConfig
from moe_experiments.config.moe import MoEConfig
from moe_experiments.models.moe.ffn import MoEFFN
from moe_experiments.models.moe.router import SoftTopKRouter
from moe_experiments.models.transformer_block import TransformerBlock
from moe_experiments.training import tracking
from moe_experiments.training.module import ClassificationModule
from moe_experiments.training.tracking import (
    DeferredPublicationMLFlowLogger,
    JsonValue,
    MLFlowInterruptCallback,
    build_mlflow_logger,
)
from tests.models.test_vit import make_small_moe_vit, make_soft_vit
from tests.training.conftest import (
    device_advisories,
    loader_advisory,
    make_loader,
    make_trainer,
)
from tests.training.test_module import make_balanced_loss_module

_REPOSITORY_PATH: Path = Path(__file__).resolve().parents[2]


@pytest.fixture(autouse=True)
def capture_sqlalchemy_deprecation() -> Iterator[None]:
    with warnings.catch_warnings():
        warnings.filterwarnings(
            action="ignore",
            message=r".*noload.*deprecated",
            category=DeprecationWarning,
            module=r"mlflow\.store\.tracking\..*",
        )
        yield


@pytest.fixture
def resolved_config() -> dict[str, JsonValue]:
    return ExperimentConfig(name="tracking-test", seed=3).model_dump(
        mode="json"
    )


def make_logger(
    *,
    tmp_path: Path,
    resolved_config: dict[str, JsonValue],
    run_name: str = "dense-seed-3",
) -> MLFlowLogger:
    return build_mlflow_logger(
        database_path=tmp_path / "metadata" / "mlflow.db",
        artifact_root=tmp_path / "artifact files",
        experiment_name="dense-comparison",
        run_name=run_name,
        repository_path=_REPOSITORY_PATH,
        resolved_config=resolved_config,
    )


def get_run_id(*, logger: MLFlowLogger) -> str:
    run_id = logger.run_id
    assert isinstance(run_id, str)
    return run_id


def test_soft_epoch_metrics_round_trip_through_sqlite(
    tmp_path: Path,
) -> None:
    device = torch.device(device="cpu")
    model = make_soft_vit(device=device)
    expected: dict[str, dict[int, list[tuple[float, int]]]] = {}

    class SoftDiagnosticModule(ClassificationModule):
        @override
        def on_train_epoch_start(self) -> None:
            # Distinct epoch allocations expose accidentally cached budgets.
            with torch.no_grad():
                for index, block in enumerate(self.model.blocks):
                    assert isinstance(block, TransformerBlock)
                    assert isinstance(block.ffn, MoEFFN)
                    assert isinstance(block.ffn.router, SoftTopKRouter)
                    assert block.ffn.router.eta is not None
                    block.ffn.router.eta.fill_(
                        value=float(index * self.current_epoch)
                    )

        @override
        def _step(
            self,
            *,
            batch: Sequence[Tensor],
            stage: Literal["train", "val", "test"],
            accuracy: MulticlassAccuracy,
        ) -> Tensor:
            images = batch[0]
            with torch.no_grad():
                _, metrics = self.model.forward_with_soft_metrics(
                    x=images, alpha=images.new_tensor(data=0.9)
                )
            for layer, values in metrics.items():
                means = {
                    "mean_active_experts": values.mean_active_experts,
                    "k": values.k,
                    "router_entropy": values.router_entropy,
                }
                counts = {"tokens_dropped": values.tokens_dropped}
                for expert in range(values.capacity_overflow.numel()):
                    counts[f"capacity_overflow_expert_{expert}"] = (
                        values.capacity_overflow[expert]
                    )
                for group, weight in (
                    (means, values.token_count),
                    (counts, 1),
                ):
                    for name, value in group.items():
                        key = f"{stage}_moe_layer_{layer}_{name}"
                        expected.setdefault(key, {}).setdefault(
                            self.current_epoch, []
                        ).append((value.item(), weight))
            return super()._step(batch=batch, stage=stage, accuracy=accuracy)

    module = SoftDiagnosticModule(
        model=model,
        lr=1e-30,
        weight_decay=0.0,
        betas=(0.9, 0.999),
        eps=1e-8,
        warmup_epochs=0,
        min_lr=1e-30,
        label_smoothing=0.0,
        alpha_start=0.9,
        alpha_end=0.9,
    )
    config = ExperimentConfig(
        name="soft-metric-test",
        seed=12,
        model=ModelConfig(
            image_size=4,
            patch_size=2,
            num_classes=5,
            d_model=8,
            num_layers=3,
            num_heads=2,
            ffn_hidden_dim=16,
            moe=MoEConfig(
                routing_mode="soft_moe",
                aux_loss_weight=0.0,
                num_experts=4,
                expert_hidden_dim=7,
                k_target=1.5,
                capacity_factor=0.5,
                alpha_start=0.9,
                alpha_end=0.9,
                tau=0.0,
                hard_threshold_coeff=4.0,
                learn_k=True,
            ),
        ),
    )
    logger = make_logger(
        tmp_path=tmp_path, resolved_config=config.model_dump(mode="json")
    )
    run_id = get_run_id(logger=logger)
    trainer = make_trainer(
        device=device,
        tmp_path=tmp_path,
        epochs=2,
        logger=logger,
        log_every_n_steps=1,
    )
    with loader_advisory(stage="train"):
        trainer.fit(
            model=module,
            train_dataloaders=make_loader(
                device=device, labels=[0, 1, 2, 0, 1]
            ),
            val_dataloaders=make_loader(device=device, labels=[1, 2, 0, 1]),
        )
    assert trainer.global_step == 4
    with loader_advisory(stage="test"):
        trainer.test(
            model=module,
            dataloaders=make_loader(device=device, labels=[0, 1, 2, 0]),
            verbose=False,
        )
    client = MlflowClient(
        tracking_uri=f"sqlite:///{tmp_path / 'metadata' / 'mlflow.db'}"
    )
    keys = {
        key
        for key in client.get_run(run_id=run_id).data.metrics
        if "_moe_layer_" in key
    }
    assert keys == set(expected)
    for key, epochs in expected.items():
        history = client.get_metric_history(run_id=run_id, key=key)
        assert len(history) == len(epochs)
        for actual, samples in zip(history, epochs.values(), strict=True):
            total = math.fsum(value * count for value, count in samples)
            reference = (
                total
                if "overflow" in key or "dropped" in key
                else total / sum(count for _, count in samples)
            )
            assert actual.value == pytest.approx(expected=reference)
        if len(history) > 1:
            assert history[0].step < history[1].step


def test_checkpoint_upload_waits_for_fit_finalization(
    tmp_path: Path,
    device: torch.device,
    module: ClassificationModule,
    resolved_config: dict[str, JsonValue],
) -> None:
    logger = make_logger(tmp_path=tmp_path, resolved_config=resolved_config)
    client = logger.experiment
    run_id = get_run_id(logger=logger)
    checkpoint = tmp_path / "checkpoints" / "selected.ckpt"

    class BeforeFinalization(Callback):
        @override
        def on_fit_end(
            self, trainer: Trainer, pl_module: LightningModule
        ) -> None:
            assert checkpoint.is_file()
            assert client.get_run(run_id=run_id).info.status == "RUNNING"
            assert [
                artifact.path
                for artifact in client.list_artifacts(run_id=run_id)
            ] == ["config"]

    with device_advisories(device=device):
        trainer = Trainer(
            accelerator=device.type,
            devices=1,
            default_root_dir=tmp_path,
            max_epochs=2,
            num_sanity_val_steps=0,
            logger=logger,
            log_every_n_steps=1,
            callbacks=[
                BeforeFinalization(),
                ModelCheckpoint(
                    dirpath=checkpoint.parent,
                    filename=checkpoint.stem,
                    monitor="val_accuracy",
                    mode="max",
                    save_top_k=1,
                    save_on_train_epoch_end=False,
                    enable_version_counter=False,
                    auto_insert_metric_name=False,
                ),
            ],
            enable_progress_bar=False,
            enable_model_summary=False,
        )
    with loader_advisory(stage="train"):
        trainer.fit(
            model=module,
            train_dataloaders=make_loader(device=device, labels=[0, 1, 2]),
            val_dataloaders=make_loader(device=device, labels=[0, 0, 1]),
        )
    assert client.get_run(run_id=run_id).info.status == "FINISHED"
    destination = tmp_path / "retrieved"
    destination.mkdir()
    downloaded = client.download_artifacts(
        run_id=run_id,
        path="selected/selected.ckpt",
        dst_path=str(object=destination),
    )
    assert Path(downloaded).read_bytes() == checkpoint.read_bytes()
    assert {
        artifact.path
        for artifact in client.list_artifacts(run_id=run_id, path="selected")
    } == {
        "selected/selected.ckpt",
        "selected/metadata.yaml",
        "selected/aliases.txt",
    }


class TrackingReference(Callback):
    def __init__(self) -> None:
        self.rates: list[float] = []
        self.expected: dict[str, list[tuple[float, float]]] = {
            "train": [],
            "val": [],
        }
        self._samples: dict[str, list[tuple[float, int]]] = {
            "train": [],
            "val": [],
        }

    def _record(
        self,
        *,
        module: LightningModule,
        batch: Sequence[Tensor],
        stage: Literal["train", "val"],
    ) -> None:
        assert isinstance(module, ClassificationModule)
        images, targets = batch
        with torch.no_grad():
            rows = module(x=images).cpu().tolist()
        for row, target in zip(rows, targets.cpu().tolist(), strict=True):
            largest = max(row)
            loss = (
                largest
                + math.log(sum(math.exp(value - largest) for value in row))
                - row[target]
            )
            correct = int(max(range(len(row)), key=row.__getitem__) == target)
            self._samples[stage].append((loss, correct))

    def _finish_epoch(self, *, stage: Literal["train", "val"]) -> None:
        samples = self._samples[stage]
        count = len(samples)
        self.expected[stage].append(
            (
                math.fsum(loss for loss, _ in samples) / count,
                sum(correct for _, correct in samples) / count,
            )
        )
        self._samples[stage] = []

    @override
    def on_train_batch_start(
        self,
        trainer: Trainer,
        pl_module: LightningModule,
        batch: Sequence[Tensor],
        batch_idx: int,
    ) -> None:
        self._record(module=pl_module, batch=batch, stage="train")

    @override
    def on_validation_batch_start(
        self,
        trainer: Trainer,
        pl_module: LightningModule,
        batch: Sequence[Tensor],
        batch_idx: int,
        dataloader_idx: int = 0,
    ) -> None:
        self._record(module=pl_module, batch=batch, stage="val")

    @override
    def on_before_optimizer_step(
        self,
        trainer: Trainer,
        pl_module: LightningModule,
        optimizer: Optimizer,
    ) -> None:
        self.rates.append(float(optimizer.param_groups[0]["lr"]))

    @override
    def on_train_epoch_end(
        self, trainer: Trainer, pl_module: LightningModule
    ) -> None:
        self._finish_epoch(stage="train")

    @override
    def on_validation_epoch_end(
        self, trainer: Trainer, pl_module: LightningModule
    ) -> None:
        self._finish_epoch(stage="val")


@pytest.mark.parametrize(
    argnames="failure_point", argvalues=["upload", "logger"]
)
@pytest.mark.parametrize(argnames="cleanup_fails", argvalues=[False, True])
def test_initialization_error_finalizes_run_and_preserves_exception(
    tmp_path: Path,
    resolved_config: dict[str, JsonValue],
    monkeypatch: pytest.MonkeyPatch,
    failure_point: str,
    cleanup_fails: bool,
) -> None:
    # Initialization used to leave runs RUNNING before a logger owned them.
    original_error = ValueError("initialization failed")

    def fail_initialization(*args: object, **kwargs: object) -> None:
        raise original_error

    if failure_point == "upload":
        monkeypatch.setattr(
            target=MlflowClient, name="log_dict", value=fail_initialization
        )
    else:
        monkeypatch.setattr(
            target=tracking, name="MLFlowLogger", value=fail_initialization
        )
    if cleanup_fails:

        def fail_termination(*args: object, **kwargs: object) -> None:
            raise RuntimeError("termination unavailable")

        monkeypatch.setattr(
            target=MlflowClient, name="set_terminated", value=fail_termination
        )

    output = StringIO()
    handler = loguru_logger.add(sink=output, format="{level} {message}")
    try:
        with pytest.raises(
            expected_exception=ValueError, match="initialization failed"
        ) as caught:
            make_logger(tmp_path=tmp_path, resolved_config=resolved_config)
    finally:
        loguru_logger.remove(handler_id=handler)
    assert caught.value is original_error

    client = MlflowClient(
        tracking_uri=f"sqlite:///{tmp_path / 'metadata' / 'mlflow.db'}"
    )
    experiment = client.get_experiment_by_name(name="dense-comparison")
    assert experiment is not None
    runs = client.search_runs(experiment_ids=[experiment.experiment_id])
    assert len(runs) == 1
    run = runs[0]
    if cleanup_fails:
        assert run.info.status == "RUNNING"
        assert "ERROR" in output.getvalue()
        assert run.info.run_id in output.getvalue()
        assert "termination unavailable" in output.getvalue()
    else:
        assert run.info.status == "FAILED"
        assert run.info.end_time is not None


def test_config_artifact_and_explicit_storage(
    tmp_path: Path, resolved_config: dict[str, JsonValue]
) -> None:
    logger = make_logger(tmp_path=tmp_path, resolved_config=resolved_config)
    run_id = get_run_id(logger=logger)
    client = MlflowClient(
        tracking_uri=f"sqlite:///{tmp_path / 'metadata' / 'mlflow.db'}"
    )
    run = client.get_run(run_id=run_id)
    experiment = client.get_experiment(experiment_id=run.info.experiment_id)
    assert (
        experiment.artifact_location == (tmp_path / "artifact files").as_uri()
    )
    assert run.data.tags["mlflow.runName"] == "dense-seed-3"
    assert run.info.status == "RUNNING"
    assert (tmp_path / "metadata" / "mlflow.db").is_file()

    destination = tmp_path / "retrieved"
    destination.mkdir()
    downloaded = client.download_artifacts(
        run_id=run_id,
        path="config/resolved.json",
        dst_path=str(object=destination),
    )
    assert Path(downloaded).is_relative_to(destination)
    assert json.loads(s=Path(downloaded).read_text(encoding="utf-8")) == (
        resolved_config
    )
    logger.finalize(status="success")
    assert client.get_run(run_id=run_id).info.status == "FINISHED"
    assert not any(
        "_moe_layer_" in name
        for name in client.get_run(run_id=run_id).data.metrics
    )


def test_finished_evaluation_cannot_become_a_training_source(
    tmp_path: Path, resolved_config: dict[str, JsonValue]
) -> None:
    # The public helper previously allowed nested evaluation reservations.
    training = make_logger(tmp_path=tmp_path, resolved_config=resolved_config)
    training_id = get_run_id(logger=training)
    training.finalize(status="success")
    evaluation = build_mlflow_logger(
        database_path=tmp_path / "metadata" / "mlflow.db",
        artifact_root=tmp_path / "artifact files",
        experiment_name="dense-comparison",
        run_name="evaluation",
        repository_path=_REPOSITORY_PATH,
        resolved_config=resolved_config,
        source_run_id=training_id,
    )
    evaluation_id = get_run_id(logger=evaluation)
    evaluation.finalize(status="success")
    client = evaluation.experiment
    child = client.get_run(run_id=evaluation_id)
    assert child.info.status == "FINISHED"
    assert child.data.tags["source_run_id"] == training_id
    assert child.data.tags["mlflow.parentRunId"] == training_id
    assert (
        client.get_run(run_id=training_id).data.tags["evaluation_run_id"]
        == evaluation_id
    )
    with pytest.raises(expected_exception=ValueError, match="training run"):
        build_mlflow_logger(
            database_path=tmp_path / "metadata" / "mlflow.db",
            artifact_root=tmp_path / "artifact files",
            experiment_name="dense-comparison",
            run_name="must-not-start",
            repository_path=_REPOSITORY_PATH,
            resolved_config=resolved_config,
            source_run_id=evaluation_id,
        )
    assert client.get_run(run_id=evaluation_id).data.tags == child.data.tags
    assert (
        client.get_run(run_id=training_id).data.tags["evaluation_run_id"]
        == evaluation_id
    )
    assert {
        run.info.run_id
        for run in client.search_runs(
            experiment_ids=[child.info.experiment_id]
        )
    } == {training_id, evaluation_id}


def test_git_provenance_matches_read_only_git(
    tmp_path: Path, resolved_config: dict[str, JsonValue]
) -> None:
    commit = subprocess.check_output(
        args=[
            "git",
            "-C",
            str(object=_REPOSITORY_PATH),
            "rev-parse",
            "HEAD",
        ],
        text=True,
    ).strip()
    status = subprocess.check_output(
        args=[
            "git",
            "-C",
            str(object=_REPOSITORY_PATH),
            "status",
            "--porcelain=v1",
            "--untracked-files=all",
        ],
        text=True,
    )
    logger = make_logger(tmp_path=tmp_path, resolved_config=resolved_config)
    run_id = get_run_id(logger=logger)
    tags = logger.experiment.get_run(run_id=run_id).data.tags
    assert tags["git_commit"] == commit
    assert tags["git_dirty"] == ("true" if status else "false")
    logger.finalize(status="success")


def test_reuses_experiment_but_creates_distinct_runs(
    tmp_path: Path, resolved_config: dict[str, JsonValue]
) -> None:
    first = make_logger(tmp_path=tmp_path, resolved_config=resolved_config)
    first_run = first.experiment.get_run(run_id=get_run_id(logger=first))
    first.finalize(status="success")
    second = make_logger(
        tmp_path=tmp_path,
        resolved_config=resolved_config,
        run_name="dense-seed-4",
    )
    second_run = second.experiment.get_run(run_id=get_run_id(logger=second))
    assert first_run.info.experiment_id == second_run.info.experiment_id
    assert first_run.info.run_id != second_run.info.run_id
    assert second_run.data.tags["mlflow.runName"] == "dense-seed-4"
    second.finalize(status="success")


def test_rejects_existing_experiment_artifact_mismatch(
    tmp_path: Path, resolved_config: dict[str, JsonValue]
) -> None:
    logger = make_logger(tmp_path=tmp_path, resolved_config=resolved_config)
    experiment_id = logger.experiment_id
    assert isinstance(experiment_id, str)
    logger.finalize(status="success")

    with pytest.raises(ValueError, match="artifact location"):
        build_mlflow_logger(
            database_path=tmp_path / "metadata" / "mlflow.db",
            artifact_root=tmp_path / "different-artifacts",
            experiment_name="dense-comparison",
            run_name="must-not-start",
            repository_path=_REPOSITORY_PATH,
            resolved_config=resolved_config,
        )
    assert (
        len(logger.experiment.search_runs(experiment_ids=[experiment_id])) == 1
    )


def test_rejects_non_repository_without_placeholder_provenance(
    tmp_path: Path, resolved_config: dict[str, JsonValue]
) -> None:
    with pytest.raises(subprocess.CalledProcessError):
        build_mlflow_logger(
            database_path=tmp_path / "mlflow.db",
            artifact_root=tmp_path / "artifacts",
            experiment_name="dense-comparison",
            run_name="must-not-start",
            repository_path=tmp_path,
            resolved_config=resolved_config,
        )


@pytest.mark.parametrize(
    argnames="blocked_path", argvalues=["database", "artifacts"]
)
def test_invalid_storage_fails_explicitly(
    tmp_path: Path,
    resolved_config: dict[str, JsonValue],
    blocked_path: str,
) -> None:
    database = tmp_path / "mlflow.db"
    artifacts = tmp_path / "artifacts"
    if blocked_path == "database":
        database.mkdir()
    else:
        artifacts.write_text(data="not a directory", encoding="utf-8")
    with pytest.raises(
        IsADirectoryError if blocked_path == "database" else FileExistsError
    ):
        build_mlflow_logger(
            database_path=database,
            artifact_root=artifacts,
            experiment_name="dense-comparison",
            run_name="must-not-start",
            repository_path=_REPOSITORY_PATH,
            resolved_config=resolved_config,
        )


def test_fit_logs_reference_metrics_and_actual_learning_rates(
    module: ClassificationModule,
    device: torch.device,
    tmp_path: Path,
    resolved_config: dict[str, JsonValue],
) -> None:
    logger = make_logger(tmp_path=tmp_path, resolved_config=resolved_config)
    run_id = get_run_id(logger=logger)
    reference = TrackingReference()
    trainer = make_trainer(
        device=device,
        tmp_path=tmp_path,
        epochs=2,
        accumulate_grad_batches=2,
        callbacks=[
            reference,
            LearningRateMonitor(logging_interval="step"),
        ],
        logger=logger,
        log_every_n_steps=1,
    )
    loader = make_loader(device=device, labels=[0, 0, 0, 1, 2, 1, 2])
    with loader_advisory(stage="train"):
        trainer.fit(
            model=module, train_dataloaders=loader, val_dataloaders=loader
        )

    client = logger.experiment
    for stage in ("train", "val"):
        for index, name in enumerate(iterable=("loss", "accuracy")):
            history = client.get_metric_history(
                run_id=run_id, key=f"{stage}_{name}"
            )
            assert len(history) == 2
            torch.testing.assert_close(
                actual=torch.tensor(
                    data=[record.value for record in history], device=device
                ),
                expected=torch.tensor(
                    data=[
                        values[index] for values in reference.expected[stage]
                    ],
                    device=device,
                ),
            )
            assert history[0].step < history[1].step
    rates = client.get_metric_history(run_id=run_id, key="lr-AdamW")
    assert rates
    assert len(reference.rates) == trainer.global_step == 4
    for record in rates:
        assert record.value == pytest.approx(reference.rates[record.step])
    assert client.get_run(run_id=run_id).info.status == "FINISHED"
    assert set(client.get_run(run_id=run_id).data.metrics) == {
        "train_loss",
        "train_accuracy",
        "val_loss",
        "val_accuracy",
        "lr-AdamW",
        "epoch",
    }
    assert {
        artifact.path for artifact in client.list_artifacts(run_id=run_id)
    } == {"config"}


class RoutingTrackingReference(Callback):
    def __init__(self, *, top_k: int = 1) -> None:
        self.top_k = top_k
        self.expected: dict[str, dict[int, list[tuple[float, int]]]] = {}

    def _prepare(
        self,
        *,
        module: LightningModule,
        batch: Sequence[Tensor],
        stage: Literal["train", "val", "test"],
        epoch: int,
        batch_idx: int,
    ) -> None:
        assert isinstance(module, ClassificationModule)
        # Real routers with constant logits give independent, hand-calculated
        # distributions; vary them across batches, layers, stages and epochs.
        presets = (
            (0.6, 0.3, 0.1),
            (0.2, 0.3, 0.5),
            (0.1, 0.7, 0.2),
        )
        tokens = batch[0].shape[0] * 5  # Four patches plus CLS per image.
        capacity = math.ceil(self.top_k * tokens * 0.75 / 3)
        stage_offset = {"train": 0, "val": 1, "test": 2}[stage]
        for layer, block in enumerate(module.model.blocks):
            assert isinstance(block, TransformerBlock)
            assert isinstance(block.ffn, MoEFFN)
            probabilities = presets[
                (layer + stage_offset + epoch + batch_idx) % 3
            ]
            selected = sorted(
                range(3), key=lambda expert: -probabilities[expert]
            )[: self.top_k]
            with torch.no_grad():
                block.ffn.router.proj.weight.zero_()
                block.ffn.router.proj.bias.copy_(
                    other=torch.tensor(
                        data=probabilities,
                        device=block.ffn.router.proj.bias.device,
                    ).log()
                )
            prefix = f"{stage}_moe_layer_{layer}_"
            values = {
                f"{prefix}router_entropy": (
                    -sum(p * math.log(p) for p in probabilities),
                    tokens,
                ),
                f"{prefix}aux_loss": (
                    3
                    * sum(probabilities[expert] for expert in selected)
                    / self.top_k,
                    tokens,
                ),
                f"{prefix}tokens_dropped": (
                    float(max(0, tokens - capacity)),
                    1,
                ),
            }
            for expert, probability in enumerate(probabilities):
                values.update(
                    {
                        f"{prefix}expert_fraction_expert_{expert}": (
                            float(expert in selected) / self.top_k,
                            tokens,
                        ),
                        f"{prefix}mean_router_prob_expert_{expert}": (
                            probability,
                            tokens,
                        ),
                        f"{prefix}capacity_overflow_expert_{expert}": (
                            float(
                                max(0, tokens - capacity)
                                if expert in selected
                                else 0
                            ),
                            1,
                        ),
                    }
                )
            for name, value in values.items():
                by_epoch = self.expected.setdefault(name, {})
                by_epoch.setdefault(epoch, []).append(value)

    @override
    def on_train_batch_start(
        self,
        trainer: Trainer,
        pl_module: LightningModule,
        batch: Sequence[Tensor],
        batch_idx: int,
    ) -> None:
        self._prepare(
            module=pl_module,
            batch=batch,
            stage="train",
            epoch=trainer.current_epoch,
            batch_idx=batch_idx,
        )

    @override
    def on_validation_batch_start(
        self,
        trainer: Trainer,
        pl_module: LightningModule,
        batch: Sequence[Tensor],
        batch_idx: int,
        dataloader_idx: int = 0,
    ) -> None:
        self._prepare(
            module=pl_module,
            batch=batch,
            stage="val",
            epoch=trainer.current_epoch,
            batch_idx=batch_idx,
        )

    @override
    def on_test_batch_start(
        self,
        trainer: Trainer,
        pl_module: LightningModule,
        batch: Sequence[Tensor],
        batch_idx: int,
        dataloader_idx: int = 0,
    ) -> None:
        self._prepare(
            module=pl_module,
            batch=batch,
            stage="test",
            epoch=trainer.current_epoch,
            batch_idx=batch_idx,
        )


@pytest.mark.parametrize(
    argnames=("top_k", "weight"),
    argvalues=[(1, 0.0), (2, 0.2)],
    ids=["top1-no-auxiliary", "top2-with-auxiliary"],
)
def test_moe_epoch_metrics_round_trip_through_sqlite(
    device: torch.device,
    tmp_path: Path,
    resolved_config: dict[str, JsonValue],
    weight: float,
    top_k: int,
) -> None:
    torch.manual_seed(seed=4)
    module = make_balanced_loss_module(device=device, weight=weight, lr=1e-30)
    if top_k != 1:
        module.model = make_small_moe_vit(device=device, top_k=top_k)
    reference = RoutingTrackingReference(top_k=top_k)
    logger = make_logger(tmp_path=tmp_path, resolved_config=resolved_config)
    run_id = get_run_id(logger=logger)
    trainer = make_trainer(
        device=device,
        tmp_path=tmp_path,
        epochs=2,
        callbacks=[reference],
        logger=logger,
        log_every_n_steps=1,
    )
    train_loader = make_loader(device=device, labels=[0, 1, 2, 0, 1])
    val_loader = make_loader(device=device, labels=[2, 1, 0, 2])
    with loader_advisory(stage="train"):
        trainer.fit(
            model=module,
            train_dataloaders=train_loader,
            val_dataloaders=val_loader,
        )
    # Fit must not emit test-stage metrics.
    assert not any(
        name.startswith("test_")
        for name in logger.experiment.get_run(run_id=run_id).data.metrics
    )
    with loader_advisory(stage="test"):
        trainer.test(
            model=module,
            dataloaders=make_loader(
                device=device, labels=[1, 2, 0, 1, 2, 0, 1]
            ),
            verbose=False,
        )

    # Reopen storage with a fresh client, not Lightning's callback caches.
    client = MlflowClient(
        tracking_uri=f"sqlite:///{tmp_path / 'metadata' / 'mlflow.db'}"
    )
    run = client.get_run(run_id=run_id)
    routing_names = {
        name for name in run.data.metrics if "_moe_layer_" in name
    }
    assert routing_names == set(reference.expected)
    assert len(routing_names) == 3 * 2 * (3 * 3 + 3)
    for name, epochs in reference.expected.items():
        history = client.get_metric_history(run_id=run_id, key=name)
        assert len(history) == len(epochs)
        expected: list[float] = []
        for samples in epochs.values():
            total = math.fsum(value * count for value, count in samples)
            is_count = "tokens_dropped" in name or "capacity_overflow" in name
            expected.append(
                total
                if is_count
                else total / sum(count for _, count in samples)
            )
        torch.testing.assert_close(
            actual=torch.tensor(
                data=[item.value for item in history], device=device
            ),
            expected=torch.tensor(data=expected, device=device),
        )
        if name.startswith(("train_", "val_")):
            assert history[0].step < history[1].step
    for stage in ("train", "val", "test"):
        assert f"{stage}_loss" in run.data.metrics
        assert f"{stage}_accuracy" in run.data.metrics
    assert ("train_aux_loss" in run.data.metrics) == (weight > 0.0)
    assert ("train_classification_loss" in run.data.metrics) == (weight > 0.0)
    assert not {"val_aux_loss", "test_aux_loss"} & run.data.metrics.keys()


def test_dense_evaluation_logs_only_classification_to_sqlite(
    module: ClassificationModule,
    device: torch.device,
    tmp_path: Path,
    resolved_config: dict[str, JsonValue],
) -> None:
    logger = make_logger(tmp_path=tmp_path, resolved_config=resolved_config)
    trainer = make_trainer(device=device, tmp_path=tmp_path, logger=logger)
    loader = make_loader(device=device, labels=[0, 1, 2, 1])
    with loader_advisory(stage="test"):
        trainer.test(model=module, dataloaders=loader, verbose=False)
    client = MlflowClient(
        tracking_uri=f"sqlite:///{tmp_path / 'metadata' / 'mlflow.db'}"
    )
    run = client.get_run(run_id=get_run_id(logger=logger))
    assert set(run.data.metrics) == {
        "test_loss",
        "test_accuracy",
        "epoch",
    }


def test_training_error_marks_run_failed(
    module: ClassificationModule,
    device: torch.device,
    tmp_path: Path,
    resolved_config: dict[str, JsonValue],
) -> None:
    logger = make_logger(tmp_path=tmp_path, resolved_config=resolved_config)
    run_id = get_run_id(logger=logger)
    trainer = make_trainer(
        device=device,
        tmp_path=tmp_path,
        epochs=2,
        logger=logger,
        log_every_n_steps=1,
    )
    loader = DataLoader(
        dataset=TensorDataset(
            torch.zeros(size=(3, 1, 4, 4), device=device),
            torch.zeros(size=(3,), dtype=torch.long, device=device),
        ),
        batch_size=3,
    )
    with (
        loader_advisory(stage="train"),
        pytest.raises(ValueError, match="Expected channels 3, got 1"),
    ):
        trainer.fit(
            model=module, train_dataloaders=loader, val_dataloaders=loader
        )
    assert logger.experiment.get_run(run_id=run_id).info.status == "FAILED"


@pytest.mark.parametrize(argnames="interrupt_epoch", argvalues=[0, 1])
def test_keyboard_interrupt_marks_run_killed(
    module: ClassificationModule,
    device: torch.device,
    tmp_path: Path,
    resolved_config: dict[str, JsonValue],
    interrupt_epoch: int,
) -> None:
    # Lightning used to classify intentional Ctrl+C as a failed training run.
    logger = make_logger(tmp_path=tmp_path, resolved_config=resolved_config)
    run_id = get_run_id(logger=logger)
    checkpoint = tmp_path / "checkpoints" / "selected.ckpt"

    class InterruptTraining(Callback):
        @override
        def on_train_epoch_start(
            self, trainer: Trainer, pl_module: LightningModule
        ) -> None:
            if trainer.current_epoch == interrupt_epoch:
                raise KeyboardInterrupt

    with device_advisories(device=device):
        trainer = Trainer(
            accelerator=device.type,
            devices=1,
            default_root_dir=tmp_path,
            max_epochs=2,
            num_sanity_val_steps=0,
            logger=logger,
            log_every_n_steps=1,
            callbacks=[
                MLFlowInterruptCallback(),
                InterruptTraining(),
                ModelCheckpoint(
                    dirpath=checkpoint.parent,
                    filename=checkpoint.stem,
                    monitor="val_accuracy",
                    mode="max",
                    save_top_k=1,
                    save_on_train_epoch_end=False,
                    enable_version_counter=False,
                    auto_insert_metric_name=False,
                ),
            ],
            enable_progress_bar=False,
            enable_model_summary=False,
        )
    handler = signal.getsignal(signalnum=signal.SIGINT)
    try:
        with (
            loader_advisory(stage="train"),
            pytest.raises(expected_exception=SystemExit) as exit_info,
        ):
            trainer.fit(
                model=module,
                train_dataloaders=make_loader(device=device, labels=[0, 1, 2]),
                val_dataloaders=make_loader(device=device, labels=[0, 0, 1]),
            )
    finally:
        # Lightning ignores further Ctrl+C during teardown; restore pytest.
        signal.signal(signalnum=signal.SIGINT, handler=handler)
    assert exit_info.value.code == 1
    assert logger.experiment.get_run(run_id=run_id).info.status == "KILLED"
    assert checkpoint.exists() == (interrupt_epoch == 1)
    if interrupt_epoch == 1:
        destination = tmp_path / "retrieved"
        destination.mkdir()
        downloaded = logger.experiment.download_artifacts(
            run_id=run_id,
            path="selected/selected.ckpt",
            dst_path=str(object=destination),
        )
        assert Path(downloaded).read_bytes() == checkpoint.read_bytes()


@pytest.mark.parametrize(
    argnames="symlinked_component", argvalues=["database", "artifacts"]
)
def test_deferred_publication_rejects_storage_symlink_escape(
    tmp_path: Path,
    resolved_config: dict[str, JsonValue],
    symlinked_component: str,
) -> None:
    # Regression: a storage entry must not redirect outside its tracking store.
    tracking_directory = tmp_path / "tracking"
    tracking_directory.mkdir()
    if symlinked_component == "database":
        database_path = tmp_path / "external" / "mlflow.db"
        artifact_root = tracking_directory / "artifacts"
    else:
        database_path = tracking_directory / "mlflow.db"
        artifact_root = tmp_path / "external-artifacts"
    tracking_logger = build_mlflow_logger(
        database_path=database_path,
        artifact_root=artifact_root,
        experiment_name="deferred-publication",
        run_name="symlink-test",
        repository_path=_REPOSITORY_PATH,
        resolved_config=resolved_config,
    )
    run_id = get_run_id(logger=tracking_logger)
    if symlinked_component == "database":
        (tracking_directory / "mlflow.db").symlink_to(target=database_path)
    else:
        (tracking_directory / "artifacts").symlink_to(
            target=artifact_root, target_is_directory=True
        )

    with pytest.raises(ValueError, match="symlink"):
        DeferredPublicationMLFlowLogger(
            tracking_directory=tracking_directory, run_id=run_id
        )

    run = tracking_logger.experiment.get_run(run_id=run_id)
    assert run.info.status == "RUNNING"
    assert "storage_protocol" not in run.data.tags


def test_deferred_publication_rejects_another_runs_artifact_directory(
    tmp_path: Path, resolved_config: dict[str, JsonValue]
) -> None:
    # Regression: runs must not publish into each other's artifact directories.
    tracking_directory = tmp_path / "tracking"
    tracking_logger = build_mlflow_logger(
        database_path=tracking_directory / "mlflow.db",
        artifact_root=tracking_directory / "artifacts",
        experiment_name="deferred-publication",
        run_name="first-run",
        repository_path=_REPOSITORY_PATH,
        resolved_config=resolved_config,
    )
    first_id = get_run_id(logger=tracking_logger)
    second_logger = build_mlflow_logger(
        database_path=tracking_directory / "mlflow.db",
        artifact_root=tracking_directory / "artifacts",
        experiment_name="deferred-publication",
        run_name="second-run",
        repository_path=_REPOSITORY_PATH,
        resolved_config=resolved_config,
    )
    second_id = get_run_id(logger=second_logger)
    first_uri = tracking_logger.experiment.get_run(
        run_id=first_id
    ).info.artifact_uri
    database_path = tracking_directory / "mlflow.db"
    with (
        closing(sqlite3.connect(database=database_path)) as database,
        database,
    ):
        changed = database.execute(
            "UPDATE runs SET artifact_uri = ? WHERE run_uuid = ?",
            (first_uri, second_id),
        ).rowcount
    assert changed == 1

    with pytest.raises(ValueError, match="artifact location"):
        DeferredPublicationMLFlowLogger(
            tracking_directory=tracking_directory, run_id=second_id
        )

    second_run = second_logger.experiment.get_run(run_id=second_id)
    assert second_run.info.status == "RUNNING"
    assert "storage_protocol" not in second_run.data.tags


def test_tracking_uris_preserve_reserved_path_characters(
    tmp_path: Path, resolved_config: dict[str, JsonValue]
) -> None:
    # Regression: a URL query character must not redirect SQLite to a sibling.
    tracking_directory = tmp_path / "tracking?query#fragment"
    artifact_root = tracking_directory / "artifacts"
    artifact_root.mkdir(parents=True)
    database_path = tracking_directory / "mlflow.db"
    tracking_uri = (
        f"sqlite:///{quote(string=database_path.as_posix(), safe='/')}"
    )
    client = MlflowClient(tracking_uri=tracking_uri)
    experiment_id = client.create_experiment(
        name="reserved-path",
        artifact_location=artifact_root.as_uri(),
    )
    run = client.create_run(experiment_id=experiment_id)
    run_id = run.info.run_id
    assert database_path.is_file()
    assert not (tmp_path / "tracking").exists()

    DeferredPublicationMLFlowLogger(
        tracking_directory=tracking_directory, run_id=run_id
    )
    assert client.get_run(run_id=run_id).data.tags["storage_protocol"] == (
        "staged-v1"
    )

    tracking_logger = build_mlflow_logger(
        database_path=database_path,
        artifact_root=artifact_root,
        experiment_name="reserved-path",
        run_name="native-run",
        repository_path=_REPOSITORY_PATH,
        resolved_config=resolved_config,
    )
    native_run_id = get_run_id(logger=tracking_logger)
    assert client.get_run(run_id=native_run_id).info.status == "RUNNING"
    assert not (tmp_path / "tracking").exists()
