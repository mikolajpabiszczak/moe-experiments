import json
import re
import shutil
import subprocess
from collections.abc import Callable, Iterator
from contextlib import contextmanager
from copy import deepcopy
from dataclasses import dataclass
from io import StringIO
from itertools import islice
from pathlib import Path
from typing import override
from urllib.parse import unquote, urlparse

import pytest
import torch
import yaml
from lightning.pytorch import Callback, LightningModule, Trainer
from loguru import logger as loguru_logger
from mlflow.tracking.client import MlflowClient
from torch.nn import functional as F
from torchvision.transforms import v2
from typer.testing import CliRunner

from moe_experiments.cli import app
from moe_experiments.config.experiment import ExperimentConfig
from moe_experiments.config.loader import load_config
from moe_experiments.data.datamodule import CIFAR100DataModule
from moe_experiments.data.split import create_split, load_split, save_split
from moe_experiments.models.vit import ViT
from moe_experiments.training.entrypoint import train
from moe_experiments.training.fingerprint import compute_fingerprint
from moe_experiments.training.module import ClassificationModule
from tests.data.conftest import CifarArchive
from tests.data.conftest import cifar_archive as cifar_archive
from tests.data.test_datamodule import DatasetBoundary
from tests.data.test_datamodule import dataset_boundary as dataset_boundary
from tests.training.conftest import (
    create_clean_repository,
    device_advisories,
    loader_advisory,
    unattached_logging,
)
from tests.training.test_tracking import (
    capture_sqlalchemy_deprecation as capture_sqlalchemy_deprecation,
)

_ROOT: Path = Path(__file__).resolve().parents[2]


def published_best_checkpoint(
    *, client: MlflowClient, run_id: str, destination: Path
) -> Path:
    destination.mkdir(parents=True, exist_ok=True)
    record_path = Path(
        client.download_artifacts(run_id=run_id, path="recovery/best.json")
    )
    record = json.loads(s=record_path.read_text(encoding="utf-8"))
    return Path(
        client.download_artifacts(
            run_id=run_id,
            path=record["checkpoint"],
            dst_path=str(object=destination),
        )
    )


def test_soft_auxiliary_training_rejected_before_side_effects(
    tmp_path: Path,
) -> None:
    # Regression: unsupported soft balancing must not be silently ignored.
    recipe = tmp_path / "soft.yaml"
    recipe.write_text(
        data=yaml.safe_dump(
            data={
                "name": "soft",
                "seed": 1,
                "model": {
                    "moe": {
                        "num_experts": 4,
                        "expert_hidden_dim": 16,
                        "routing_mode": "soft_moe",
                        "k_target": 1.0,
                        "alpha_start": 1.0,
                        "alpha_end": 2.0,
                        "tau": 0.0,
                        "hard_threshold_coeff": 1.0,
                    }
                },
            }
        ),
        encoding="utf-8",
    )
    with pytest.raises(
        expected_exception=ValueError, match=r"soft_moe.*aux_loss_weight"
    ):
        train(
            config=recipe,
            root=tmp_path / "missing-data",
            split=tmp_path / "missing-split.json",
            tracking_directory=tmp_path / "tracking",
            experiment_name="soft",
            repository=tmp_path / "repository",
        )
    assert sorted(path.name for path in tmp_path.iterdir()) == ["soft.yaml"]


@dataclass
class EpochState:
    epoch: int
    global_step: int
    model: dict[str, torch.Tensor]
    optimizer: dict[str, object]
    scheduler: dict[str, object]


class EpochReference(Callback):
    def __init__(self) -> None:
        self.states: list[EpochState] = []

    @override
    def on_validation_end(
        self, trainer: Trainer, pl_module: LightningModule
    ) -> None:
        self.states.append(
            EpochState(
                epoch=trainer.current_epoch,
                global_step=trainer.global_step,
                model=deepcopy(x=pl_module.state_dict()),
                optimizer=deepcopy(x=trainer.optimizers[0].state_dict()),
                scheduler=deepcopy(
                    x=trainer.lr_scheduler_configs[0].scheduler.state_dict()
                ),
            )
        )


@pytest.fixture
def epoch_states() -> Iterator[list[list[EpochState]]]:
    states: list[list[EpochState]] = []

    def build() -> EpochReference:
        reference = EpochReference()
        states.append(reference.states)
        return reference

    with attach_training_callback(factory=build):
        yield states


@contextmanager
def attach_training_callback(
    *, factory: Callable[[], Callback]
) -> Iterator[None]:
    previous = ClassificationModule.configure_callbacks

    def configure_callbacks(self: ClassificationModule) -> list[Callback]:
        existing = previous(self=self)
        callbacks = (
            [existing] if isinstance(existing, Callback) else list(existing)
        )
        return [*callbacks, factory()]

    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(
            target=ClassificationModule,
            name="configure_callbacks",
            value=configure_callbacks,
        )
        yield


def test_callback_attachment_composes_and_restores_after_exception(
    module: ClassificationModule, monkeypatch: pytest.MonkeyPatch
) -> None:
    existing = Callback()
    outer = Callback()
    inner = Callback()

    def configure_callbacks(self: ClassificationModule) -> Callback:
        return existing

    monkeypatch.setattr(
        target=ClassificationModule,
        name="configure_callbacks",
        value=configure_callbacks,
    )

    def fail_attachment() -> None:
        with attach_training_callback(factory=lambda: inner):
            assert module.configure_callbacks() == [existing, outer, inner]
            raise RuntimeError("attachment failed")

    with attach_training_callback(factory=lambda: outer):
        assert module.configure_callbacks() == [existing, outer]
        with pytest.raises(
            expected_exception=RuntimeError, match="attachment"
        ):
            fail_attachment()
        assert module.configure_callbacks() == [existing, outer]

    assert ClassificationModule.configure_callbacks is configure_callbacks
    assert module.configure_callbacks() is existing


def assert_selected_state(*, checkpoint: Path, expected: EpochState) -> None:
    saved = torch.load(f=checkpoint, weights_only=True)
    assert saved["epoch"] == expected.epoch
    assert saved["global_step"] == expected.global_step
    for key, reference in (
        ("state_dict", expected.model),
        ("optimizer_states", [expected.optimizer]),
        ("lr_schedulers", [expected.scheduler]),
    ):
        torch.testing.assert_close(
            actual=saved[key], expected=reference, rtol=0.0, atol=0.0
        )


def selected_epoch(*, client: MlflowClient, run_id: str) -> int:
    history = client.get_metric_history(run_id=run_id, key="val_accuracy")
    # max retains the first occurrence, independently of callback state.
    return max(range(len(history)), key=lambda index: history[index].value)


@pytest.fixture
def arguments(
    tmp_path: Path, device: torch.device, cifar_archive: CifarArchive
) -> list[str]:
    shutil.copytree(
        src=cifar_archive.source / "cifar-100-python",
        dst=cifar_archive.root / "cifar-100-python",
    )
    split_path = tmp_path / "split.json"
    save_split(
        split=create_split(train_size=45000, val_size=5000, split_seed=42),
        path=split_path,
    )
    recipe = ExperimentConfig.model_validate(
        obj={
            "name": "entrypoint-test",
            "seed": 7,
            "model": {
                "patch_size": 16,
                "d_model": 8,
                "num_layers": 1,
                "num_heads": 2,
                "ffn_hidden_dim": 16,
            },
            "data": {"batch_size": 2},
            "optim": {
                "epochs": 2,
                "warmup_epochs": 1,
                "gradient_clip_val": 0.01,
                "accumulate_grad_batches": 2,
            },
            "runtime": {
                "device": device.type,
                "log_every_n_steps": 1,
                "limit_train_batches": 3,
                "limit_val_batches": 2,
            },
        }
    )
    config_path = tmp_path / "recipe.yaml"
    config_path.write_text(
        data=yaml.safe_dump(data=recipe.model_dump(mode="json")),
        encoding="utf-8",
    )
    repository = create_clean_repository(repository=tmp_path / "repository")
    return [
        "--config",
        str(object=config_path),
        "--root",
        str(object=cifar_archive.root),
        "--split",
        str(object=split_path),
        "--tracking-dir",
        str(object=tmp_path / "tracking"),
        "--experiment-name",
        "entrypoint-tests",
        "--repository",
        str(object=repository),
    ]


def make_model(*, device: torch.device) -> ViT:
    with device:
        return ViT(
            image_size=32,
            patch_size=16,
            in_channels=3,
            num_classes=100,
            d_model=8,
            num_layers=1,
            num_heads=2,
            ffn_hidden_dim=16,
            dropout=0.0,
            attention_dropout=0.0,
            cls_init_std=0.02,
        )


def invoke(
    *,
    arguments: list[str],
    device: torch.device,
    expect_mps_determinism_warnings: bool = False,
) -> str:
    previous_determinism = torch.are_deterministic_algorithms_enabled()
    previous_warn_only = torch.is_deterministic_algorithms_warn_only_enabled()
    previous_benchmark = torch.backends.cudnn.benchmark
    try:
        with (
            device_advisories(
                device=device,
                allow_mps_determinism_warnings=expect_mps_determinism_warnings,
            ),
            loader_advisory(stage="train"),
        ):
            result = CliRunner().invoke(app=app, args=["train", *arguments])
    finally:
        torch.use_deterministic_algorithms(
            mode=previous_determinism, warn_only=previous_warn_only
        )
        torch.backends.cudnn.benchmark = previous_benchmark
    assert result.exit_code == 0, (result.output, result.exception)
    return result.output


def test_real_cli_seeds_trains_logs_and_reloads(
    arguments: list[str],
    dataset_boundary: DatasetBoundary,
    device: torch.device,
    tmp_path: Path,
    epoch_states: list[list[EpochState]],
) -> None:
    epsilon = 0.1
    autoaugment = True
    config_path = tmp_path / "recipe.yaml"
    values = yaml.safe_load(stream=config_path.read_text(encoding="utf-8"))
    values["optim"]["label_smoothing"] = epsilon
    values["data"]["autoaugment"] = autoaugment
    config_path.write_text(data=yaml.safe_dump(data=values), encoding="utf-8")
    torch.manual_seed(seed=7)
    expected_initial = make_model(device=device).state_dict()
    observed: list[ClassificationModule] = []
    norms: list[float] = []

    def observe(module: torch.nn.Module, inputs: tuple[object, ...]) -> None:
        if isinstance(module, ClassificationModule) and not observed:
            for name, value in module.model.state_dict().items():
                torch.testing.assert_close(
                    actual=value, expected=expected_initial[name]
                )
            trainer = module.trainer
            assert trainer.max_epochs == 2
            assert trainer.accumulate_grad_batches == 2
            assert trainer.gradient_clip_val == 0.01
            assert trainer.gradient_clip_algorithm == "norm"
            assert trainer.limit_train_batches == 3
            assert trainer.limit_val_batches == 2
            assert trainer.precision == "32-true"
            assert module.device.type == device.type
            assert hasattr(trainer, "datamodule")
            data_module = trainer.datamodule
            assert isinstance(data_module, CIFAR100DataModule)
            assert data_module.train_dataset is not None
            dataset = data_module.train_dataset.dataset
            assert hasattr(dataset, "transform")
            train_transform = dataset.transform
            assert isinstance(train_transform, v2.Compose)
            assert (
                any(
                    isinstance(operation, v2.AutoAugment)
                    for operation in train_transform.transforms
                )
                is autoaugment
            )
            observed.append(module)

            def record_norm(
                optimizer: torch.optim.Optimizer,
                args: tuple[object, ...],
                kwargs: dict[str, object],
            ) -> None:
                norms.append(
                    torch.stack(
                        tensors=[
                            parameter.grad.norm()
                            for parameter in module.parameters()
                            if parameter.grad is not None
                        ]
                    )
                    .norm()
                    .item()
                )

            trainer.optimizers[0].register_step_post_hook(hook=record_norm)

    handle = torch.nn.modules.module.register_module_forward_pre_hook(
        hook=observe
    )
    try:
        output = invoke(arguments=arguments, device=device)
    finally:
        handle.remove()
    assert dataset_boundary.calls == [True, True]
    assert re.search(pattern=r"Epoch 1/1.*3/3", string=output)
    assert "ViT" in output
    assert "Trainable params" in output
    assert "Total params" in output
    assert len(norms) == 4
    assert all(0.0 < norm <= 0.010001 for norm in norms)
    client = MlflowClient(
        tracking_uri=f"sqlite:///{tmp_path / 'tracking' / 'mlflow.db'}"
    )
    experiment = client.get_experiment_by_name(name="entrypoint-tests")
    assert experiment is not None
    runs = client.search_runs(experiment_ids=[experiment.experiment_id])
    assert len(runs) == 1
    run = runs[0]
    assert run.info.status == "FINISHED"
    checkpoint = published_best_checkpoint(
        client=client,
        run_id=run.info.run_id,
        destination=tmp_path / "retrieved",
    )
    state = torch.load(f=checkpoint, map_location=device, weights_only=True)
    assert (
        state["optimizer_states"][0]["param_groups"][0]["weight_decay"] == 0.05
    )
    assert not (tmp_path / "checkpoints").exists()
    assert not (tmp_path / "tracking" / "staging" / run.info.run_id).exists()
    observed[0].to(device=device)
    assert any(
        not torch.equal(input=value, other=expected_initial[name])
        for name, value in observed[0].model.state_dict().items()
    )
    restored = ClassificationModule.load_from_checkpoint(
        checkpoint_path=checkpoint,
        model=make_model(device=device),
        alpha_start=None,
        alpha_end=None,
        lr=0.0003,
        weight_decay=0.05,
        betas=(0.9, 0.999),
        eps=1e-8,
        warmup_epochs=1,
        min_lr=1e-6,
        label_smoothing=epsilon,
        map_location=device,
        weights_only=True,
    )
    assert len(epoch_states[0]) == 2
    assert epoch_states[0][-1].global_step == 4
    best = epoch_states[0][
        selected_epoch(client=client, run_id=run.info.run_id)
    ]
    assert_selected_state(checkpoint=checkpoint, expected=best)
    observed[0].load_state_dict(state_dict=best.model)
    observed[0].eval()
    restored.to(device=device).eval()
    images = torch.zeros(size=(2, 3, 32, 32), device=device)
    with torch.no_grad():
        torch.testing.assert_close(
            actual=restored(x=images), expected=observed[0](x=images)
        )
    assert {
        "train_loss",
        "train_accuracy",
        "val_loss",
        "val_accuracy",
        "lr-AdamW",
    } <= run.data.metrics.keys()
    assert "test_accuracy" not in run.data.metrics
    downloaded = client.download_artifacts(
        run_id=run.info.run_id, path="config/resolved.json"
    )
    assert json.loads(s=Path(downloaded).read_text(encoding="utf-8")) == (
        yaml.safe_load(
            stream=(tmp_path / "recipe.yaml").read_text(encoding="utf-8")
        )
    )
    trained = observed[0]
    trained.trainer = None
    targets = torch.zeros(size=(2,), dtype=torch.int64, device=device)
    logits = trained(x=images)
    expected = F.cross_entropy(
        input=logits, target=targets, label_smoothing=0.1
    )
    with unattached_logging():
        actual = trained.training_step(batch=[images, targets], batch_idx=0)
    torch.testing.assert_close(actual=actual, expected=expected)


def test_verified_match_skips_and_missing_artifact_does_not_retrain(
    arguments: list[str],
    dataset_boundary: DatasetBoundary,
    device: torch.device,
    tmp_path: Path,
    epoch_states: list[list[EpochState]],
) -> None:
    invoke(arguments=arguments, device=device)
    client = MlflowClient(
        tracking_uri=f"sqlite:///{tmp_path / 'tracking' / 'mlflow.db'}"
    )
    experiment = client.get_experiment_by_name(name="entrypoint-tests")
    assert experiment is not None
    runs = client.search_runs(experiment_ids=[experiment.experiment_id])
    assert len(runs) == 1
    run = runs[0]

    skipped_output = StringIO()
    handler = loguru_logger.add(
        sink=skipped_output, format="{level} {message}"
    )
    try:
        invoke(arguments=arguments, device=device)
        skipped_messages = skipped_output.getvalue()
    finally:
        loguru_logger.remove(handler_id=handler)

    assert run.info.run_id in skipped_messages
    assert run.data.tags["fingerprint"] in skipped_messages
    assert (
        len(client.search_runs(experiment_ids=[experiment.experiment_id])) == 1
    )
    assert len(epoch_states) == 1

    artifact_directory = Path(
        unquote(string=urlparse(url=run.info.artifact_uri).path)
    )
    manifest = artifact_directory / "publication" / "manifest.json"
    manifest.unlink()
    result = CliRunner().invoke(app=app, args=["train", *arguments])

    assert result.exit_code != 0
    assert "manifest" in str(result.exception).lower()
    assert (
        len(client.search_runs(experiment_ids=[experiment.experiment_id])) == 1
    )
    assert len(epoch_states) == 1


def test_changed_configuration_starts_a_distinct_training_attempt(
    arguments: list[str],
    dataset_boundary: DatasetBoundary,
    device: torch.device,
    tmp_path: Path,
    epoch_states: list[list[EpochState]],
) -> None:
    invoke(arguments=arguments, device=device)
    config_path = tmp_path / "recipe.yaml"
    values = yaml.safe_load(stream=config_path.read_text(encoding="utf-8"))
    values["seed"] = 8
    config_path.write_text(data=yaml.safe_dump(data=values), encoding="utf-8")

    invoke(arguments=arguments, device=device)

    client = MlflowClient(
        tracking_uri=f"sqlite:///{tmp_path / 'tracking' / 'mlflow.db'}"
    )
    experiment = client.get_experiment_by_name(name="entrypoint-tests")
    assert experiment is not None
    runs = client.search_runs(experiment_ids=[experiment.experiment_id])
    assert len(runs) == 2
    assert all(run.info.status == "FINISHED" for run in runs)
    assert len({run.data.tags["fingerprint"] for run in runs}) == 2
    assert len(epoch_states) == 2


def test_new_attempt_cannot_override_an_incomplete_match(
    arguments: list[str],
    dataset_boundary: DatasetBoundary,
    cifar_archive: CifarArchive,
    tmp_path: Path,
) -> None:
    tracking_directory = tmp_path / "tracking"
    artifact_root = tracking_directory / "artifacts"
    artifact_root.mkdir(parents=True)
    client = MlflowClient(
        tracking_uri=f"sqlite:///{tracking_directory / 'mlflow.db'}"
    )
    experiment_id = client.create_experiment(
        name="entrypoint-tests", artifact_location=artifact_root.as_uri()
    )
    config = load_config(path=tmp_path / "recipe.yaml")
    split = load_split(path=tmp_path / "split.json")
    repository = Path(arguments[arguments.index("--repository") + 1])
    fingerprint = compute_fingerprint(
        config=config,
        split=split,
        data_root=cifar_archive.root,
        repository=repository,
    )
    incomplete = client.create_run(
        experiment_id=experiment_id,
        tags={
            "fingerprint": fingerprint.digest,
            "fingerprint_schema_version": "2",
            "storage_protocol": "staged-v1",
            "publication_state": "pending",
        },
    )
    arguments.append("--new-attempt")

    result = CliRunner().invoke(app=app, args=["train", *arguments])

    assert result.exit_code != 0
    assert isinstance(result.exception, ValueError)
    assert "incomplete" in str(result.exception).lower()
    assert (
        client.get_run(run_id=incomplete.info.run_id).info.status == "RUNNING"
    )
    assert len(client.search_runs(experiment_ids=[experiment_id])) == 1


@pytest.mark.parametrize(
    argnames="soft", argvalues=[False, True], ids=["top2", "soft-learned"]
)
def test_real_moe_cli_trains_logs_and_reloads(
    arguments: list[str],
    dataset_boundary: DatasetBoundary,
    device: torch.device,
    tmp_path: Path,
    epoch_states: list[list[EpochState]],
    soft: bool,
) -> None:
    top_k = 1 if soft else 2
    config_path = tmp_path / "recipe.yaml"
    values = yaml.safe_load(stream=config_path.read_text(encoding="utf-8"))
    values["model"]["moe"] = {
        "num_experts": 3,
        "expert_hidden_dim": 7,
        "top_k": top_k,
        "capacity_factor": 0.75,
        "aux_loss_weight": 0.0 if soft else 0.01,
    }
    if soft:
        values["model"]["num_layers"] = 2
        values["model"]["moe"].update(
            routing_mode="soft_moe",
            k_target=1.25,
            alpha_start=4.0,
            alpha_end=1.0,
            tau=0.75,
            hard_threshold_coeff=2.0,
            learn_k=True,
        )
    config_path.write_text(data=yaml.safe_dump(data=values), encoding="utf-8")
    observed: list[ClassificationModule] = []
    initial: dict[str, torch.Tensor] = {}

    def observe(
        module: torch.nn.Module,
        name: str,
        child: torch.nn.Module | None,
    ) -> None:
        if (
            isinstance(module, ClassificationModule)
            and name == "model"
            and isinstance(child, ViT)
            and not observed
        ):
            observed.append(module)
            initial.update(
                {
                    name: tensor.detach().clone()
                    for name, tensor in child.state_dict().items()
                }
            )

    handle = torch.nn.modules.module.register_module_module_registration_hook(
        hook=observe
    )
    try:
        invoke(
            arguments=arguments,
            device=device,
            expect_mps_determinism_warnings=True,
        )
    finally:
        handle.remove()
    assert dataset_boundary.calls == [True, True]
    client = MlflowClient(
        tracking_uri=f"sqlite:///{tmp_path / 'tracking' / 'mlflow.db'}"
    )
    experiment = client.get_experiment_by_name(name="entrypoint-tests")
    assert experiment is not None
    runs = client.search_runs(experiment_ids=[experiment.experiment_id])
    assert len(runs) == 1
    run = runs[0]
    assert run.info.status == "FINISHED"
    checkpoint = published_best_checkpoint(
        client=client,
        run_id=run.info.run_id,
        destination=tmp_path / "retrieved",
    )
    assert not (tmp_path / "checkpoints").exists()
    observed[0].to(device=device)
    final = observed[0].model.state_dict()
    assert not torch.equal(
        input=final["blocks.0.ffn.router.proj.weight"],
        other=initial["blocks.0.ffn.router.proj.weight"],
    )
    assert any(
        not torch.equal(input=value, other=initial[name])
        for name, value in final.items()
        if ".experts." in name
    )
    if soft:
        assert any(
            not torch.equal(input=value, other=initial[name])
            for name, value in final.items()
            if name.endswith(".router.eta")
        )
        assert observed[0].model.layer_expert_budgets().sum().item() == (
            pytest.approx(expected=2.5)
        )
    with device:
        model = ViT(
            image_size=32,
            patch_size=16,
            in_channels=3,
            num_classes=100,
            d_model=8,
            num_layers=2 if soft else 1,
            num_heads=2,
            ffn_hidden_dim=16,
            dropout=0.0,
            attention_dropout=0.0,
            cls_init_std=0.02,
            num_experts=3,
            expert_hidden_dim=7,
            capacity_factor=0.75,
            top_k=top_k,
            k_target=1.25 if soft else None,
            learn_k=soft,
            tau=0.75 if soft else None,
            hard_threshold_coeff=2.0 if soft else None,
        )
    restored = ClassificationModule.load_from_checkpoint(
        checkpoint_path=checkpoint,
        model=model,
        alpha_start=4.0 if soft else None,
        alpha_end=1.0 if soft else None,
        lr=0.0003,
        weight_decay=0.05,
        betas=(0.9, 0.999),
        eps=1e-8,
        warmup_epochs=1,
        min_lr=1e-6,
        label_smoothing=0.0,
        map_location=device,
        weights_only=True,
    )
    assert len(epoch_states[0]) == 2
    assert epoch_states[0][-1].global_step == 4
    best = epoch_states[0][
        selected_epoch(client=client, run_id=run.info.run_id)
    ]
    assert_selected_state(checkpoint=checkpoint, expected=best)
    if soft:
        assert restored.soft_alpha is not None
        assert restored.soft_alpha.item() == pytest.approx(
            expected=3.25 if best.epoch == 0 else 1.0
        )
    observed[0].load_state_dict(state_dict=best.model)
    observed[0].eval()
    restored.to(device=device).eval()
    images = torch.randn(size=(2, 3, 32, 32), device=device)
    with torch.no_grad():
        assert restored(x=images).shape == (2, 100)
        torch.testing.assert_close(
            actual=restored(x=images), expected=observed[0](x=images)
        )
    assert {
        "train_loss",
        "train_accuracy",
        "val_loss",
        "val_accuracy",
        "lr-AdamW",
    } <= run.data.metrics.keys()
    assert "test_accuracy" not in run.data.metrics
    downloaded = client.download_artifacts(
        run_id=run.info.run_id, path="config/resolved.json"
    )
    saved_moe = json.loads(s=Path(downloaded).read_text(encoding="utf-8"))[
        "model"
    ]["moe"]
    assert saved_moe == (
        values["model"]["moe"]
        if soft
        else {
            **values["model"]["moe"],
            "routing_mode": "top_k",
            "k_target": None,
            "alpha_start": None,
            "alpha_end": None,
            "tau": None,
            "hard_threshold_coeff": None,
            "learn_k": False,
        }
    )
    if soft:
        assert not any("aux_loss" in name for name in run.data.metrics)
        for layer in range(2):
            assert {
                f"{stage}_moe_layer_{layer}_{metric}"
                for stage in ("train", "val")
                for metric in (
                    "mean_active_experts",
                    "k",
                    "router_entropy",
                    "tokens_dropped",
                    "capacity_overflow_expert_0",
                )
            } <= run.data.metrics.keys()
        return
    assert {"train_classification_loss", "train_aux_loss"} <= (
        run.data.metrics.keys()
    )
    total = client.get_metric_history(run_id=run.info.run_id, key="train_loss")
    classification = client.get_metric_history(
        run_id=run.info.run_id, key="train_classification_loss"
    )
    auxiliary = client.get_metric_history(
        run_id=run.info.run_id, key="train_aux_loss"
    )
    assert len(total) == len(classification) == len(auxiliary) == 2
    for combined, task, balancing in zip(
        total, classification, auxiliary, strict=True
    ):
        assert combined.step == task.step == balancing.step
        assert balancing.value > 0.0
        assert combined.value == pytest.approx(
            expected=task.value + 0.01 * balancing.value
        )


@pytest.mark.parametrize(argnames="top_k", argvalues=[None, 1, 2])
def test_seed_67_replays_training_with_warning_only_determinism(
    arguments: list[str],
    dataset_boundary: DatasetBoundary,
    device: torch.device,
    tmp_path: Path,
    top_k: int | None,
    epoch_states: list[list[EpochState]],
) -> None:
    if device.type == "mps" and top_k is not None:
        pytest.xfail(
            reason=(
                "MPS MoE indexing/reduction lacks deterministic "
                "implementations; warning-only mode cannot guarantee "
                "exact replay"
            )
        )
    config_path = tmp_path / "recipe.yaml"
    values = yaml.safe_load(stream=config_path.read_text(encoding="utf-8"))
    values["seed"] = 67
    values["model"]["dropout"] = 0.2
    values["model"]["attention_dropout"] = 0.2
    if top_k is not None:
        values["model"]["moe"] = {
            "num_experts": 3,
            "expert_hidden_dim": 7,
            "top_k": top_k,
            "capacity_factor": 0.75,
            "aux_loss_weight": 0.01,
        }
    config_path.write_text(data=yaml.safe_dump(data=values), encoding="utf-8")
    initial: list[dict[str, torch.Tensor]] = []
    states: list[dict[str, torch.Tensor]] = []
    previous_determinism = torch.are_deterministic_algorithms_enabled()
    previous_warn_only = torch.is_deterministic_algorithms_warn_only_enabled()
    previous_benchmark = torch.backends.cudnn.benchmark

    def observe(
        module: torch.nn.Module,
        name: str,
        child: torch.nn.Module | None,
    ) -> None:
        if isinstance(module, ClassificationModule) and name == "model":
            assert isinstance(child, ViT)
            initial.append(
                {
                    key: tensor.detach().clone()
                    for key, tensor in child.state_dict().items()
                }
            )

    def check_policy(
        module: torch.nn.Module, inputs: tuple[object, ...]
    ) -> None:
        if isinstance(module, torch.nn.Linear):
            assert torch.are_deterministic_algorithms_enabled()
            assert torch.is_deterministic_algorithms_warn_only_enabled()
            assert not torch.backends.cudnn.benchmark

    registration = (
        torch.nn.modules.module.register_module_module_registration_hook(
            hook=observe
        )
    )
    forward = torch.nn.modules.module.register_module_forward_pre_hook(
        hook=check_policy
    )
    try:
        for replay in range(2):
            # Fresh attempts must seed themselves regardless of caller RNG
            # state.
            torch.rand(size=(replay + 1,), device=device)
            if replay == 1:
                arguments.append("--new-attempt")
            invoke(arguments=arguments, device=device)
    finally:
        registration.remove()
        forward.remove()
        torch.use_deterministic_algorithms(
            mode=previous_determinism, warn_only=previous_warn_only
        )
        torch.backends.cudnn.benchmark = previous_benchmark
    assert len(initial) == 2
    assert initial[0].keys() == initial[1].keys()
    for name, tensor in initial[0].items():
        torch.testing.assert_close(
            actual=tensor, expected=initial[1][name], rtol=0.0, atol=0.0
        )
    assert dataset_boundary.calls == [True, True, True, True]
    client = MlflowClient(
        tracking_uri=f"sqlite:///{tmp_path / 'tracking' / 'mlflow.db'}"
    )
    experiment = client.get_experiment_by_name(name="entrypoint-tests")
    assert experiment is not None
    runs = client.search_runs(experiment_ids=[experiment.experiment_id])
    assert len(runs) == 2
    assert all(run.info.status == "FINISHED" for run in runs)
    for replay, reference in enumerate(iterable=epoch_states):
        assert len(reference) == 2
        assert reference[-1].global_step == 4
        # search_runs returns newest first, unlike the capture list.
        run = runs[1 - replay]
        checkpoint = published_best_checkpoint(
            client=client,
            run_id=run.info.run_id,
            destination=tmp_path / f"replay-{replay}",
        )
        state = torch.load(
            f=checkpoint, map_location=device, weights_only=True
        )
        states.append(state["state_dict"])
        assert_selected_state(
            checkpoint=checkpoint,
            expected=reference[
                selected_epoch(client=client, run_id=run.info.run_id)
            ],
        )
    assert states[0].keys() == states[1].keys()
    for name, tensor in states[0].items():
        torch.testing.assert_close(
            actual=tensor, expected=states[1][name], rtol=0.0, atol=0.0
        )
    assert any(
        not torch.equal(input=tensor, other=states[0][f"model.{name}"])
        for name, tensor in initial[0].items()
    )
    assert runs[0].data.metrics.keys() == runs[1].data.metrics.keys()
    assert "test_accuracy" not in runs[0].data.metrics
    assert any("moe_layer" in key for key in runs[0].data.metrics) == (
        top_k is not None
    )
    for key in runs[0].data.metrics:
        histories = [
            [
                (metric.step, metric.value)
                for metric in client.get_metric_history(
                    run_id=run.info.run_id, key=key
                )
            ]
            for run in runs
        ]
        assert histories[0]
        assert histories[0] == histories[1], key
    for run in runs:
        downloaded = client.download_artifacts(
            run_id=run.info.run_id, path="config/resolved.json"
        )
        if top_k is not None:
            values["model"]["moe"].update(
                routing_mode="top_k",
                k_target=None,
                alpha_start=None,
                alpha_end=None,
                tau=None,
                hard_threshold_coeff=None,
                learn_k=False,
            )
        assert (
            json.loads(s=Path(downloaded).read_text(encoding="utf-8"))
            == values
        )


class ControlledValidation(Callback):
    def __init__(self, *, correct_epochs: tuple[bool, ...]) -> None:
        self.correct_epochs = correct_epochs
        self.expected_accuracies: list[float] = []
        self.expected_logits: list[torch.Tensor] = []

    @override
    def on_validation_epoch_start(
        self, trainer: Trainer, pl_module: LightningModule
    ) -> None:
        assert isinstance(pl_module, ClassificationModule)
        loader = trainer.val_dataloaders
        assert isinstance(loader, torch.utils.data.DataLoader)
        assert isinstance(trainer.limit_val_batches, int)
        labels = [
            int(label.item())
            for _, targets in islice(loader, trainer.limit_val_batches)
            for label in targets
        ]
        most_common = max(set(labels), key=labels.count)
        absent = next(
            label
            for label in range(pl_module.model.head.out_features)
            if label not in labels
        )
        correct = self.correct_epochs[trainer.current_epoch]
        predicted = most_common if correct else absent
        # Real logits produce high accuracy but worse loss on correct epochs.
        magnitude = 100.0 if correct else 0.1
        with torch.no_grad():
            pl_module.model.head.weight.zero_()
            pl_module.model.head.bias.zero_()
            pl_module.model.head.bias[predicted] = magnitude
        self.expected_accuracies.append(labels.count(predicted) / len(labels))
        self.expected_logits.append(pl_module.model.head.bias.detach().clone())


@pytest.mark.parametrize(
    argnames=("top_k", "correct_epochs", "best_epoch"),
    argvalues=[
        (None, (True, False, False), 0),
        (None, (False, True, False), 1),
        (None, (False, True, True), 1),
        (None, (True, True, True), 0),
        (2, (False, True, True), 1),
    ],
    ids=[
        "dense-worsening",
        "dense-improving-then-worsening",
        "dense-later-tie",
        "dense-all-tied",
        "top2-later-tie",
    ],
)
def test_cli_selects_best_accuracy_and_uploads_exact_checkpoint(
    arguments: list[str],
    dataset_boundary: DatasetBoundary,
    device: torch.device,
    tmp_path: Path,
    epoch_states: list[list[EpochState]],
    top_k: int | None,
    correct_epochs: tuple[bool, ...],
    best_epoch: int,
) -> None:
    values = yaml.safe_load(
        stream=(tmp_path / "recipe.yaml").read_text(encoding="utf-8")
    )
    values["optim"]["epochs"] = 3
    if top_k is not None:
        values["model"]["moe"] = {
            "num_experts": 3,
            "expert_hidden_dim": 7,
            "top_k": top_k,
            "capacity_factor": 0.75,
            "aux_loss_weight": 0.01,
        }
    (tmp_path / "recipe.yaml").write_text(
        data=yaml.safe_dump(data=values), encoding="utf-8"
    )
    control = ControlledValidation(correct_epochs=correct_epochs)
    with attach_training_callback(factory=lambda: control):
        invoke(
            arguments=arguments,
            device=device,
            expect_mps_determinism_warnings=top_k is not None,
        )
    assert dataset_boundary.calls == [True, True]
    assert len(epoch_states[0]) == 3
    assert epoch_states[0][-1].global_step == 6
    client = MlflowClient(
        tracking_uri=f"sqlite:///{tmp_path / 'tracking' / 'mlflow.db'}"
    )
    experiment = client.get_experiment_by_name(name="entrypoint-tests")
    assert experiment is not None
    runs = client.search_runs(experiment_ids=[experiment.experiment_id])
    assert len(runs) == 1
    run = runs[0]
    assert run.info.status == "FINISHED"
    checkpoint = published_best_checkpoint(
        client=client,
        run_id=run.info.run_id,
        destination=tmp_path / "retrieved",
    )
    assert_selected_state(
        checkpoint=checkpoint,
        expected=epoch_states[0][best_epoch],
    )
    assert not (tmp_path / "checkpoints").exists()
    assert not (tmp_path / "tracking" / "staging" / run.info.run_id).exists()
    assert "test_accuracy" not in run.data.metrics
    history = client.get_metric_history(
        run_id=run.info.run_id, key="val_accuracy"
    )
    assert [metric.value for metric in history] == pytest.approx(
        expected=control.expected_accuracies
    )
    assert selected_epoch(client=client, run_id=run.info.run_id) == best_epoch
    if not all(correct_epochs):
        losses = client.get_metric_history(
            run_id=run.info.run_id, key="val_loss"
        )
        assert losses[best_epoch].value > min(
            metric.value for metric in losses
        )
    best_path = Path(
        client.download_artifacts(
            run_id=run.info.run_id, path="recovery/best.json"
        )
    )
    best_record = json.loads(s=best_path.read_text(encoding="utf-8"))
    assert best_record["epoch"] == best_epoch
    assert best_record["val_accuracy"] == pytest.approx(
        expected=control.expected_accuracies[best_epoch]
    )
    assert best_record["checkpoint"].startswith("checkpoints/best-")
    latest_path = Path(
        client.download_artifacts(
            run_id=run.info.run_id, path="recovery/latest.json"
        )
    )
    latest_record = json.loads(s=latest_path.read_text(encoding="utf-8"))
    assert latest_record["epoch"] == 2
    assert latest_record["best"]["epoch"] == best_epoch
    manifest_path = Path(
        client.download_artifacts(
            run_id=run.info.run_id, path="publication/manifest.json"
        )
    )
    manifest = json.loads(s=manifest_path.read_text(encoding="utf-8"))
    assert best_record["checkpoint"] in manifest["files"]
    downloaded = checkpoint
    with device:
        model = ViT(
            image_size=32,
            patch_size=16,
            in_channels=3,
            num_classes=100,
            d_model=8,
            num_layers=1,
            num_heads=2,
            ffn_hidden_dim=16,
            dropout=0.0,
            attention_dropout=0.0,
            cls_init_std=0.02,
            num_experts=3 if top_k is not None else None,
            expert_hidden_dim=7 if top_k is not None else None,
            capacity_factor=0.75 if top_k is not None else None,
            top_k=top_k if top_k is not None else 1,
        )
    restored = ClassificationModule.load_from_checkpoint(
        checkpoint_path=downloaded,
        model=model,
        alpha_start=None,
        alpha_end=None,
        lr=0.0003,
        weight_decay=0.05,
        betas=(0.9, 0.999),
        eps=1e-8,
        warmup_epochs=1,
        min_lr=1e-6,
        label_smoothing=0.0,
        aux_loss_weight=0.01 if top_k is not None else 0.0,
        map_location=device,
        weights_only=True,
    )
    restored.to(device=device).eval()
    images = torch.zeros(size=(2, 3, 32, 32), device=device)
    with torch.no_grad():
        logits = restored(x=images)
    assert logits.shape == (2, 100)
    torch.testing.assert_close(
        actual=logits,
        expected=control.expected_logits[best_epoch].expand(size=(2, 100)),
    )


@pytest.mark.parametrize(
    argnames=("failure", "exception"),
    argvalues=[
        ("split", FileNotFoundError),
        ("data", RuntimeError),
        ("invalid_top_k", ValueError),
        ("dirty_repository", ValueError),
    ],
)
def test_cli_rejects_inputs_before_tracking(
    arguments: list[str],
    dataset_boundary: DatasetBoundary,
    tmp_path: Path,
    failure: str,
    exception: type[Exception],
) -> None:
    if failure == "split":
        (tmp_path / "split.json").unlink()
    elif failure == "data":
        arguments[arguments.index("--root") + 1] = str(
            object=tmp_path / "missing"
        )
    elif failure == "invalid_top_k":
        config_path = tmp_path / "recipe.yaml"
        values = yaml.safe_load(stream=config_path.read_text(encoding="utf-8"))
        values["model"]["moe"] = {
            "num_experts": 2,
            "expert_hidden_dim": 16,
            "top_k": 3,
        }
        config_path.write_text(
            data=yaml.safe_dump(data=values), encoding="utf-8"
        )
    else:
        repository = Path(arguments[arguments.index("--repository") + 1])
        (repository / "untracked.txt").write_text(
            data="uncommitted input\n", encoding="utf-8"
        )
    result = CliRunner().invoke(app=app, args=["train", *arguments])
    assert result.exit_code != 0
    assert isinstance(result.exception, exception)
    if failure == "invalid_top_k":
        assert "top_k must not exceed num_experts" in str(result.exception)
    if failure == "dirty_repository":
        assert "clean" in str(result.exception).lower()
    assert not (tmp_path / "tracking" / "mlflow.db").exists()


def test_cli_rejects_non_ignored_in_repo_tracking_dir_before_store_creation(
    arguments: list[str],
    dataset_boundary: DatasetBoundary,
) -> None:
    # Regression: a non-ignored in-repo tracking dir must be rejected before
    # prepare_training_store creates mlflow.db and dirties the repository.
    repository = Path(arguments[arguments.index("--repository") + 1])
    in_repo_tracking = repository / "runs"
    arguments[arguments.index("--tracking-dir") + 1] = str(
        object=in_repo_tracking
    )

    result = CliRunner().invoke(app=app, args=["train", *arguments])

    assert result.exit_code != 0
    assert isinstance(result.exception, ValueError)
    assert "gitignored" in str(result.exception)
    assert not in_repo_tracking.exists()
    status = subprocess.run(
        args=[
            "git",
            "-C",
            str(object=repository),
            "status",
            "--porcelain",
            "--untracked-files=all",
        ],
        check=True,
        capture_output=True,
        text=True,
    )
    assert status.stdout == ""


def test_cli_rejects_partially_ignored_in_repo_tracking_dir_before_store(
    arguments: list[str],
    dataset_boundary: DatasetBoundary,
) -> None:
    # Regression: ignoring only mlflow.db and artifacts would still let
    # staging/<run-id>/ dirty the repository after a failed or interrupted fit.
    repository = Path(arguments[arguments.index("--repository") + 1])
    (repository / ".gitignore").write_text(
        data="/runs/mlflow.db\n/runs/artifacts\n",
        encoding="utf-8",
    )
    subprocess.run(
        args=["git", "-C", str(object=repository), "add", ".gitignore"],
        check=True,
        capture_output=True,
        text=True,
    )
    subprocess.run(
        args=[
            "git",
            "-C",
            str(object=repository),
            "commit",
            "-m",
            "ignore partial tracking entries",
        ],
        check=True,
        capture_output=True,
        text=True,
    )
    in_repo_tracking = repository / "runs"
    arguments[arguments.index("--tracking-dir") + 1] = str(
        object=in_repo_tracking
    )

    result = CliRunner().invoke(app=app, args=["train", *arguments])

    assert result.exit_code != 0
    assert isinstance(result.exception, ValueError)
    assert "gitignored" in str(result.exception)
    assert not in_repo_tracking.exists()
