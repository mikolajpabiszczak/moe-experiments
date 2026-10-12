import json
import re
import shutil
import warnings
from collections.abc import Callable, Iterator
from contextlib import contextmanager
from copy import deepcopy
from dataclasses import dataclass
from itertools import islice
from pathlib import Path
from typing import override

import pytest
import torch
import yaml
from lightning.fabric.utilities.warnings import PossibleUserWarning
from lightning.pytorch import Callback, LightningModule, Trainer
from mlflow.tracking.client import MlflowClient
from torchvision.transforms import v2
from typer.testing import CliRunner

from moe_experiments.config.experiment import ExperimentConfig
from moe_experiments.data.datamodule import CIFAR100DataModule
from moe_experiments.data.split import create_split, save_split
from moe_experiments.models.vit import ViT
from moe_experiments.training.entrypoint import app
from moe_experiments.training.module import ClassificationModule
from tests.data.conftest import CifarArchive
from tests.data.conftest import cifar_archive as cifar_archive
from tests.data.test_datamodule import DatasetBoundary
from tests.data.test_datamodule import dataset_boundary as dataset_boundary
from tests.training.test_tracking import _SQLALCHEMY_DEPRECATION
from tests.training.test_tracking import (
    capture_sqlalchemy_deprecation as capture_sqlalchemy_deprecation,
)

_ROOT: Path = Path(__file__).resolve().parents[2]
_MPS_DETERMINISM_WARNING: str = (
    r"(index_put_with_accumulate_mps|scatter_reduce_mps)"
    + re.escape(
        pattern=(
            " does not have a deterministic implementation, but you set "
            "'torch.use_deterministic_algorithms(True, warn_only=True)'. "
            "You can file an issue at "
            "https://github.com/pytorch/pytorch/issues "
            "to help us prioritize adding deterministic support for this "
            "operation."
        )
    )
    + r" \(Triggered internally at [^\n]+/aten/src/ATen/Context\.cpp:\d+\.\)$"
)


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
    owners: dict[torch.nn.Module, ClassificationModule] = {}

    def register(
        module: torch.nn.Module,
        name: str,
        child: torch.nn.Module | None,
    ) -> None:
        if (
            isinstance(module, ClassificationModule)
            and name == "model"
            and isinstance(child, ViT)
        ):
            owners[child.embedding] = module

    def observe(module: torch.nn.Module, inputs: tuple[object, ...]) -> None:
        # Both ViT forward paths invoke the real embedding through __call__.
        if module.training and module in owners:
            owner = owners.pop(module)
            trainer = owner.trainer
            assert hasattr(trainer, "callbacks")
            callbacks = trainer.callbacks
            assert isinstance(callbacks, list)
            callbacks.append(factory())

    registration = (
        torch.nn.modules.module.register_module_module_registration_hook(
            hook=register
        )
    )
    forward = torch.nn.modules.module.register_module_forward_pre_hook(
        hook=observe
    )
    try:
        yield
    finally:
        registration.remove()
        forward.remove()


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
    return [
        "--config",
        str(object=config_path),
        "--root",
        str(object=cifar_archive.root),
        "--split",
        str(object=split_path),
        "--checkpoint",
        str(object=tmp_path / "checkpoints" / "final.ckpt"),
        "--tracking-database",
        str(object=tmp_path / "tracking" / "mlflow.db"),
        "--artifact-root",
        str(object=tmp_path / "artifacts"),
        "--experiment-name",
        "entrypoint-tests",
        "--repository",
        str(object=_ROOT),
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
    deprecation = (
        "`isinstance(treespec, LeafSpec)` is deprecated, use "
        "`isinstance(treespec, TreeSpec) and treespec.is_leaf()` instead."
    )
    loader_messages = (
        "The 'train_dataloader' does not have many workers",
        "The 'val_dataloader' does not have many workers",
    )
    previous_determinism = torch.are_deterministic_algorithms_enabled()
    previous_warn_only = torch.is_deterministic_algorithms_warn_only_enabled()
    previous_benchmark = torch.backends.cudnn.benchmark
    try:
        with warnings.catch_warnings(record=True) as caught:
            if expect_mps_determinism_warnings and device.type == "mps":
                warnings.filterwarnings(
                    action="always",
                    message=_MPS_DETERMINISM_WARNING,
                    category=UserWarning,
                    module=(
                        r"^(moe_experiments\.models\.moe"
                        r"|torch\.autograd\.graph)$"
                    ),
                )
            if device.type == "cpu":
                warnings.filterwarnings(
                    action="always",
                    message=r"GPU available but not used\.",
                    category=PossibleUserWarning,
                )
            for message in loader_messages:
                warnings.filterwarnings(
                    action="always",
                    message=message,
                    category=PossibleUserWarning,
                )
            warnings.filterwarnings(
                action="always",
                message=f"{re.escape(pattern=deprecation)}$",
                category=FutureWarning,
                module=(
                    r"(lightning\.pytorch\.utilities\._pytree"
                    r"|torch\.utils\._pytree)$"
                ),
            )
            warnings.filterwarnings(
                action="always",
                message=f"{re.escape(pattern=_SQLALCHEMY_DEPRECATION)}$",
                category=DeprecationWarning,
                module=(
                    r"mlflow\.store\.tracking\.utils\.sql_trace_metrics_utils$"
                ),
            )
            result = CliRunner().invoke(app=app, args=arguments)
    finally:
        torch.use_deterministic_algorithms(
            mode=previous_determinism, warn_only=previous_warn_only
        )
        torch.backends.cudnn.benchmark = previous_benchmark
    mps_operations: set[str] = set()
    for warning in caught:
        if warning.category.__name__ == "SADeprecationWarning":
            assert warning.category.__module__ == "sqlalchemy.exc"
            assert str(warning.message) == _SQLALCHEMY_DEPRECATION
            assert warning.filename.endswith(
                "/mlflow/store/tracking/utils/sql_trace_metrics_utils.py"
            )
        elif issubclass(warning.category, FutureWarning):
            assert str(warning.message) == deprecation
            assert warning.filename.endswith(
                (
                    "/lightning/pytorch/utilities/_pytree.py",
                    "/torch/utils/_pytree.py",
                )
            )
        elif warning.category is UserWarning:
            assert expect_mps_determinism_warnings
            assert device.type == "mps"
            match = re.fullmatch(
                pattern=_MPS_DETERMINISM_WARNING, string=str(warning.message)
            )
            assert match is not None
            operation = match.group(1)
            mps_operations.add(operation)
            assert warning.filename.endswith(
                (
                    "/moe_experiments/models/moe.py",
                    "/torch/autograd/graph.py",
                )
            )
            if operation == "scatter_reduce_mps":
                assert warning.filename.endswith("/torch/autograd/graph.py")
        else:
            assert issubclass(warning.category, PossibleUserWarning)
            if str(warning.message).startswith("GPU available but not used."):
                assert device.type == "cpu"
            else:
                assert str(warning.message).startswith(loader_messages)
    assert result.exit_code == 0, (result.output, result.exception)
    if expect_mps_determinism_warnings and device.type == "mps":
        assert "index_put_with_accumulate_mps" in mps_operations
    return result.output


@pytest.mark.parametrize(argnames="use_moe", argvalues=[False, True])
def test_cli_shows_training_progress_and_model_summary(
    arguments: list[str],
    dataset_boundary: DatasetBoundary,
    device: torch.device,
    tmp_path: Path,
    use_moe: bool,
) -> None:
    if use_moe:
        config_path = tmp_path / "recipe.yaml"
        values = yaml.safe_load(stream=config_path.read_text(encoding="utf-8"))
        values["model"]["moe"] = {
            "num_experts": 2,
            "expert_hidden_dim": 7,
            "top_k": 1,
            "capacity_factor": 1.25,
            "aux_loss_weight": 0.01,
        }
        config_path.write_text(
            data=yaml.safe_dump(data=values), encoding="utf-8"
        )
    output = invoke(
        arguments=arguments,
        device=device,
        expect_mps_determinism_warnings=use_moe,
    )
    assert dataset_boundary.calls == [True, True]
    assert re.search(pattern=r"Epoch 1/1.*3/3", string=output)
    assert "ViT" in output
    assert "Trainable params" in output
    assert "Total params" in output


@pytest.mark.parametrize(argnames="epsilon", argvalues=[0.0, 0.1])
@pytest.mark.parametrize(argnames="autoaugment", argvalues=[False, True])
def test_real_cli_seeds_trains_logs_and_reloads(
    arguments: list[str],
    dataset_boundary: DatasetBoundary,
    device: torch.device,
    tmp_path: Path,
    epoch_states: list[list[EpochState]],
    epsilon: float,
    autoaugment: bool,
) -> None:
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
        invoke(arguments=arguments, device=device)
    finally:
        handle.remove()
    assert dataset_boundary.calls == [True, True]
    assert len(norms) == 4
    assert all(0.0 < norm <= 0.010001 for norm in norms)
    checkpoint = tmp_path / "checkpoints" / "final.ckpt"
    state = torch.load(f=checkpoint, map_location=device, weights_only=True)
    assert (
        state["optimizer_states"][0]["param_groups"][0]["weight_decay"] == 0.05
    )
    observed[0].to(device=device)
    assert any(
        not torch.equal(input=value, other=expected_initial[name])
        for name, value in observed[0].model.state_dict().items()
    )
    restored = ClassificationModule.load_from_checkpoint(
        checkpoint_path=checkpoint,
        model=make_model(device=device),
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
    client = MlflowClient(
        tracking_uri=f"sqlite:///{tmp_path / 'tracking' / 'mlflow.db'}"
    )
    experiment = client.get_experiment_by_name(name="entrypoint-tests")
    assert experiment is not None
    runs = client.search_runs(experiment_ids=[experiment.experiment_id])
    assert len(runs) == 1
    run = runs[0]
    assert run.info.status == "FINISHED"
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
    q = torch.full_like(input=logits, fill_value=epsilon / logits.shape[1])
    q[:, 0] += 1.0 - epsilon
    expected = -(q * logits.log_softmax(dim=-1)).sum(dim=-1).mean()
    with pytest.warns(
        expected_warning=UserWarning, match="self.trainer.*not registered"
    ):
        actual = trained.training_step(batch=[images, targets], batch_idx=0)
    torch.testing.assert_close(actual=actual, expected=expected)


@pytest.mark.parametrize(argnames="top_k", argvalues=[1, 2, 3])
def test_real_moe_cli_trains_logs_and_reloads(
    arguments: list[str],
    dataset_boundary: DatasetBoundary,
    device: torch.device,
    tmp_path: Path,
    top_k: int,
    epoch_states: list[list[EpochState]],
) -> None:
    config_path = tmp_path / "recipe.yaml"
    values = yaml.safe_load(stream=config_path.read_text(encoding="utf-8"))
    values["model"]["moe"] = {
        "num_experts": 3,
        "expert_hidden_dim": 7,
        "top_k": top_k,
        "capacity_factor": 0.75,
        "aux_loss_weight": 0.01,
    }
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
    checkpoint = tmp_path / "checkpoints" / "final.ckpt"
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
            num_experts=3,
            expert_hidden_dim=7,
            capacity_factor=0.75,
            top_k=top_k,
        )
    restored = ClassificationModule.load_from_checkpoint(
        checkpoint_path=checkpoint,
        model=model,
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
    client = MlflowClient(
        tracking_uri=f"sqlite:///{tmp_path / 'tracking' / 'mlflow.db'}"
    )
    experiment = client.get_experiment_by_name(name="entrypoint-tests")
    assert experiment is not None
    runs = client.search_runs(experiment_ids=[experiment.experiment_id])
    assert len(runs) == 1
    run = runs[0]
    assert run.info.status == "FINISHED"
    assert len(epoch_states[0]) == 2
    assert epoch_states[0][-1].global_step == 4
    best = epoch_states[0][
        selected_epoch(client=client, run_id=run.info.run_id)
    ]
    assert_selected_state(checkpoint=checkpoint, expected=best)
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
    assert (
        json.loads(s=Path(downloaded).read_text(encoding="utf-8"))["model"][
            "moe"
        ]
        == values["model"]["moe"]
    )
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
            # Fresh runs must seed themselves regardless of caller RNG state.
            torch.rand(size=(replay + 1,), device=device)
            checkpoint = tmp_path / f"replay-{replay}" / "final.ckpt"
            arguments[arguments.index("--checkpoint") + 1] = str(
                object=checkpoint
            )
            invoke(arguments=arguments, device=device)
            state = torch.load(
                f=checkpoint, map_location=device, weights_only=True
            )
            states.append(state["state_dict"])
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
    assert states[0].keys() == states[1].keys()
    for name, tensor in states[0].items():
        torch.testing.assert_close(
            actual=tensor, expected=states[1][name], rtol=0.0, atol=0.0
        )
    assert any(
        not torch.equal(input=tensor, other=states[0][f"model.{name}"])
        for name, tensor in initial[0].items()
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
        assert_selected_state(
            checkpoint=tmp_path / f"replay-{replay}" / "final.ckpt",
            expected=reference[
                selected_epoch(client=client, run_id=run.info.run_id)
            ],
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


@pytest.mark.parametrize(argnames="top_k", argvalues=[None, 1, 2])
@pytest.mark.parametrize(
    argnames=("correct_epochs", "best_epoch"),
    argvalues=[
        ((True, False, False), 0),
        ((False, True, False), 1),
        ((False, True, True), 1),
        ((True, True, True), 0),
    ],
    ids=["worsening", "improving-then-worsening", "later-tie", "all-tied"],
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
    checkpoint = tmp_path / "checkpoints" / "final.ckpt"
    assert_selected_state(
        checkpoint=checkpoint,
        expected=epoch_states[0][best_epoch],
    )
    assert list(checkpoint.parent.iterdir()) == [checkpoint]
    client = MlflowClient(
        tracking_uri=f"sqlite:///{tmp_path / 'tracking' / 'mlflow.db'}"
    )
    experiment = client.get_experiment_by_name(name="entrypoint-tests")
    assert experiment is not None
    runs = client.search_runs(experiment_ids=[experiment.experiment_id])
    assert len(runs) == 1
    run = runs[0]
    assert run.info.status == "FINISHED"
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
    destination = tmp_path / "retrieved"
    destination.mkdir()
    downloaded = client.download_artifacts(
        run_id=run.info.run_id,
        path="final/final.ckpt",
        dst_path=str(object=destination),
    )
    assert Path(downloaded).read_bytes() == checkpoint.read_bytes()
    metadata_path = client.download_artifacts(
        run_id=run.info.run_id, path="final/metadata.yaml"
    )
    metadata = yaml.safe_load(
        stream=Path(metadata_path).read_text(encoding="utf-8")
    )
    assert metadata["score"] == pytest.approx(
        expected=control.expected_accuracies[best_epoch]
    )
    assert metadata["Checkpoint"]["monitor"] == "val_accuracy"
    assert metadata["Checkpoint"]["mode"] == "max"
    assert metadata["Checkpoint"]["save_top_k"] == 1
    assert metadata["Checkpoint"]["save_weights_only"] is False
    assert metadata["Checkpoint"]["save_last"] is False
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
        ("checkpoint", FileExistsError),
        ("split", FileNotFoundError),
        ("data", RuntimeError),
        ("invalid_top_k", ValueError),
    ],
)
def test_cli_rejects_inputs_before_tracking(
    arguments: list[str],
    dataset_boundary: DatasetBoundary,
    tmp_path: Path,
    failure: str,
    exception: type[Exception],
) -> None:
    checkpoint = tmp_path / "checkpoints" / "final.ckpt"
    if failure == "checkpoint":
        checkpoint.parent.mkdir()
        checkpoint.write_bytes(data=b"preserve me")
    elif failure == "split":
        (tmp_path / "split.json").unlink()
    elif failure == "data":
        arguments[arguments.index("--root") + 1] = str(
            object=tmp_path / "missing"
        )
    else:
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
    result = CliRunner().invoke(app=app, args=arguments)
    assert result.exit_code != 0
    assert isinstance(result.exception, exception)
    if failure == "invalid_top_k":
        assert "top_k must not exceed num_experts" in str(result.exception)
    assert not (tmp_path / "tracking" / "mlflow.db").exists()
    if failure == "checkpoint":
        assert checkpoint.read_bytes() == b"preserve me"
