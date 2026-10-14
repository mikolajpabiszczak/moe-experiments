import hashlib
import json
import math
import shutil
import subprocess
from dataclasses import dataclass
from importlib import import_module
from pathlib import Path

import pytest
import torch
import yaml
from lightning.pytorch import Trainer
from lightning.pytorch.callbacks import ModelCheckpoint
from mlflow.entities import Metric
from mlflow.exceptions import MlflowException
from mlflow.tracking.client import MlflowClient
from torch.utils.data import DataLoader, TensorDataset
from torchvision.datasets import FakeData
from torchvision.transforms import functional as F
from typer.testing import CliRunner

from moe_experiments.config.experiment import ExperimentConfig
from moe_experiments.models.moe import MoEFFN
from moe_experiments.models.router import SoftTopKRouter
from moe_experiments.models.transformer_block import TransformerBlock
from moe_experiments.models.vit import ViT
from moe_experiments.training.evaluate import evaluate
from moe_experiments.training.module import ClassificationModule
from moe_experiments.training.tracking import build_mlflow_logger
from tests.data.conftest import CifarArchive
from tests.data.conftest import cifar_archive as cifar_archive
from tests.data.test_datamodule import DatasetBoundary
from tests.data.test_datamodule import dataset_boundary as dataset_boundary
from tests.training.conftest import device_advisories, loader_advisory
from tests.training.test_tracking import (
    capture_sqlalchemy_deprecation as capture_sqlalchemy_deprecation,
)

_ROOT: Path = Path(__file__).resolve().parents[2]
_PROBABILITIES: tuple[tuple[float, ...], ...] = (
    (0.6, 0.3, 0.1),
    (0.2, 0.3, 0.5),
)


def test_soft_auxiliary_evaluation_rejected_before_checkpoint_and_reservation(
    tmp_path: Path,
) -> None:
    # Regression: unsupported soft balancing must fail before reservation.
    database = tmp_path / "tracking.db"
    client = MlflowClient(tracking_uri=f"sqlite:///{database}")
    experiment_id = client.create_experiment(
        name="soft", artifact_location=(tmp_path / "artifacts").as_uri()
    )
    source = client.create_run(experiment_id=experiment_id)
    run_id = source.info.run_id
    config = tmp_path / "resolved.json"
    config.write_text(
        data=json.dumps(
            obj={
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
    client.log_artifact(
        run_id=run_id, local_path=str(object=config), artifact_path="config"
    )
    client.set_terminated(run_id=run_id, status="FINISHED")
    output = tmp_path / "output" / "result.json"
    with pytest.raises(
        expected_exception=ValueError, match=r"soft_moe.*aux_loss_weight"
    ):
        evaluate(
            run_id=run_id,
            checkpoint_artifact="best/best.ckpt",
            tracking_database=database,
            output=output,
            root=tmp_path / "missing-data",
            repository=_ROOT,
        )
    assert "evaluation_run_id" not in client.get_run(run_id=run_id).data.tags
    assert len(client.search_runs(experiment_ids=[experiment_id])) == 1
    assert not output.parent.exists()


def test_output_resolution_precedence_and_missing_original(
    source: SourceRun, tmp_path: Path
) -> None:
    # Regression: downloaded artifact paths must not determine final output.
    evaluation = import_module(name="moe_experiments.training.evaluate")
    repository = tmp_path / "repository"
    original = repository / "models" / "model with spaces" / "best.ckpt"
    saved = torch.load(
        f=source.checkpoint, map_location="cpu", weights_only=True
    )
    for callback in saved["callbacks"].values():
        if callback.get("monitor") == "val_accuracy":
            callback["best_model_path"] = str(object=original)
            callback["best_k_models"] = {
                str(object=original): callback["best_model_score"]
            }
    torch.save(obj=saved, f=source.checkpoint)
    source.client.log_artifact(
        run_id=source.run_id,
        local_path=str(object=source.checkpoint),
        artifact_path="best",
    )
    settings = {
        "tracking_database": Path(source.arguments[1]),
        "run_id": source.run_id,
        "checkpoint_artifact": "best/best.ckpt",
        "repository": repository,
    }
    assert not original.exists()
    assert (
        evaluation.resolve_output(**settings, output=None, directory=None)
        == original.parent / "test.json"
    )
    assert (
        evaluation.resolve_output(
            **settings, output=None, directory=tmp_path / "override"
        )
        == tmp_path / "override" / "test.json"
    )
    explicit = tmp_path / "explicit.json"
    assert (
        evaluation.resolve_output(
            **settings, output=explicit, directory=tmp_path / "override"
        )
        == explicit
    )
    arguments = list(source.arguments)
    position = arguments.index("--output")
    del arguments[position : position + 2]
    arguments[arguments.index("--repository") + 1] = str(object=repository)
    resolved = CliRunner().invoke(
        app=evaluation.app, args=[*arguments, "--resolve-output"]
    )
    assert resolved.exit_code == 0, resolved.output
    assert resolved.stdout.strip() == str(object=original.parent / "test.json")
    assert (
        "evaluation_run_id"
        not in source.client.get_run(run_id=source.run_id).data.tags
    )
    outside = tmp_path / "outside models"
    outside.mkdir()
    original.parent.parent.mkdir(parents=True)
    original.parent.symlink_to(target=outside, target_is_directory=True)
    with pytest.raises(expected_exception=ValueError, match="explicit"):
        evaluation.resolve_output(**settings, output=None, directory=None)
    assert (
        evaluation.resolve_output(**settings, output=explicit, directory=None)
        == explicit
    )
    original.parent.unlink()
    original.parent.parent.rmdir()
    original.parent.parent.symlink_to(target=outside, target_is_directory=True)
    with pytest.raises(expected_exception=ValueError, match="explicit"):
        evaluation.resolve_output(**settings, output=None, directory=None)
    assert (
        "evaluation_run_id"
        not in source.client.get_run(run_id=source.run_id).data.tags
    )


def test_outside_inferred_output_fails_without_reservation(
    source: SourceRun, tmp_path: Path
) -> None:
    # Regression: historic paths outside this repository need overrides.
    evaluation = import_module(name="moe_experiments.training.evaluate")
    with pytest.raises(expected_exception=ValueError, match="explicit"):
        evaluation.resolve_output(
            tracking_database=Path(source.arguments[1]),
            run_id=source.run_id,
            checkpoint_artifact="best/best.ckpt",
            repository=tmp_path / "moved repository",
            output=None,
            directory=None,
        )
    arguments = list(source.arguments)
    position = arguments.index("--output")
    del arguments[position : position + 2]
    arguments[arguments.index("--repository") + 1] = str(
        object=tmp_path / "moved repository"
    )
    result = CliRunner().invoke(app=evaluation.app, args=arguments)
    assert result.exit_code != 0
    assert isinstance(result.exception, ValueError)
    assert "explicit" in str(object=result.exception)
    assert (
        "evaluation_run_id"
        not in source.client.get_run(run_id=source.run_id).data.tags
    )


def test_inferred_dangling_symlink_fails_without_reservation(
    source: SourceRun,
) -> None:
    # Regression: canonicalization hid an existing dangling output symlink.
    evaluation = import_module(name="moe_experiments.training.evaluate")
    repository = source.checkpoint.parent.parent
    models = repository / "models"
    models.mkdir()
    original = models / "best.ckpt"
    saved = torch.load(
        f=source.checkpoint, map_location="cpu", weights_only=True
    )
    for callback in saved["callbacks"].values():
        if callback.get("monitor") == "val_accuracy":
            callback["best_model_path"] = str(object=original)
            callback["best_k_models"] = {
                str(object=original): callback["best_model_score"]
            }
    torch.save(obj=saved, f=source.checkpoint)
    source.client.log_artifact(
        run_id=source.run_id,
        local_path=str(object=source.checkpoint),
        artifact_path="best",
    )
    target = models / "missing.json"
    destination = models / "test.json"
    destination.symlink_to(target=target)
    arguments = list(source.arguments)
    position = arguments.index("--output")
    del arguments[position : position + 2]
    arguments[arguments.index("--repository") + 1] = str(object=repository)
    result = CliRunner().invoke(app=evaluation.app, args=arguments)
    assert isinstance(result.exception, FileExistsError)
    assert destination.is_symlink()
    assert not target.exists()
    assert (
        "evaluation_run_id"
        not in source.client.get_run(run_id=source.run_id).data.tags
    )


@dataclass
class SourceRun:
    arguments: list[str]
    client: MlflowClient
    run_id: str
    checkpoint: Path
    output: Path
    config: dict[str, object]
    final_state: dict[str, torch.Tensor]


@pytest.fixture
def source(
    tmp_path: Path,
    device: torch.device,
    cifar_archive: CifarArchive,
) -> SourceRun:
    return make_source(
        tmp_path=tmp_path,
        device=device,
        cifar_archive=cifar_archive,
        top_k=0,
        train=False,
    )


def make_source(
    *,
    tmp_path: Path,
    device: torch.device,
    cifar_archive: CifarArchive,
    top_k: int,
    train: bool,
    label_smoothing: float = 0.0,
    soft: bool = False,
) -> SourceRun:
    shutil.copytree(
        src=cifar_archive.source / "cifar-100-python",
        dst=cifar_archive.root / "cifar-100-python",
    )
    moe: dict[str, object] | None = (
        {
            "num_experts": 3,
            "expert_hidden_dim": 12,
            "top_k": top_k,
            "capacity_factor": 0.75,
        }
        if top_k
        else None
    )
    if soft:
        assert moe is not None
        moe.update(
            routing_mode="soft_moe",
            aux_loss_weight=0.0,
            k_target=1.25,
            alpha_start=4.0,
            alpha_end=1.0,
            tau=0.0,
            hard_threshold_coeff=1.0,
            learn_k=True,
        )
    config = ExperimentConfig.model_validate(
        obj={
            "name": "final-evaluation",
            "seed": 7,
            "model": {
                "patch_size": 16,
                "d_model": 8,
                "num_layers": 2,
                "num_heads": 2,
                "ffn_hidden_dim": 16,
                "moe": moe,
            },
            "data": {"batch_size": 4096},
            "optim": {
                "epochs": 2,
                "warmup_epochs": 0,
                "label_smoothing": label_smoothing,
            },
            "runtime": {
                "device": device.type,
                "limit_train_batches": 1,
                "limit_val_batches": 1,
                "log_every_n_steps": 1,
            },
        }
    )
    torch.manual_seed(seed=7)
    with device:
        model = ViT(
            image_size=32,
            patch_size=16,
            in_channels=3,
            num_classes=100,
            d_model=8,
            num_layers=2,
            num_heads=2,
            ffn_hidden_dim=16,
            dropout=0.0,
            attention_dropout=0.0,
            cls_init_std=0.02,
            num_experts=3 if top_k else None,
            expert_hidden_dim=12 if top_k else None,
            capacity_factor=0.75 if top_k else None,
            top_k=top_k or 1,
            k_target=1.25 if soft else None,
            learn_k=soft,
            tau=0.0 if soft else None,
            hard_threshold_coeff=1.0 if soft else None,
        )
        with torch.no_grad():
            model.head.weight.zero_()
            model.head.bias.zero_()
            model.head.bias[0] = 2.0
            model.head.requires_grad_(requires_grad=False)
            if top_k:
                for layer, block in enumerate(model.blocks):
                    assert isinstance(block, TransformerBlock)
                    assert isinstance(block.ffn, MoEFFN)
                    block.ffn.router.proj.weight.zero_()
                    if soft:
                        block.ffn.router.proj.bias.zero_()
                    else:
                        block.ffn.router.proj.bias.copy_(
                            other=torch.tensor(
                                data=_PROBABILITIES[layer], device=device
                            ).log()
                        )
                    block.ffn.router.requires_grad_(requires_grad=False)
        module = ClassificationModule(
            label_smoothing=label_smoothing,
            alpha_start=4.0 if soft else None,
            alpha_end=1.0 if soft else None,
            model=model,
            lr=0.001,
            weight_decay=0.1,
            betas=(0.9, 0.999),
            eps=1e-8,
            warmup_epochs=0,
            min_lr=0.0001,
            aux_loss_weight=0.01 if top_k and not soft else 0.0,
        )
    training_logger = build_mlflow_logger(
        database_path=tmp_path / "tracking" / "mlflow.db",
        artifact_root=tmp_path / "artifacts",
        experiment_name="evaluation-tests",
        run_name=config.name,
        repository_path=_ROOT,
        resolved_config=config.model_dump(mode="json"),
    )
    checkpoint = tmp_path / "checkpoints" / "best.ckpt"
    run_id = training_logger.run_id
    assert isinstance(run_id, str)
    if train:
        images = torch.randn(size=(3, 3, 32, 32), device=device)
        targets = torch.zeros(size=(3,), dtype=torch.int64, device=device)
        with device_advisories(device=device):
            trainer = Trainer(
                accelerator=device.type,
                devices=1,
                max_epochs=2,
                default_root_dir=tmp_path,
                num_sanity_val_steps=0,
                logger=training_logger,
                log_every_n_steps=1,
                callbacks=[
                    ModelCheckpoint(
                        dirpath=checkpoint.parent,
                        filename="best",
                        monitor="val_accuracy",
                        mode="max",
                        save_top_k=1,
                        save_last=False,
                        save_on_train_epoch_end=False,
                        enable_version_counter=False,
                        auto_insert_metric_name=False,
                    )
                ],
                enable_progress_bar=False,
                enable_model_summary=False,
            )
        loader = DataLoader(
            dataset=TensorDataset(images, targets),
            batch_size=3,
            shuffle=False,
        )
        with loader_advisory(stage="train"):
            trainer.fit(
                model=module, train_dataloaders=loader, val_dataloaders=loader
            )
    else:
        checkpoint.parent.mkdir()
        score = torch.tensor(data=1.0, device=device)
        original = str(object=checkpoint)
        # Preflight reads only the optimizer/scheduler entries' presence.
        # Native full checkpoints are covered by the real-fit cases.
        torch.save(
            obj={
                "epoch": 0,
                "global_step": 1,
                "state_dict": module.state_dict(),
                "optimizer_states": [{}],
                "lr_schedulers": [{}],
                "callbacks": {
                    "ModelCheckpoint": {
                        "monitor": "val_accuracy",
                        "best_model_path": original,
                        "best_model_score": score,
                        "best_k_models": {original: score},
                    }
                },
            },
            f=checkpoint,
        )
        client = training_logger.experiment
        client.log_artifact(
            run_id=run_id,
            local_path=original,
            artifact_path="best",
        )
        client.log_dict(
            run_id=run_id,
            dictionary={
                "original_filename": checkpoint.name,
                "score": 1.0,
                "Checkpoint": {
                    "monitor": "val_accuracy",
                    "mode": "max",
                    "save_last": False,
                    "save_top_k": 1,
                    "save_weights_only": False,
                    "_every_n_train_steps": 0,
                },
            },
            artifact_file="best/metadata.yaml",
        )
        for step in range(2):
            client.log_metric(
                run_id=run_id, key="val_accuracy", value=1.0, step=step
            )
        training_logger.finalize(status="success")
    output = tmp_path / "results" / "test.json"
    return SourceRun(
        arguments=[
            "--tracking-database",
            str(object=tmp_path / "tracking" / "mlflow.db"),
            "--run-id",
            run_id,
            "--checkpoint-artifact",
            "best/best.ckpt",
            "--root",
            str(object=cifar_archive.root),
            "--output",
            str(object=output),
            "--repository",
            str(object=_ROOT),
        ],
        client=training_logger.experiment,
        run_id=run_id,
        checkpoint=checkpoint,
        output=output,
        config=config.model_dump(mode="json"),
        final_state={
            key: value.detach().clone()
            for key, value in module.state_dict().items()
        },
    )


def invoke(*, source: SourceRun, device: torch.device) -> None:
    app = import_module(name="moe_experiments.training.evaluate").app
    previous = torch.are_deterministic_algorithms_enabled()
    warn_only = torch.is_deterministic_algorithms_warn_only_enabled()
    benchmark = torch.backends.cudnn.benchmark
    try:
        with (
            device_advisories(
                device=device, allow_mps_determinism_warnings=True
            ),
            loader_advisory(stage="test"),
        ):
            result = CliRunner().invoke(app=app, args=source.arguments)
        if result.exception is not None:
            raise result.exception
        assert result.exit_code == 0, result.output
    finally:
        torch.use_deterministic_algorithms(mode=previous, warn_only=warn_only)
        torch.backends.cudnn.benchmark = benchmark


@pytest.mark.parametrize(
    argnames=("top_k", "smoothing", "soft"),
    argvalues=[(0, None, False), (2, 0.1, False), (1, 0.1, True)],
    ids=["dense-legacy", "top2-nondefault", "soft-learned"],
)
def test_full_evaluation_uses_selected_weights_and_independent_metrics(
    tmp_path: Path,
    device: torch.device,
    cifar_archive: CifarArchive,
    dataset_boundary: DatasetBoundary,
    top_k: int,
    smoothing: float | None,
    soft: bool,
) -> None:
    source = make_source(
        tmp_path=tmp_path,
        device=device,
        cifar_archive=cifar_archive,
        top_k=top_k,
        train=True,
        label_smoothing=smoothing if smoothing is not None else 0.0,
        soft=soft,
    )
    if smoothing is None:
        old_config = source.config.copy()
        optim = old_config["optim"]
        assert isinstance(optim, dict)
        optim = optim.copy()
        old_config["optim"] = optim
        del optim["label_smoothing"]
        data = old_config["data"]
        assert isinstance(data, dict)
        data = data.copy()
        old_config["data"] = data
        del data["autoaugment"]
        source.client.log_dict(
            run_id=source.run_id,
            dictionary=old_config,
            artifact_file="config/resolved.json",
        )
    else:
        enabled_config = source.config.copy()
        data = enabled_config["data"]
        assert isinstance(data, dict)
        data = data.copy()
        enabled_config["data"] = data
        data["autoaugment"] = True
        source.config["data"] = data
        source.client.log_dict(
            run_id=source.run_id,
            dictionary=enabled_config,
            artifact_file="config/resolved.json",
        )
    checkpoint_bytes = source.checkpoint.read_bytes()
    saved = torch.load(f=source.checkpoint, weights_only=True)
    assert saved["epoch"] == 0
    if soft:
        # Regression: final alpha differs from the earlier best's alpha.
        assert saved["state_dict"]["soft_alpha"].item() == 4.0
        assert source.final_state["soft_alpha"].item() == 1.0
    assert any(
        not torch.equal(input=value.cpu(), other=source.final_state[key].cpu())
        for key, value in saved["state_dict"].items()
    )
    owners: list[ClassificationModule] = []
    batches: list[int] = []
    git_arguments = [
        "git",
        "--no-pager",
        "-C",
        str(object=_ROOT),
        "status",
        "--porcelain",
    ]
    git_before = subprocess.run(
        args=git_arguments, check=True, capture_output=True, text=True
    ).stdout

    def register(
        module: torch.nn.Module,
        name: str,
        child: torch.nn.Module | None,
    ) -> None:
        if isinstance(module, ClassificationModule) and name == "model":
            owners.append(module)

    def observe(
        module: torch.nn.Module,
        inputs: tuple[object, ...],
        kwargs: dict[str, object],
        output: object,
    ) -> None:
        if soft and isinstance(module, SoftTopKRouter):
            alpha = kwargs["alpha"]
            assert isinstance(alpha, torch.Tensor)
            assert alpha.item() == 4.0
        if owners and module is owners[0].model.embedding and not batches:
            images = kwargs["x"]
            assert isinstance(images, torch.Tensor)
            raw = FakeData(
                size=10000,
                image_size=(3, 32, 32),
                num_classes=100,
                random_offset=50000,
            )[0][0]
            pixels = (
                F.pil_to_tensor(pic=raw).to(device=device, dtype=torch.float32)
                / 255
            )
            mean = torch.tensor(
                data=[0.5071, 0.4867, 0.4408], device=device
            ).reshape(shape=(3, 1, 1))
            std = torch.tensor(
                data=[0.2675, 0.2565, 0.2761], device=device
            ).reshape(shape=(3, 1, 1))
            torch.testing.assert_close(
                actual=images[0], expected=(pixels - mean) / std
            )
        if owners and module is owners[0].model.head:
            # Regression: artifact scratch must not change repository status.
            git_during = subprocess.run(
                args=git_arguments, check=True, capture_output=True, text=True
            ).stdout
            assert git_during == git_before
            assert isinstance(output, torch.Tensor)
            assert output.shape[1] == 100
            assert not torch.is_grad_enabled()
            owner = owners[0]
            assert not owner.training
            assert not owner.trainer.optimizers
            assert owner.trainer.limit_test_batches == 1.0
            assert torch.are_deterministic_algorithms_enabled()
            assert torch.is_deterministic_algorithms_warn_only_enabled()
            assert not torch.backends.cudnn.benchmark
            for key, value in owner.state_dict().items():
                torch.testing.assert_close(
                    actual=value.cpu(),
                    expected=saved["state_dict"][key].cpu(),
                    atol=0.0,
                    rtol=0.0,
                )
            batches.append(output.shape[0])

    registration = (
        torch.nn.modules.module.register_module_module_registration_hook(
            hook=register
        )
    )
    hook = torch.nn.modules.module.register_module_forward_hook(
        hook=observe, with_kwargs=True
    )
    try:
        invoke(source=source, device=device)
    finally:
        registration.remove()
        hook.remove()
    assert batches == [4096, 4096, 1808]
    assert dataset_boundary.calls == [False]
    result = json.loads(s=source.output.read_text(encoding="utf-8"))
    assert result["sample_count"] == 10000
    assert result["source_run_id"] == source.run_id
    assert result["checkpoint_artifact"] == "best/best.ckpt"
    assert (
        result["checkpoint_sha256"]
        == hashlib.sha256(string=checkpoint_bytes).hexdigest()
    )
    assert result["selected_epoch"] == 0
    assert result["selected_global_step"] == 1
    assert source.checkpoint.read_bytes() == checkpoint_bytes
    # FakeData's seeded labels are independent of predictions; obtain the
    # expected number of class-zero targets without using evaluation metrics.
    dataset = FakeData(
        size=10000,
        image_size=(3, 32, 32),
        num_classes=100,
        random_offset=50000,
    )
    labels = [dataset[index][1] for index in range(10000)]
    correct = labels.count(0)
    expected: dict[str, float] = {
        "test_accuracy": correct / 10000,
        "test_loss": math.log(math.exp(2.0) + 99) - 2.0 * correct / 10000,
    }
    if soft:
        tokens = [size * 5 for size in batches]
        dropped = sum(
            count - math.ceil(1.25 * count * 0.75 / 3) for count in tokens
        )
        for layer in range(2):
            prefix = f"test_moe_layer_{layer}_"
            expected.update(
                {
                    f"{prefix}mean_active_experts": 2.0,
                    f"{prefix}k": 1.25,
                    f"{prefix}router_entropy": math.log(3),
                    f"{prefix}tokens_dropped": float(dropped),
                }
            )
            for expert in range(3):
                expected[f"{prefix}capacity_overflow_expert_{expert}"] = float(
                    dropped if expert < 2 else 0
                )
    elif top_k:
        tokens = [size * 5 for size in batches]
        dropped = sum(
            count - math.ceil(top_k * count * 0.75 / 3) for count in tokens
        )
        for layer, probabilities in enumerate(_PROBABILITIES):
            prefix = f"test_moe_layer_{layer}_"
            selected = sorted(
                range(3), key=lambda expert: -probabilities[expert]
            )[:top_k]
            expected.update(
                {
                    f"{prefix}router_entropy": -sum(
                        p * math.log(p) for p in probabilities
                    ),
                    f"{prefix}aux_loss": 3
                    * sum(probabilities[expert] for expert in selected)
                    / top_k,
                    f"{prefix}tokens_dropped": float(dropped),
                }
            )
            for expert, probability in enumerate(probabilities):
                expected.update(
                    {
                        f"{prefix}expert_fraction_expert_{expert}": float(
                            expert in selected
                        )
                        / top_k,
                        f"{prefix}mean_router_prob_expert_{expert}": (
                            probability
                        ),
                        f"{prefix}capacity_overflow_expert_{expert}": float(
                            dropped if expert in selected else 0
                        ),
                    }
                )
    assert result["metrics"].keys() == expected.keys()
    for key, value in expected.items():
        assert result["metrics"][key] == pytest.approx(expected=value)
    evaluation_id = result["evaluation_run_id"]
    evaluation = source.client.get_run(run_id=evaluation_id)
    parent = source.client.get_run(run_id=source.run_id)
    assert evaluation.info.status == parent.info.status == "FINISHED"
    assert evaluation.data.tags["mlflow.parentRunId"] == source.run_id
    assert evaluation.data.tags["source_run_id"] == source.run_id
    assert parent.data.tags["evaluation_run_id"] == evaluation_id
    assert evaluation.data.tags["git_commit"] == parent.data.tags["git_commit"]
    assert evaluation.data.tags["git_dirty"] == (
        "true" if git_before.strip() else "false"
    )
    assert not any(key.startswith("test_") for key in parent.data.metrics)
    for key, value in expected.items():
        assert evaluation.data.metrics[key] == pytest.approx(expected=value)
        assert (
            len(
                source.client.get_metric_history(run_id=evaluation_id, key=key)
            )
            == 1
        )
    destination = tmp_path / "retrieved"
    destination.mkdir()
    for artifact, payload in (
        ("evaluation/results.json", result),
        ("config/resolved.json", source.config),
    ):
        path = source.client.download_artifacts(
            run_id=evaluation_id,
            path=artifact,
            dst_path=str(object=destination),
        )
        assert json.loads(s=Path(path).read_text(encoding="utf-8")) == payload
    source.arguments[source.arguments.index("--output") + 1] = str(
        object=tmp_path / "another.json"
    )
    with pytest.raises(expected_exception=ValueError, match="evaluation"):
        invoke(source=source, device=device)
    assert dataset_boundary.calls == [False]


@pytest.mark.parametrize(
    argnames="invalid", argvalues=["missing", "nan", "zero"]
)
def test_invalid_soft_temperature_fails_before_test_reservation(
    tmp_path: Path,
    device: torch.device,
    cifar_archive: CifarArchive,
    dataset_boundary: DatasetBoundary,
    invalid: str,
) -> None:
    source = make_source(
        tmp_path=tmp_path,
        device=device,
        cifar_archive=cifar_archive,
        top_k=1,
        train=False,
        soft=True,
    )
    saved = torch.load(f=source.checkpoint, weights_only=True)
    if invalid == "missing":
        del saved["state_dict"]["soft_alpha"]
    else:
        saved["state_dict"]["soft_alpha"].fill_(
            value=float("nan") if invalid == "nan" else 0.0
        )
    torch.save(obj=saved, f=source.checkpoint)
    source.client.log_artifact(
        run_id=source.run_id,
        local_path=str(object=source.checkpoint),
        artifact_path="best",
    )
    # Regression: invalid checkpoint alpha must not consume once-only testing.
    with pytest.raises(
        expected_exception=(
            RuntimeError if invalid == "missing" else ValueError
        ),
        match="soft_alpha" if invalid == "missing" else "temperature",
    ):
        invoke(source=source, device=device)
    assert dataset_boundary.calls == []
    assert not source.output.exists()
    assert (
        "evaluation_run_id"
        not in source.client.get_run(run_id=source.run_id).data.tags
    )
    assert (
        len(
            source.client.search_runs(
                experiment_ids=[
                    source.client.get_run(
                        run_id=source.run_id
                    ).info.experiment_id
                ]
            )
        )
        == 1
    )


def test_duplicate_validation_steps_cannot_replace_a_missing_epoch(
    source: SourceRun,
    dataset_boundary: DatasetBoundary,
    device: torch.device,
) -> None:
    # Duplicate steps previously stood in for a missing validation epoch.
    parent = source.client.get_run(run_id=source.run_id)
    malformed = source.client.create_run(
        experiment_id=parent.info.experiment_id,
    )
    malformed_id = malformed.info.run_id
    source.client.log_dict(
        run_id=malformed_id,
        dictionary=source.config,
        artifact_file="config/resolved.json",
    )
    metadata = source.client.download_artifacts(
        run_id=source.run_id, path="best/metadata.yaml"
    )
    for artifact in (source.checkpoint, Path(metadata)):
        source.client.log_artifact(
            run_id=malformed_id,
            local_path=str(object=artifact),
            artifact_path="best",
        )
    source.client.log_batch(
        run_id=malformed_id,
        metrics=[
            Metric(key="val_accuracy", value=1.0, timestamp=1, step=0),
            Metric(key="val_accuracy", value=0.5, timestamp=2, step=0),
        ],
    )
    source.client.set_terminated(run_id=malformed_id, status="FINISHED")
    history = source.client.get_metric_history(
        run_id=malformed_id, key="val_accuracy"
    )
    assert len(history) == 2
    assert [metric.step for metric in history] == [0, 0]
    source.arguments[source.arguments.index("--run-id") + 1] = malformed_id
    with pytest.raises(
        expected_exception=ValueError, match="validation history"
    ):
        invoke(source=source, device=device)
    assert dataset_boundary.calls == []
    assert not source.output.exists()
    assert (
        "evaluation_run_id"
        not in source.client.get_run(run_id=malformed_id).data.tags
    )
    assert (
        len(
            source.client.search_runs(
                experiment_ids=[parent.info.experiment_id]
            )
        )
        == 2
    )


@pytest.mark.parametrize(
    argnames="invalid",
    argvalues=["existing-output", "symlink-output", "output-suffix"],
)
def test_invalid_output_fails_before_tracking_access(
    tmp_path: Path, invalid: str
) -> None:
    evaluation = import_module(name="moe_experiments.training.evaluate")
    database = tmp_path / "tracking" / "mlflow.db"
    root = tmp_path / "data"
    repository = tmp_path / "repository"
    output = tmp_path / "test.json"
    target = tmp_path / "missing.json"
    if invalid == "existing-output":
        output.write_text(data="preserve", encoding="utf-8")
    elif invalid == "symlink-output":
        output.symlink_to(target=target)
    else:
        output = tmp_path / "result.txt"

    exception = ValueError if invalid == "output-suffix" else FileExistsError
    message = (
        "must end in .json" if invalid == "output-suffix" else "already exists"
    )
    with pytest.raises(expected_exception=exception, match=message):
        evaluation.evaluate(
            tracking_database=database,
            run_id="unused",
            checkpoint_artifact="best/best.ckpt",
            root=root,
            repository=repository,
            output=output,
        )

    assert not database.parent.exists()
    assert not root.exists()
    assert not repository.exists()
    assert not target.exists()
    if invalid == "existing-output":
        assert output.read_text(encoding="utf-8") == "preserve"
    elif invalid == "symlink-output":
        assert output.is_symlink()
        assert output.readlink() == target
    else:
        assert not output.exists()


@pytest.mark.parametrize(
    "invalid",
    [
        "failed",
        "running",
        "reserved",
        "missing-artifact",
        "bad-path",
        "metadata",
        "score",
        "epoch",
        "config",
        "cardinality",
    ],
)
def test_preflight_rejects_invalid_inputs_without_reservation_or_inference(
    source: SourceRun,
    tmp_path: Path,
    dataset_boundary: DatasetBoundary,
    device: torch.device,
    invalid: str,
) -> None:
    if invalid in ("failed", "running"):
        source.client.set_terminated(
            run_id=source.run_id,
            status="FAILED" if invalid == "failed" else "RUNNING",
        )
    elif invalid == "reserved":
        source.client.set_tag(
            run_id=source.run_id, key="evaluation_run_id", value="previous"
        )
    elif invalid in ("missing-artifact", "bad-path"):
        source.arguments[
            source.arguments.index("--checkpoint-artifact") + 1
        ] = "missing/missing.ckpt" if invalid == "missing-artifact" else "../x"
    elif invalid == "metadata":
        metadata = tmp_path / "metadata.yaml"
        metadata.write_text(
            data=yaml.safe_dump(data={"Checkpoint": {"monitor": "val_loss"}}),
            encoding="utf-8",
        )
        source.client.log_artifact(
            run_id=source.run_id,
            local_path=str(object=metadata),
            artifact_path="best",
        )
    elif invalid in ("score", "epoch"):
        saved = torch.load(f=source.checkpoint, weights_only=True)
        if invalid == "epoch":
            saved["epoch"] = 1
        else:
            for callback in saved["callbacks"].values():
                if callback.get("monitor") == "val_accuracy":
                    callback["best_model_score"] = torch.tensor(
                        data=0.25, device=device
                    )
        torch.save(obj=saved, f=source.checkpoint)
        source.client.log_artifact(
            run_id=source.run_id,
            local_path=str(object=source.checkpoint),
            artifact_path="best",
        )
    elif invalid == "config":
        config = ExperimentConfig.model_validate(obj=source.config)
        config.model.d_model = 12
        source.client.log_dict(
            run_id=source.run_id,
            dictionary=config.model_dump(mode="json"),
            artifact_file="config/resolved.json",
        )
    else:
        dataset_boundary.sizes[False] = 9999
    exception: type[Exception] = {
        "missing-artifact": MlflowException,
        "config": RuntimeError,
    }.get(invalid, ValueError)
    with pytest.raises(expected_exception=exception):
        invoke(source=source, device=device)
    parent = source.client.get_run(run_id=source.run_id)
    assert parent.data.tags.get("evaluation_run_id") == (
        "previous" if invalid == "reserved" else None
    )
    assert (
        len(
            source.client.search_runs(
                experiment_ids=[parent.info.experiment_id]
            )
        )
        == 1
    )
    assert dataset_boundary.calls == (
        [False] if invalid == "cardinality" else []
    )
    assert not source.output.exists()


def test_post_reservation_write_failure_stays_failed_and_cannot_retry(
    source: SourceRun,
    dataset_boundary: DatasetBoundary,
    device: torch.device,
) -> None:
    def interfere(
        module: torch.nn.Module,
        inputs: tuple[object, ...],
        output: object,
    ) -> None:
        if (
            isinstance(module, torch.nn.Linear)
            and module.out_features == 100
            and not source.output.exists()
        ):
            source.output.write_text(data="external file", encoding="utf-8")

    hook = torch.nn.modules.module.register_module_forward_hook(hook=interfere)
    try:
        with pytest.raises(expected_exception=FileExistsError):
            invoke(source=source, device=device)
    finally:
        hook.remove()
    parent = source.client.get_run(run_id=source.run_id)
    evaluation_id = parent.data.tags["evaluation_run_id"]
    assert source.client.get_run(run_id=evaluation_id).info.status == "FAILED"
    assert parent.info.status == "FINISHED"
    assert source.output.read_text(encoding="utf-8") == "external file"
    source.arguments[source.arguments.index("--output") + 1] = str(
        object=source.output.parent / "retry.json"
    )
    with pytest.raises(expected_exception=ValueError, match="evaluation"):
        invoke(source=source, device=device)
    assert dataset_boundary.calls == [False]


def test_missing_tracking_database_is_not_created(
    tmp_path: Path,
) -> None:
    evaluation = import_module(name="moe_experiments.training.evaluate")
    database = tmp_path / "absent" / "mlflow.db"
    with pytest.raises(expected_exception=FileNotFoundError):
        evaluation.evaluate(
            tracking_database=database,
            run_id="unused",
            checkpoint_artifact="best/best.ckpt",
            root=tmp_path / "data",
            repository=_ROOT,
            output=tmp_path / "test.json",
        )
    assert not database.parent.exists()
