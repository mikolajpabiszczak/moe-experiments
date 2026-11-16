import subprocess
import warnings
from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path
from typing import Literal

import pytest
import torch
from lightning.fabric.utilities.warnings import PossibleUserWarning
from lightning.pytorch import Callback, Trainer
from lightning.pytorch.loggers import Logger
from torch import Tensor
from torch.utils.data import DataLoader, TensorDataset

from moe_experiments.models.vit import ViT
from moe_experiments.training.module import ClassificationModule


@pytest.fixture
def module(device: torch.device) -> ClassificationModule:
    torch.manual_seed(seed=0)
    with device:
        model = ViT(
            image_size=4,
            patch_size=2,
            in_channels=3,
            num_classes=3,
            d_model=8,
            num_layers=1,
            num_heads=2,
            ffn_hidden_dim=16,
            dropout=0.0,
            attention_dropout=0.0,
            cls_init_std=0.02,
        )
        return ClassificationModule(
            label_smoothing=0.0,
            alpha_start=None,
            alpha_end=None,
            model=model,
            lr=0.03,
            weight_decay=0.05,
            betas=(0.9, 0.999),
            eps=1e-8,
            warmup_epochs=1,
            min_lr=0.003,
        )


def set_constant_logits(
    *, module: ClassificationModule, device: torch.device
) -> None:
    with torch.no_grad():
        module.model.head.weight.zero_()
        module.model.head.bias.copy_(
            other=torch.tensor(data=[2.0, 0.0, -1.0], device=device)
        )


def make_loader(
    *, device: torch.device, labels: list[int]
) -> DataLoader[tuple[Tensor, ...]]:
    torch.manual_seed(seed=1)
    images = torch.randn(size=(len(labels), 3, 4, 4), device=device)
    targets = torch.tensor(data=labels, device=device)
    return DataLoader(
        dataset=TensorDataset(images, targets),
        batch_size=3,
        shuffle=False,
        num_workers=0,
    )


def make_trainer(
    *,
    device: torch.device,
    tmp_path: Path,
    epochs: int = 1,
    accumulate_grad_batches: int = 1,
    gradient_clip_val: float = 1.0,
    callbacks: list[Callback] | None = None,
    logger: Logger | bool = False,
    log_every_n_steps: int | None = None,
    limit_train_batches: int | None = None,
) -> Trainer:
    with device_advisories(device=device):
        trainer = Trainer(
            accelerator="gpu" if device.type == "cuda" else device.type,
            devices=1,
            default_root_dir=tmp_path,
            max_epochs=epochs,
            accumulate_grad_batches=accumulate_grad_batches,
            gradient_clip_val=gradient_clip_val,
            gradient_clip_algorithm="norm",
            callbacks=callbacks,
            num_sanity_val_steps=0,
            logger=logger,
            log_every_n_steps=log_every_n_steps,
            limit_train_batches=limit_train_batches,
            enable_checkpointing=False,
            enable_progress_bar=False,
            enable_model_summary=False,
        )
    return trainer


@contextmanager
def device_advisories(
    *,
    device: torch.device,
    allow_mps_determinism_warnings: bool = False,
) -> Iterator[None]:
    with warnings.catch_warnings():
        if device.type == "cpu":
            warnings.filterwarnings(
                action="ignore",
                message=r"GPU available but not used",
                category=PossibleUserWarning,
            )
        if device.type == "mps" and allow_mps_determinism_warnings:
            warnings.filterwarnings(
                action="ignore",
                message=(
                    r"(index_put_with_accumulate_mps|scatter_reduce_mps)"
                    r" does not have a deterministic implementation"
                ),
                category=UserWarning,
                module=(
                    r"(moe_experiments\.models\.moe"
                    r"|moe_experiments\.models\.moe\.ffn"
                    r"|torch\.autograd\.graph)$"
                ),
            )
        yield


@contextmanager
def unattached_logging() -> Iterator[None]:
    with warnings.catch_warnings():
        warnings.filterwarnings(
            action="ignore",
            message=r".*self\.trainer.*not registered",
            category=UserWarning,
        )
        yield


@contextmanager
def loader_advisory(
    *, stage: Literal["train", "val", "test"]
) -> Iterator[None]:
    stages = ("train", "val") if stage == "train" else (stage,)
    with warnings.catch_warnings():
        for name in stages:
            warnings.filterwarnings(
                action="ignore",
                message=rf".*{name}_dataloader.*does not have many workers",
                category=PossibleUserWarning,
            )
        warnings.filterwarnings(
            action="ignore",
            message=r".*LeafSpec.*deprecated",
            category=FutureWarning,
            module=(
                r"(lightning\.pytorch\.utilities\._pytree"
                r"|torch\.utils\._pytree)$"
            ),
        )
        yield


def run_git(*, repository: Path, arguments: list[str]) -> str:
    result = subprocess.run(
        args=["git", "-C", str(object=repository), *arguments],
        check=True,
        capture_output=True,
        text=True,
    )
    return result.stdout.strip()


def create_clean_repository(*, repository: Path) -> Path:
    repository.mkdir(parents=True)
    run_git(
        repository=repository,
        arguments=["init", "--quiet", "--initial-branch=main"],
    )
    run_git(
        repository=repository,
        arguments=["config", "user.name", "Training Test"],
    )
    run_git(
        repository=repository,
        arguments=[
            "config",
            "user.email",
            "training-test@example.invalid",
        ],
    )
    marker = repository / "source.txt"
    marker.write_text(data="committed training fixture\n", encoding="utf-8")
    run_git(repository=repository, arguments=["add", "source.txt"])
    run_git(
        repository=repository,
        arguments=["commit", "--quiet", "--message", "fixture"],
    )
    return repository
