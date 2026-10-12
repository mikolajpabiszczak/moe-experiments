import re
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
from torchmetrics.classification import MulticlassAccuracy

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


def assert_accuracy_reset(*, metric: MulticlassAccuracy) -> None:
    assert metric.update_count == 0
    for state in metric.metric_state.values():
        assert isinstance(state, Tensor)
        assert torch.count_nonzero(input=state) == 0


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
) -> Trainer:
    with warnings.catch_warnings(record=True) as caught:
        if device.type == "cpu":
            warnings.filterwarnings(
                action="always",
                message=r"GPU available but not used\.",
                category=PossibleUserWarning,
            )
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
            enable_checkpointing=False,
            enable_progress_bar=False,
            enable_model_summary=False,
        )
    for warning in caught:
        assert device.type == "cpu"
        assert issubclass(warning.category, PossibleUserWarning)
        assert str(warning.message).startswith("GPU available but not used.")
    return trainer


@contextmanager
def loader_advisory(
    *, stage: Literal["train", "val", "test"]
) -> Iterator[None]:
    stages = ("train", "val") if stage == "train" else (stage,)
    messages = tuple(
        f"The '{name}_dataloader' does not have many workers"
        for name in stages
    )
    deprecation = (
        "`isinstance(treespec, LeafSpec)` is deprecated, use "
        "`isinstance(treespec, TreeSpec) and treespec.is_leaf()` instead."
    )
    with warnings.catch_warnings(record=True) as caught:
        for message in messages:
            warnings.filterwarnings(
                action="always", message=message, category=PossibleUserWarning
            )
        warnings.filterwarnings(
            action="always",
            message=re.escape(deprecation),
            category=FutureWarning,
            module=(
                r"(lightning\.pytorch\.utilities\._pytree"
                r"|torch\.utils\._pytree)$"
            ),
        )
        yield
    for warning in caught:
        if issubclass(warning.category, FutureWarning):
            assert str(warning.message) == deprecation
            assert warning.filename.endswith(
                (
                    "/lightning/pytorch/utilities/_pytree.py",
                    "/torch/utils/_pytree.py",
                )
            )
        else:
            assert issubclass(warning.category, PossibleUserWarning)
            assert str(warning.message).startswith(messages)
