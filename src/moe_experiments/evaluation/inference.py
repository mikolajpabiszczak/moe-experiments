"""Shared post-training inference preparation."""

from pathlib import Path

import torch
from lightning.pytorch import seed_everything

from moe_experiments.data.datamodule import CIFAR100DataModule
from moe_experiments.training.build import (
    build_cifar100_data_module,
    build_classification_module,
    validate_execution_preflight,
)
from moe_experiments.training.module import ClassificationModule
from moe_experiments.training.publication import PublishedTraining


def prepare_inference(
    *, published: PublishedTraining, root: Path
) -> tuple[ClassificationModule, CIFAR100DataModule]:
    """Prepare a saved training model and the official test data.

    Args:
        published: Verified training publication with config and checkpoint.
        root: Prepared CIFAR-100 root.

    Returns:
        Classification module with restored Best weights and test-only data.

    Raises:
        OSError: If prepared data or checkpoint files cannot be accessed.
        RuntimeError: If execution preflight or checkpoint restoration fails.
        ValueError: If execution or selected checkpoint state is invalid.
    """
    config = published.config
    validate_execution_preflight(config=config)
    seed_everything(seed=config.seed, workers=True)
    module = build_classification_module(config=config)
    module.load_state_dict(state_dict=published.state_dict, strict=True)
    if module.soft_alpha is not None and (
        not torch.isfinite(input=module.soft_alpha).item()
        or module.soft_alpha.item() <= 0.0
    ):
        raise ValueError(
            "Selected soft temperature must be finite and positive"
        )
    data_module = build_cifar100_data_module(
        config=config, root=root.resolve(), split_path=None
    )
    data_module.prepare_data()
    data_module.setup(stage="test")
    return module, data_module
