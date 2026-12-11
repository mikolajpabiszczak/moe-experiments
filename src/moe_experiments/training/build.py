"""Assemble and preflight production components from resolved configuration."""

from pathlib import Path

import torch
from lightning.pytorch import seed_everything

from moe_experiments.config.experiment import ExperimentConfig
from moe_experiments.data.datamodule import CIFAR100DataModule
from moe_experiments.models.vit import ViT
from moe_experiments.training.module import ClassificationModule
from moe_experiments.training.publication import PublishedTraining


def validate_execution_preflight(*, config: ExperimentConfig) -> None:
    """Reject unsupported execution settings before starting lifecycle work.

    Args:
        config: Resolved experiment configuration to check.

    Raises:
        ValueError: If soft routing requests a nonzero auxiliary loss weight.
        RuntimeError: If the requested CUDA or MPS device is unavailable.
    """
    moe = config.model.moe
    if (
        moe is not None
        and moe.routing_mode == "soft_moe"
        and moe.aux_loss_weight != 0.0
    ):
        raise ValueError("soft_moe requires aux_loss_weight=0.0")

    device = config.runtime.device
    if device == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("Requested CUDA device is unavailable")
    if device == "mps" and not torch.backends.mps.is_available():
        raise RuntimeError("Requested MPS device is unavailable")


def build_cifar100_data_module(
    *, config: ExperimentConfig, root: Path, split_path: Path | None
) -> CIFAR100DataModule:
    """Construct a data module without resolving paths or preparing data.

    Args:
        config: Resolved experiment configuration with model and data settings.
        root: Resolved prepared CIFAR-100 root.
        split_path: Resolved persisted split path, or None for test-only setup.

    Returns:
        Data module ready for the caller to prepare and set up.

    Raises:
        ValueError: If model settings are incompatible with native CIFAR-100
            or dropping incomplete batches would leave no training batches.
    """
    settings = config.model
    data = config.data
    return CIFAR100DataModule(
        root=root,
        split_path=split_path,
        seed=config.seed,
        image_size=settings.image_size,
        in_channels=settings.in_channels,
        num_classes=settings.num_classes,
        dataset=data.dataset,
        train_size=data.train_size,
        val_size=data.val_size,
        split_seed=data.split_seed,
        crop_padding=data.crop_padding,
        horizontal_flip_prob=data.horizontal_flip_prob,
        autoaugment=data.autoaugment,
        batch_size=data.batch_size,
        num_workers=data.num_workers,
        pin_memory=data.pin_memory,
        train_drop_last=data.train_drop_last,
    )


def build_classification_module(
    *, config: ExperimentConfig
) -> ClassificationModule:
    """Construct a ViT and its classification module without lifecycle work.

    Only the ViT is initialized on the configured device. The caller owns
    device availability checks, seeding, data, tracking and checkpoint loading.

    Args:
        config: Resolved experiment configuration with explicit model,
            optimization and runtime settings.

    Returns:
        Classification module retaining the newly initialized ViT.

    Raises:
        ValueError: If model settings are operationally incompatible or soft
            temperature/auxiliary settings do not match the model.
        RuntimeError: If PyTorch cannot initialize on the configured device.
    """
    settings = config.model
    moe = settings.moe
    with torch.device(device=config.runtime.device):
        model = ViT(
            image_size=settings.image_size,
            patch_size=settings.patch_size,
            in_channels=settings.in_channels,
            num_classes=settings.num_classes,
            d_model=settings.d_model,
            num_layers=settings.num_layers,
            num_heads=settings.num_heads,
            ffn_hidden_dim=settings.ffn_hidden_dim,
            dropout=settings.dropout,
            attention_dropout=settings.attention_dropout,
            cls_init_std=settings.cls_init_std,
            num_experts=moe.num_experts if moe is not None else None,
            expert_hidden_dim=moe.expert_hidden_dim
            if moe is not None
            else None,
            capacity_factor=moe.capacity_factor if moe is not None else None,
            top_k=moe.top_k if moe is not None else 1,
            k_target=moe.k_target if moe is not None else None,
            learn_k=moe.learn_k if moe is not None else False,
            tau=moe.tau if moe is not None else None,
            hard_threshold_coeff=moe.hard_threshold_coeff
            if moe is not None
            else None,
        )
    optim = config.optim
    return ClassificationModule(
        model=model,
        lr=optim.optimizer.lr,
        weight_decay=optim.optimizer.weight_decay,
        betas=optim.optimizer.betas,
        eps=optim.optimizer.eps,
        warmup_epochs=optim.warmup_epochs,
        min_lr=optim.min_lr,
        label_smoothing=optim.label_smoothing,
        alpha_start=moe.alpha_start if moe is not None else None,
        alpha_end=moe.alpha_end if moe is not None else None,
        aux_loss_weight=moe.aux_loss_weight if moe is not None else 0.0,
    )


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
    checkpoint = torch.load(
        f=published.best_checkpoint, map_location="cpu", weights_only=True
    )
    module.load_state_dict(state_dict=checkpoint["state_dict"], strict=True)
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
