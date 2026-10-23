"""Assemble production classification models from resolved configuration."""

import torch

from moe_experiments.config.experiment import ExperimentConfig
from moe_experiments.models.vit import ViT
from moe_experiments.training.module import ClassificationModule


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
