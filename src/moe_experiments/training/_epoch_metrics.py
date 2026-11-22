"""Name the epoch metrics shared by training and publication."""

from typing import Final, Literal

type Stage = Literal["train", "val", "test"]
type RoutingMode = Literal["top_k", "soft_moe"]

TRAIN_CLASSIFICATION_LOSS: Final[str] = "train_classification_loss"
TRAIN_AUX_LOSS: Final[str] = "train_aux_loss"


def loss_name(*, stage: Stage) -> str:
    """Name the overall loss for the supplied stage.

    Args:
        stage: Training, validation or test.

    Returns:
        The persisted epoch loss key.
    """
    return f"{stage}_loss"


def accuracy_name(*, stage: Stage) -> str:
    """Name the accuracy for the supplied stage.

    Args:
        stage: Training, validation or test.

    Returns:
        The persisted epoch accuracy key.
    """
    return f"{stage}_accuracy"


def _routing_prefix(*, stage: Stage, layer: int) -> str:
    return f"{stage}_moe_layer_{layer}_"


def routing_mean_names(
    *, stage: Stage, layer: int, routing_mode: RoutingMode, num_experts: int
) -> tuple[str, ...]:
    """Name a routing layer's token-weighted means in logging order.

    Args:
        stage: Training, validation or test.
        layer: Zero-based transformer block index.
        routing_mode: Top-k or soft routing diagnostics.
        num_experts: Number of experts in the layer.

    Returns:
        The mean keys in the order used to pack the accumulated values.
    """
    prefix = _routing_prefix(stage=stage, layer=layer)
    entropy = f"{prefix}router_entropy"
    if routing_mode == "soft_moe":
        return (f"{prefix}mean_active_experts", f"{prefix}k", entropy)
    return (
        entropy,
        f"{prefix}aux_loss",
        *(
            f"{prefix}expert_fraction_expert_{expert}"
            for expert in range(num_experts)
        ),
        *(
            f"{prefix}mean_router_prob_expert_{expert}"
            for expert in range(num_experts)
        ),
    )


def routing_count_names(
    *, stage: Stage, layer: int, num_experts: int
) -> tuple[str, tuple[str, ...]]:
    """Name the rejection counts shared by both routing modes.

    Args:
        stage: Training, validation or test.
        layer: Zero-based transformer block index.
        num_experts: Number of experts in the layer.

    Returns:
        The dropped-token key and overflow keys in expert-index order.
    """
    prefix = _routing_prefix(stage=stage, layer=layer)
    return f"{prefix}tokens_dropped", tuple(
        f"{prefix}capacity_overflow_expert_{expert}"
        for expert in range(num_experts)
    )


def required_training_names(
    *,
    routing_mode: RoutingMode | None,
    num_layers: int,
    num_experts: int,
    auxiliary_training: bool,
) -> set[str]:
    """Build the required train and validation epoch history inventory.

    Args:
        routing_mode: Top-k, soft, or None for dense models.
        num_layers: Number of transformer blocks, all routed for MoE models.
        num_experts: Experts per routed block, unused for dense models.
        auxiliary_training: Whether the auxiliary loss weight is positive.

    Returns:
        Required epoch keys, excluding test and learning-rate metrics.
    """
    stages: tuple[Stage, ...] = ("train", "val")
    names = {loss_name(stage=stage) for stage in stages}
    names.update(accuracy_name(stage=stage) for stage in stages)
    if routing_mode is None:
        return names
    if routing_mode == "top_k" and auxiliary_training:
        names.update((TRAIN_CLASSIFICATION_LOSS, TRAIN_AUX_LOSS))
    for stage in stages:
        for layer in range(num_layers):
            names.update(
                routing_mean_names(
                    stage=stage,
                    layer=layer,
                    routing_mode=routing_mode,
                    num_experts=num_experts,
                )
            )
            dropped, overflow = routing_count_names(
                stage=stage, layer=layer, num_experts=num_experts
            )
            names.add(dropped)
            names.update(overflow)
    return names
