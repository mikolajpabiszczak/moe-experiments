from dataclasses import dataclass
from typing import Final

from jaxtyping import Float, Int
from torch import Tensor

_EXPERT_SHAPE: Final[str] = "E"


@dataclass(frozen=True)
class SoftRoutingMetrics:
    """Describe soft routing with detached, device-local tensors.

    Args:
        mean_active_experts: Scalar mean positive sparse gates per token,
            after thresholding but before capacity filtering.
        k: Scalar continuous layer budget for this forward.
        router_entropy: Scalar mean natural-log entropy of full continuous
            gates normalized across experts, before thresholding or capacity.
        tokens_dropped: Scalar int64 tokens with no retained assignment.
        capacity_overflow: Int64 rejected-assignment counts shaped (E,).
        token_count: Total routed tokens B * L, including CLS and overflow.
        capacity: Maximum accepted assignments per expert for this forward.
    """

    mean_active_experts: Float[Tensor, ""]
    k: Float[Tensor, ""]
    router_entropy: Float[Tensor, ""]
    tokens_dropped: Int[Tensor, ""]
    capacity_overflow: Int[Tensor, _EXPERT_SHAPE]
    token_count: int
    capacity: int


@dataclass(frozen=True)
class RoutingMetrics:
    """Describe one MoE layer's routing with detached, device-local tensors.

    Args:
        expert_fraction: Pre-capacity assignment fractions shaped (E,),
            normalized by top_k * B * L.
        mean_router_prob: Mean full softmax probabilities shaped (E,).
        router_entropy: Scalar mean per-token entropy in natural-log units.
        tokens_dropped: Scalar int64 count of tokens with no retained
            assignment.
        capacity_overflow: Int64 rejected-assignment counts shaped (E,).
        aux_loss: Scalar unweighted pre-capacity balancing loss, detached
            from the separate differentiable auxiliary-loss return.
        token_count: Total routed tokens B * L, including CLS and overflow.
        capacity: Maximum accepted assignments per expert for this forward.
    """

    expert_fraction: Float[Tensor, _EXPERT_SHAPE]
    mean_router_prob: Float[Tensor, _EXPERT_SHAPE]
    router_entropy: Float[Tensor, ""]
    tokens_dropped: Int[Tensor, ""]
    capacity_overflow: Int[Tensor, _EXPERT_SHAPE]
    aux_loss: Float[Tensor, ""]
    token_count: int
    capacity: int
