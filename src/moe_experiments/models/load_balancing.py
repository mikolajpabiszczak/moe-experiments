from jaxtyping import Float, Int
from torch import Tensor
from torch.nn import functional as F


def load_balancing_loss(
    *,
    router_probabilities: Float[Tensor, "B L E"],
    expert_indices: Int[Tensor, "B L"] | Int[Tensor, "B L K"],
) -> Float[Tensor, ""]:
    """Measure requested-load imbalance before capacity filtering.

    Args:
        router_probabilities: Full softmax probabilities shaped (B, L, E),
            where B is batch size, L is token count and E is expert count.
            Include all tokens, even those dropped by capacity handling.
        expert_indices: Corresponding int64 top-1 indices shaped (B, L)
            or top-k indices shaped (B, L, K), with values in [0, E),
            before capacity filtering.

    Returns:
        Scalar E * sum_i(f_i * P_i), where f_i is the requested-assignment
        fraction over K * B * L assignments and P_i the mean probability
        over all B * L tokens. For top-1 indices K equals one.
        Gradients flow through probabilities, not assignment counts.
        No auxiliary weight or cross-layer aggregation is applied.

    Raises:
        ValueError: If probabilities are not rank 3, indices are not rank 2
            or 3, inputs are empty, or token shapes do not match.
        RuntimeError: If indices are outside [0, E), or PyTorch rejects
            dtypes or devices.
    """
    if router_probabilities.ndim != 3 or expert_indices.ndim not in (2, 3):
        raise ValueError(
            "Expected rank-3 router probabilities and rank-2 or rank-3 "
            "expert indices"
        )
    if (
        router_probabilities.numel() == 0
        or expert_indices.numel() == 0
        or expert_indices.shape[:2] != router_probabilities.shape[:2]
    ):
        raise ValueError(
            "Expected nonempty router probabilities and matching token shapes"
        )

    num_experts = router_probabilities.shape[-1]
    # MPS reports invalid scatter indices asynchronously, possibly at shutdown.
    if ((expert_indices < 0) | (expert_indices >= num_experts)).any().item():
        raise RuntimeError(f"Expert indices must be in [0, {num_experts})")
    # PyTorch names this input at runtime but tensor in its type stub.
    assignments = F.one_hot(
        expert_indices, num_classes=num_experts
    )  # (B, L, E) or (B, L, K, E)
    assignments = assignments.reshape(shape=(-1, num_experts))  # (K*T, E)
    fractions = assignments.to(dtype=router_probabilities.dtype).mean(
        dim=0
    )  # (E,)
    mean_probabilities = router_probabilities.mean(dim=(0, 1))  # (E,)
    return num_experts * (fractions * mean_probabilities).sum()
