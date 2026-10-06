from jaxtyping import Float, Int
from torch import Tensor
from torch.nn import functional as F


def load_balancing_loss(
    *,
    router_probabilities: Float[Tensor, "B L E"],
    expert_indices: Int[Tensor, "B L"],
) -> Float[Tensor, ""]:
    """Measure top-1 requested-load imbalance before capacity filtering.

    Args:
        router_probabilities: Full softmax probabilities shaped (B, L, E),
            where B is batch size, L is token count and E is expert count.
            Include all tokens, even those dropped by capacity handling.
        expert_indices: Corresponding int64 top-1 expert indices shaped
            (B, L), with values in [0, E), before capacity filtering.

    Returns:
        Scalar E * sum_i(f_i * P_i), where f_i is the selected-token
        fraction and P_i the mean probability over all B * L tokens.
        Gradients flow through probabilities, not assignment counts.
        No auxiliary weight or cross-layer aggregation is applied.

    Raises:
        ValueError: If probabilities are empty or token shapes do not match.
        RuntimeError: If indices are outside [0, E), or PyTorch rejects
            dtypes or devices.
    """
    if (
        router_probabilities.numel() == 0
        or expert_indices.shape != router_probabilities.shape[:2]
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
    )  # (B, L, E)
    fractions = assignments.to(dtype=router_probabilities.dtype).mean(
        dim=(0, 1)
    )  # (E,)
    mean_probabilities = router_probabilities.mean(dim=(0, 1))  # (E,)
    return num_experts * (fractions * mean_probabilities).sum()
