from typing import override

from jaxtyping import Float, Int
from torch import Tensor, nn


class TopKRouter(nn.Module):
    """Select distinct experts per token using raw softmax probability gates.

    Args:
        d_model: Positive input embedding width from validated configuration.
        num_experts: Positive expert count from validated configuration.
        top_k: Selected expert count in [1, num_experts] from validated
            configuration.
    """

    def __init__(self, *, d_model: int, num_experts: int, top_k: int) -> None:
        super().__init__()
        self.d_model = d_model
        self.top_k = top_k
        self.proj = nn.Linear(
            in_features=d_model, out_features=num_experts, bias=True
        )

    @override
    def forward(
        self, x: Float[Tensor, "B L D"]
    ) -> tuple[
        Float[Tensor, "B L E"], Int[Tensor, "B L K"], Float[Tensor, "B L K"]
    ]:
        """Return expert probabilities, top-k indices and raw gate weights.

        Args:
            x: Already-normalized floating-point tokens shaped (B, L, D),
                where B is batch size, L is token count and D equals d_model.

        Returns:
            Full softmax probabilities shaped (B, L, E), selected int64
            expert indices shaped (B, L, K), and selected raw probabilities
            shaped (B, L, K), where E is num_experts and K is top_k.
            Selection follows descending probability, with lower expert
            indices first on ties. Gradients flow through probabilities and
            gates, not through discrete selection. No router noise is added.

        Raises:
            ValueError: If the input embedding width differs from d_model.
        """
        if x.shape[-1] != self.d_model:
            raise ValueError(
                f"Expected embedding width {self.d_model}, got {x.shape[-1]}"
            )

        logits = self.proj(input=x)  # (B, L, E)
        probabilities = logits.softmax(dim=-1)
        if self.top_k == 1:
            # Preserve the existing top-1 selection and gradient behavior.
            gates, indices = probabilities.max(dim=-1)  # each (B, L)
            return (
                probabilities,
                indices.unsqueeze(dim=-1),
                gates.unsqueeze(dim=-1),
            )
        # Stable sorting chooses lower expert indices on exact ties.
        indices = probabilities.argsort(dim=-1, descending=True, stable=True)[
            :, :, : self.top_k
        ]  # (B, L, K)
        gates = probabilities.gather(dim=-1, index=indices)  # (B, L, K)
        return probabilities, indices, gates


class Top1Router(TopKRouter):
    """Select one expert per token using a raw softmax probability gate.

    Args:
        d_model: Positive input embedding width from validated configuration.
        num_experts: Positive expert count from validated configuration.
    """

    def __init__(self, *, d_model: int, num_experts: int) -> None:
        super().__init__(d_model=d_model, num_experts=num_experts, top_k=1)

    @override
    def forward(
        self, x: Float[Tensor, "B L D"]
    ) -> tuple[
        Float[Tensor, "B L E"], Int[Tensor, "B L"], Float[Tensor, "B L"]
    ]:
        """Return expert probabilities, top-1 indices and raw gate weights.

        Args:
            x: Already-normalized tokens shaped (B, L, D), with D=d_model.

        Returns:
            Full softmax probabilities (B, L, E), selected int64 indices
            (B, L) and raw gates (B, L). Ties choose the lowest expert
            index; gradients flow through probabilities and gates only.

        Raises:
            ValueError: If the input embedding width differs from d_model.
        """
        probabilities, indices, gates = super().forward(x=x)
        return probabilities, indices.squeeze(dim=-1), gates.squeeze(dim=-1)
