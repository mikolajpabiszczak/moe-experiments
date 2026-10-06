from typing import override

from jaxtyping import Float, Int
from torch import Tensor, nn


class Top1Router(nn.Module):
    """Select one expert per token using a raw softmax probability gate.

    Args:
        d_model: Positive input embedding width from validated configuration.
        num_experts: Positive expert count from validated configuration.
    """

    def __init__(self, *, d_model: int, num_experts: int) -> None:
        super().__init__()
        self.d_model = d_model
        self.proj = nn.Linear(
            in_features=d_model, out_features=num_experts, bias=True
        )

    @override
    def forward(
        self, x: Float[Tensor, "B L D"]
    ) -> tuple[
        Float[Tensor, "B L E"], Int[Tensor, "B L"], Float[Tensor, "B L"]
    ]:
        """Return expert probabilities, top-1 indices and raw gate weights.

        Args:
            x: Already-normalized floating-point tokens shaped (B, L, D),
                where B is batch size, L is token count and D equals d_model.

        Returns:
            Full softmax probabilities shaped (B, L, E), selected int64
            expert indices shaped (B, L), and selected raw probabilities
            shaped (B, L), where E is num_experts. Ties choose the lowest
            expert index. Gradients flow through probabilities and gates,
            not through discrete selection. No router noise is added.

        Raises:
            ValueError: If the input embedding width differs from d_model.
        """
        if x.shape[-1] != self.d_model:
            raise ValueError(
                f"Expected embedding width {self.d_model}, got {x.shape[-1]}"
            )

        logits = self.proj(input=x)  # (B, L, E)
        probabilities = logits.softmax(dim=-1)
        # max retains the selected gate's gradient and picks the first tie.
        gates, indices = probabilities.max(dim=-1)  # each (B, L)
        return probabilities, indices, gates
