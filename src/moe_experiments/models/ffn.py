from typing import override

from jaxtyping import Float
from torch import Tensor, nn


class DenseFFN(nn.Module):
    """Transform each token independently with two linear maps and GELU.

    Args:
        d_model: Positive input and output embedding width from validated
            configuration.
        ffn_hidden_dim: Positive hidden width from validated configuration.
        dropout: Probability in [0, 1] from validated configuration, applied
            after GELU and after the output linear map during training.
    """

    def __init__(
        self, *, d_model: int, ffn_hidden_dim: int, dropout: float
    ) -> None:
        super().__init__()
        self.d_model = d_model
        self.fc1 = nn.Linear(
            in_features=d_model, out_features=ffn_hidden_dim, bias=True
        )
        self.activation = nn.GELU(approximate="none")
        self.hidden_dropout = nn.Dropout(p=dropout)
        self.fc2 = nn.Linear(
            in_features=ffn_hidden_dim, out_features=d_model, bias=True
        )
        self.output_dropout = nn.Dropout(p=dropout)

    @override
    def forward(self, x: Float[Tensor, "B L D"]) -> Float[Tensor, "B L D"]:
        """Return transformed tokens with the same shape as the input.

        Args:
            x: Floating-point tokens shaped (B, L, D), where B is batch size,
                L is token count and D equals d_model.

        Returns:
            Independently transformed tokens shaped (B, L, D), after both
            linear maps, GELU and dropout, without a residual connection.

        Raises:
            ValueError: If the input embedding width differs from d_model.
        """
        if x.shape[-1] != self.d_model:
            raise ValueError(
                f"Expected embedding width {self.d_model}, got {x.shape[-1]}"
            )

        hidden = self.fc1(input=x)  # (B, L, F)
        hidden = self.hidden_dropout(input=self.activation(input=hidden))
        output = self.fc2(input=hidden)  # (B, L, D)
        return self.output_dropout(input=output)
