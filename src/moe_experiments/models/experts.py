from torch import nn

from moe_experiments.models.ffn import DenseFFN


class ExpertBank(nn.ModuleList):
    """Register independent FFN experts accessible by standard list indexing.

    Execute a selected expert with bank[expert_index](x=...). Each expert
    maps (B, L, D) tokens to the same shape; this bank has no separate forward.

    Args:
        d_model: Positive input and output embedding width from validated
            configuration.
        num_experts: Positive number of independent experts from validated
            configuration.
        expert_hidden_dim: Positive hidden width of each expert from validated
            configuration, passed as the DenseFFN's ffn_hidden_dim.
        dropout: Probability in [0, 1] from validated configuration, applied
            by each expert after GELU and after its output linear map.
    """

    def __init__(
        self,
        *,
        d_model: int,
        num_experts: int,
        expert_hidden_dim: int,
        dropout: float,
    ) -> None:
        super().__init__(
            modules=[
                DenseFFN(
                    d_model=d_model,
                    ffn_hidden_dim=expert_hidden_dim,
                    dropout=dropout,
                )
                for _ in range(num_experts)
            ]
        )
