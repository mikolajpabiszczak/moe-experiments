from __future__ import annotations

from pydantic import BaseModel, ConfigDict, Field, model_validator


class MoEConfig(BaseModel):
    """Configure the sparse FFN shared by all Transformer blocks.

    Field descriptions and constraints are available in the generated
    JSON Schema returned by `model_json_schema()`.
    """

    model_config = ConfigDict(
        strict=True,
        extra="forbid",
        allow_inf_nan=False,
        validate_default=True,
    )

    num_experts: int = Field(
        gt=0,
        description=(
            "Number of independent FFN experts per Transformer block; "
            "a positive integer, at least as large as top_k."
        ),
    )
    expert_hidden_dim: int = Field(
        gt=0,
        description=(
            "Hidden width of each expert's two-layer FFN; a positive "
            "integer independent of the dense ffn_hidden_dim. Set to 192 "
            "with four experts for moe4_matched."
        ),
    )
    top_k: int = Field(
        default=1,
        gt=0,
        description=(
            "Number of experts selected per token; an integer between "
            "one and num_experts, inclusive. Selected outputs use raw "
            "softmax gates without renormalization."
        ),
    )
    capacity_factor: float = Field(
        default=1.25,
        gt=0.0,
        description=(
            "Positive finite multiplier for per-expert assignment capacity. "
            "Capacity is ceil(top_k * T / num_experts * capacity_factor), "
            "where T is the "
            "batch's total token count. Applied in training and evaluation. "
            "Overloaded experts retain the highest selected probabilities, "
            "across all selection ranks, breaking ties by original token "
            "position. Rejected assignments contribute zero without "
            "rerouting; tokens with no retained assignments have zero "
            "FFN output."
        ),
    )
    aux_loss_weight: float = Field(
        default=0.01,
        ge=0.0,
        description=(
            "Finite nonnegative weight of the MoE load-balancing loss "
            "in the training objective; zero disables its contribution."
        ),
    )

    @model_validator(mode="after")
    def validate_top_k(self) -> MoEConfig:
        """Require enough experts for the requested routing selection.

        Returns:
            This configuration after checking the expert selection count.

        Raises:
            ValueError: If top_k exceeds num_experts.
        """
        if self.top_k > self.num_experts:
            raise ValueError(
                "top_k must not exceed num_experts "
                f"(got {self.top_k} and {self.num_experts})"
            )
        return self
