from __future__ import annotations

from typing import Final, Literal

from pydantic import BaseModel, ConfigDict, Field, model_validator

_SOFT_FIELDS: Final[tuple[str, ...]] = (
    "k_target",
    "alpha_start",
    "alpha_end",
    "tau",
    "hard_threshold_coeff",
)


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
            "softmax gates without renormalization. In soft_moe mode only "
            "the unused compatibility placeholder 1 is accepted."
        ),
    )
    capacity_factor: float = Field(
        default=1.25,
        gt=0.0,
        description=(
            "Positive finite multiplier for per-expert assignment capacity. "
            "Capacity is ceil(budget * T / num_experts * capacity_factor), "
            "where budget is top_k for discrete routing or the layer's "
            "continuous k for soft routing, "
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
            "Finite nonnegative weight of the top-k MoE load-balancing loss "
            "in the training objective; zero disables its contribution. "
            "Soft production training/evaluation require explicit zero; "
            "no soft balancing loss is defined."
        ),
    )
    routing_mode: Literal["top_k", "soft_moe"] = Field(
        default="top_k",
        description=(
            "Routing contract; top_k uses discrete selection, soft_moe uses "
            "continuous LapSum gates and dynamic thresholding."
        ),
    )
    k_target: float | None = Field(
        default=None,
        gt=0.0,
        description=(
            "Required finite soft mean expert budget in (0, num_experts); "
            "learned allocation additionally requires "
            "1 <= k_target < 1+(E-1)/num_layers across all blocks."
        ),
    )
    alpha_start: float | None = Field(
        default=None,
        gt=0.0,
        description=(
            "Required positive finite starting soft temperature; equal "
            "endpoints are constant, otherwise use the stateless cosine "
            "schedule."
        ),
    )
    alpha_end: float | None = Field(
        default=None,
        gt=0.0,
        description=(
            "Required positive finite final soft temperature; increasing "
            "and decreasing cosine schedules are allowed. "
            "No clock is stored here."
        ),
    )
    tau: float | None = Field(
        default=None,
        ge=0.0,
        description=(
            "Required finite nonnegative soft threshold scale in tau*k/E."
        ),
    )
    hard_threshold_coeff: float | None = Field(
        default=None,
        gt=0.0,
        description=(
            "Required positive finite soft cap multiplier: "
            "min(E, ceil(k*hard_threshold_coeff))."
        ),
    )
    learn_k: bool = Field(
        default=False,
        description=(
            "Learn conserved layer-wise soft budgets across every "
            "Transformer block; false uses fixed k_target. "
            "Only valid in soft_moe mode."
        ),
    )

    @model_validator(mode="after")
    def validate_top_k(self) -> MoEConfig:
        """Validate mode-specific routing settings.

        Returns:
            This configuration after checking routing settings and the
            expert selection count.

        Raises:
            ValueError: If routing settings conflict or a budget is invalid.
        """
        if self.routing_mode == "soft_moe":
            self._validate_soft_mode()
        else:
            self._validate_top_k_mode()
        if self.top_k > self.num_experts:
            raise ValueError(
                "top_k must not exceed num_experts "
                f"(got {self.top_k} and {self.num_experts})"
            )
        return self

    def _validate_soft_mode(self) -> None:
        """Require complete soft settings and a target below the expert count.

        Raises:
            ValueError: If a required soft field is missing, top_k is not one,
                or k_target reaches the expert count.
        """
        for field in _SOFT_FIELDS:
            if getattr(self, field) is None:
                raise ValueError(f"{field} is required for soft_moe")
        if self.top_k != 1:
            raise ValueError("soft_moe requires unused top_k=1")
        if self.k_target is not None and self.k_target >= self.num_experts:
            raise ValueError("k_target must be below num_experts")

    def _validate_top_k_mode(self) -> None:
        """Reject soft-only settings for discrete top-k routing.

        Raises:
            ValueError: If a soft-only field is supplied or learn_k is enabled.
        """
        for field in _SOFT_FIELDS:
            if getattr(self, field) is not None:
                raise ValueError(f"{field} requires soft_moe")
        if self.learn_k:
            raise ValueError("learn_k requires soft_moe")
