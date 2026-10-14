from __future__ import annotations

from pydantic import BaseModel, ConfigDict, Field, model_validator

from moe_experiments.config.moe import MoEConfig


class ModelConfig(BaseModel):
    """Configure the shared ViT backbone and its dense or sparse FFN.

    Field descriptions and constraints are available in the generated
    JSON Schema returned by `model_json_schema()`.
    """

    model_config = ConfigDict(
        strict=True,
        extra="forbid",
        allow_inf_nan=False,
        validate_default=True,
    )

    image_size: int = Field(
        default=32,
        gt=0,
        description=(
            "Side length of the square input image in pixels; a positive "
            "integer divisible by patch_size."
        ),
    )
    patch_size: int = Field(
        default=4,
        gt=0,
        description=(
            "Side length of each square image patch in pixels; a positive "
            "integer that divides image_size without a remainder."
        ),
    )
    in_channels: int = Field(
        default=3,
        gt=0,
        description=(
            "Number of input image channels; a positive integer. "
            "CIFAR-100 uses three RGB channels."
        ),
    )
    num_classes: int = Field(
        default=100,
        gt=0,
        description=(
            "Number of classifier output logits; a positive integer. "
            "CIFAR-100 has 100 classes."
        ),
    )
    d_model: int = Field(
        default=192,
        gt=0,
        description=(
            "Token embedding width throughout the backbone; a positive "
            "integer divisible by num_heads."
        ),
    )
    num_layers: int = Field(
        default=6,
        gt=0,
        description=(
            "Number of pre-norm Transformer blocks; a positive integer. "
            "Each block uses the same backbone and FFN configuration."
        ),
    )
    num_heads: int = Field(
        default=3,
        gt=0,
        description=(
            "Number of self-attention heads per block; a positive "
            "integer dividing d_model. Each head has width "
            "d_model / num_heads."
        ),
    )
    ffn_hidden_dim: int = Field(
        default=768,
        gt=0,
        description=(
            "Hidden width of the dense two-layer FFN; a positive integer. "
            "Remains the dense reference width when MoE is selected; "
            "experts instead use moe.expert_hidden_dim."
        ),
    )
    dropout: float = Field(
        default=0.0,
        ge=0.0,
        le=1.0,
        description=(
            "Backbone dropout probability excluding attention-probability "
            "dropout; a finite value in [0, 1]. Zero disables dropout."
        ),
    )
    attention_dropout: float = Field(
        default=0.0,
        ge=0.0,
        le=1.0,
        description=(
            "Dropout probability for self-attention probabilities; "
            "a finite value in [0, 1]. Zero disables attention dropout."
        ),
    )
    cls_init_std: float = Field(
        default=0.02,
        gt=0.0,
        description=(
            "Standard deviation of mean-zero normal CLS-token initialization; "
            "a finite positive value. Positional embeddings start at zero."
        ),
    )
    moe: MoEConfig | None = Field(
        default=None,
        description=(
            "Sparse FFN settings applied to every Transformer block; "
            "None selects a dense FFN using ffn_hidden_dim."
        ),
    )

    @model_validator(mode="after")
    def validate_dimensions(self) -> ModelConfig:
        """Require whole image patches and equally sized attention heads.

        Returns:
            This configuration after checking the backbone dimensions.

        Raises:
            ValueError: If image_size is not divisible by patch_size or
                d_model is not divisible by num_heads, or learned soft
                k_target cannot keep every layer budget below num_experts.
        """
        if self.image_size % self.patch_size != 0:
            raise ValueError(
                "image_size must be divisible by patch_size "
                f"(got {self.image_size} and {self.patch_size})"
            )
        if self.d_model % self.num_heads != 0:
            raise ValueError(
                "d_model must be divisible by num_heads "
                f"(got {self.d_model} and {self.num_heads})"
            )
        if self.moe is not None and self.moe.learn_k:
            target = self.moe.k_target
            upper = 1 + (self.moe.num_experts - 1) / self.num_layers
            if target is None or not 1 <= target < upper:
                raise ValueError(
                    "learned k_target must satisfy "
                    "1 <= k_target < 1+(num_experts-1)/num_layers"
                )
        return self
