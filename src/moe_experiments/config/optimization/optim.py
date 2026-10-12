from __future__ import annotations

from pydantic import BaseModel, ConfigDict, Field, model_validator

from moe_experiments.config.optimization.adamw import AdamWConfig


class OptimConfig(BaseModel):
    """Configure training controls around a typed optimizer recipe.

    Field descriptions and constraints are available in the generated
    JSON Schema returned by `model_json_schema()`.
    """

    model_config = ConfigDict(
        strict=True,
        extra="forbid",
        allow_inf_nan=False,
        validate_default=True,
    )

    optimizer: AdamWConfig = Field(
        default_factory=AdamWConfig,
        description=(
            "Typed optimizer settings, separate from schedule and "
            "training controls. Currently supports only the named "
            "AdamW recipe."
        ),
    )
    label_smoothing: float = Field(
        default=0.0,
        ge=0.0,
        le=1.0,
        description=(
            "Finite training-only uniform-mixture label smoothing in [0, 1]. "
            "Zero preserves ordinary cross-entropy; validation/test use zero."
        ),
    )
    epochs: int = Field(
        default=200,
        gt=0,
        description=(
            "Total number of training epochs, including warmup; "
            "a positive integer greater than warmup_epochs."
        ),
    )
    warmup_epochs: int = Field(
        default=10,
        ge=0,
        description=(
            "Number of initial epochs used for linear learning-rate "
            "warmup; an integer in [0, epochs). Zero disables warmup; "
            "at least one epoch remains for cosine decay."
        ),
    )
    min_lr: float = Field(
        default=1e-6,
        ge=0.0,
        description=(
            "Final learning-rate target for cosine decay; a finite "
            "nonnegative number no greater than optimizer.lr."
        ),
    )
    gradient_clip_val: float = Field(
        default=1.0,
        gt=0.0,
        description=(
            "Global gradient-norm clipping threshold during training; "
            "a positive finite number applied by the Lightning Trainer."
        ),
    )
    accumulate_grad_batches: int = Field(
        default=1,
        gt=0,
        description=(
            "Number of batches accumulated before an optimizer step; "
            "a positive integer. On the single device, nominal effective "
            "batch size is data.batch_size times this value. Lightning "
            "flushes an incomplete final accumulation group each epoch; "
            "that update can have a smaller effective batch size."
        ),
    )

    @model_validator(mode="after")
    def validate_schedule(self) -> OptimConfig:
        """Require a decay phase and a consistent learning-rate target.

        Returns:
            This configuration after checking the learning-rate schedule.

        Raises:
            ValueError: If warmup_epochs is not less than epochs or
                min_lr exceeds optimizer.lr.
        """
        if self.warmup_epochs >= self.epochs:
            raise ValueError(
                "warmup_epochs must be less than epochs "
                f"(got {self.warmup_epochs} and {self.epochs})"
            )
        if self.min_lr > self.optimizer.lr:
            raise ValueError(
                "min_lr must not exceed optimizer.lr "
                f"(got {self.min_lr} and {self.optimizer.lr})"
            )
        return self
