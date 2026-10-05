from typing import Annotated, Literal

from pydantic import BaseModel, ConfigDict, Field, field_validator


class AdamWConfig(BaseModel):
    """Configure AdamW with explicitly validated optimizer parameters.

    Field descriptions and constraints are available in the generated
    JSON Schema returned by `model_json_schema()`.
    """

    model_config = ConfigDict(
        strict=True,
        extra="forbid",
        allow_inf_nan=False,
        validate_default=True,
    )

    name: Literal["adamw"] = Field(
        default="adamw",
        description=(
            "Optimizer recipe identifier; only 'adamw' is supported "
            "by this schema."
        ),
    )
    lr: float = Field(
        default=3e-4,
        gt=0.0,
        description=(
            "Base learning rate reached after linear warmup; a positive "
            "finite number, at least as large as optim.min_lr."
        ),
    )
    weight_decay: float = Field(
        default=0.05,
        ge=0.0,
        description=(
            "AdamW decoupled weight-decay coefficient; a finite "
            "nonnegative number. Zero disables weight decay."
        ),
    )
    betas: tuple[
        Annotated[float, Field(ge=0.0, lt=1.0)],
        Annotated[float, Field(ge=0.0, lt=1.0)],
    ] = Field(
        default=(0.9, 0.999),
        description=(
            "Decay rates for the first and second moment estimates, "
            "in that order; exactly two finite numbers in [0, 1). "
            "A YAML-style list is normalized to a tuple without "
            "coercing string or boolean elements."
        ),
    )
    eps: float = Field(
        default=1e-8,
        gt=0.0,
        description=(
            "Constant added to the AdamW denominator for numerical "
            "stability; a positive finite number."
        ),
    )

    @field_validator("betas", mode="before")
    @classmethod
    def normalize_betas(cls, value: object) -> object:
        """Normalize YAML lists before strict beta-value validation.

        Args:
            value: Unvalidated beta settings supplied to the schema.

        Returns:
            A tuple if value is a list, otherwise the unchanged value.
            Element types, length and ranges are validated afterward.
        """
        if isinstance(value, list):
            return tuple(value)
        return value
