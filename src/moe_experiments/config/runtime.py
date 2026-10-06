from typing import Literal

from pydantic import BaseModel, ConfigDict, Field


class RuntimeConfig(BaseModel):
    """Configure single-device execution and optional per-epoch batch limits.

    Field descriptions and constraints are available in the generated
    JSON Schema returned by `model_json_schema()`.
    """

    model_config = ConfigDict(
        strict=True,
        extra="forbid",
        allow_inf_nan=False,
        validate_default=True,
    )

    device: Literal["cpu", "mps", "cuda"] = Field(
        default="cpu",
        description=(
            "Explicit single-device backend: cpu, mps or cuda. Defaults "
            "to cpu; no automatic hardware selection or fallback. "
            "Availability is checked during execution, not recipe loading."
        ),
    )
    precision: Literal["32-true"] = Field(
        default="32-true",
        description=(
            "Lightning execution precision; only 32-true (float32) is "
            "supported for the initial baseline. No mixed precision."
        ),
    )
    log_every_n_steps: int = Field(
        default=50,
        gt=0,
        description=(
            "Native Trainer logging cadence in training steps; a positive "
            "integer. LR monitoring follows this cadence; classification "
            "loss and accuracy remain epoch metrics."
        ),
    )
    limit_train_batches: int | None = Field(
        default=None,
        gt=0,
        description=(
            "Optional positive integer cap on training batches per epoch. "
            "Null uses all batches; fractions and zero are not accepted. "
            "Does not change the persisted split, epochs or warmup."
        ),
    )
    limit_val_batches: int | None = Field(
        default=None,
        gt=0,
        description=(
            "Optional positive integer cap on validation batches per epoch. "
            "Null uses all batches; fractions and zero are not accepted. "
            "Validation is never disabled. Keep limits identical across "
            "compared variants."
        ),
    )
