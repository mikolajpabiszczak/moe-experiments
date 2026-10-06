from pydantic import BaseModel, ConfigDict, Field

from moe_experiments.config.data import DataConfig
from moe_experiments.config.model import ModelConfig
from moe_experiments.config.optimization.optim import OptimConfig
from moe_experiments.config.runtime import RuntimeConfig


class ExperimentConfig(BaseModel):
    """Compose the validated settings for one named, seeded experiment.

    Field descriptions and constraints are available in the generated
    JSON Schema returned by `model_json_schema()`.
    """

    model_config = ConfigDict(
        strict=True,
        extra="forbid",
        allow_inf_nan=False,
        validate_default=True,
    )

    name: str = Field(
        min_length=1,
        pattern=r"\S",
        description=(
            "Required descriptive experiment label containing "
            "non-whitespace text; not a file path or a selector "
            "that changes model behavior."
        ),
    )
    seed: int = Field(
        ge=0,
        le=4294967295,
        description=(
            "Required run seed for initialization, augmentation and "
            "data loading; an integer in [0, 4294967295], the range "
            "supported by Lightning. Separate from the fixed split seed."
        ),
    )
    model: ModelConfig = Field(
        default_factory=ModelConfig,
        description=(
            "Shared ViT backbone and optional MoE FFN settings; "
            "omission uses the approved dense backbone defaults."
        ),
    )
    data: DataConfig = Field(
        default_factory=DataConfig,
        description=(
            "CIFAR-100 split sizes and per-step batch size; omission "
            "uses the approved data defaults."
        ),
    )
    optim: OptimConfig = Field(
        default_factory=OptimConfig,
        description=(
            "Typed optimizer recipe, learning-rate schedule and "
            "training controls; omission uses the approved AdamW "
            "and training defaults."
        ),
    )
    runtime: RuntimeConfig = Field(
        default_factory=RuntimeConfig,
        description=(
            "Single-device execution, float32 precision, logging cadence "
            "and optional per-epoch batch limits; omission uses CPU and "
            "all training/validation batches."
        ),
    )
