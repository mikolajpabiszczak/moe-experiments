from __future__ import annotations

from pydantic import BaseModel, ConfigDict, Field, model_validator


class DataConfig(BaseModel):
    """Configure the CIFAR-100 training split and per-step batch size.

    Field descriptions and constraints are available in the generated
    JSON Schema returned by `model_json_schema()`.
    """

    model_config = ConfigDict(
        strict=True,
        extra="forbid",
        allow_inf_nan=False,
        validate_default=True,
    )

    train_size: int = Field(
        default=45000,
        gt=0,
        description=(
            "Number of official CIFAR-100 training examples allocated "
            "to training; a positive integer. Together with val_size, "
            "must account for all 50000 examples."
        ),
    )
    val_size: int = Field(
        default=5000,
        gt=0,
        description=(
            "Number of official CIFAR-100 training examples held out "
            "for validation; a positive integer. Together with "
            "train_size, must account for all 50000 examples. "
            "Does not use the official test set."
        ),
    )
    batch_size: int = Field(
        default=128,
        gt=0,
        description=(
            "Number of examples per training step on the single device; "
            "a positive integer. Effective batch size is batch_size "
            "times optim.accumulate_grad_batches."
        ),
    )
    split_seed: int = Field(
        default=42,
        ge=0,
        le=4294967295,
        description=(
            "Fixed seed for the persisted training/validation partition; "
            "an integer in [0, 4294967295]. Shared by all compared runs "
            "and independent of the experiment's run seed."
        ),
    )

    @model_validator(mode="after")
    def validate_split_sizes(self) -> DataConfig:
        """Require a complete partition of the official training pool.

        Returns:
            This configuration after checking the split sizes.

        Raises:
            ValueError: If train_size and val_size do not sum to 50000.
        """
        if self.train_size + self.val_size != 50000:
            raise ValueError(
                "train_size + val_size must equal 50000 "
                f"(got {self.train_size} + {self.val_size})"
            )
        return self
