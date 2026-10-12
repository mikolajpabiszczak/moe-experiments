from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, model_validator


class DataConfig(BaseModel):
    """Configure dataset selection, splitting, augmentation and batch size.

    Field descriptions and constraints are available in the generated
    JSON Schema returned by `model_json_schema()`.
    """

    model_config = ConfigDict(
        strict=True,
        extra="forbid",
        allow_inf_nan=False,
        validate_default=True,
    )

    dataset: Literal["cifar100"] = Field(
        default="cifar100",
        description=(
            "Dataset identifier selecting its loader and hardcoded "
            "normalization statistics. Currently only cifar100 is "
            "supported; unsupported datasets are rejected."
        ),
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
    crop_padding: int = Field(
        default=4,
        ge=0,
        description=(
            "Constant-zero padding on each image edge before the random "
            "training crop; a nonnegative integer. Evaluation has no "
            "padding or cropping."
        ),
    )
    horizontal_flip_prob: float = Field(
        default=0.5,
        ge=0.0,
        le=1.0,
        description=(
            "Training-only horizontal flip probability; a finite number "
            "in [0, 1]. Zero disables flipping; one always flips."
        ),
    )
    autoaugment: bool = Field(
        default=False,
        description=(
            "Enable training-only torchvision CIFAR10 AutoAugment after "
            "crop/flip and before float scaling/normalization, with NEAREST "
            "interpolation and fill 0; a strict boolean. Evaluation never "
            "uses AutoAugment."
        ),
    )
    num_workers: int = Field(
        default=0,
        ge=0,
        description=(
            "Number of DataLoader worker processes; a nonnegative integer. "
            "Zero loads and augments images in the caller-seeded main "
            "process. Persistent workers are disabled."
        ),
    )
    pin_memory: bool = Field(
        default=False,
        description=(
            "Whether DataLoaders request pinned host memory; a strict "
            "boolean. Set explicitly for the chosen hardware rather than "
            "inferring it from an environment variable or device."
        ),
    )
    train_drop_last: bool = Field(
        default=True,
        description=(
            "Whether training discards its final incomplete batch; a "
            "strict boolean. Defaults to full-sized training batches "
            "for every variant. Validation and test never drop examples. "
            "The DataModule rejects a resulting empty training loader."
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
