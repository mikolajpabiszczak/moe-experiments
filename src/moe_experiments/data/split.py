from __future__ import annotations

import random
from pathlib import Path
from typing import Annotated

import typer
from loguru import logger
from pydantic import BaseModel, ConfigDict, Field, model_validator

from moe_experiments.config.data import DataConfig
from moe_experiments.config.loader import load_config

app: typer.Typer = typer.Typer()


class DataSplit(BaseModel):
    """Store a complete, disjoint partition of CIFAR-100 training indices.

    Field descriptions and constraints are available in the generated
    JSON Schema returned by `model_json_schema()`.
    """

    model_config = ConfigDict(strict=True, extra="forbid")

    split_seed: int = Field(
        ge=0,
        le=4294967295,
        description=(
            "Fixed seed used to generate this partition; an integer in "
            "[0, 4294967295], independent of the run seed."
        ),
    )
    train_indices: list[Annotated[int, Field(ge=0, lt=50000)]] = Field(
        min_length=1,
        description=(
            "Ordered training indices into the official 50000-example "
            "training pool. Strict integers in [0, 49999]; nonempty, "
            "unique and disjoint from val_indices."
        ),
    )
    val_indices: list[Annotated[int, Field(ge=0, lt=50000)]] = Field(
        min_length=1,
        description=(
            "Ordered validation indices into the official training pool, "
            "never the test set. Strict integers in [0, 49999]; nonempty, "
            "unique and disjoint from train_indices. Both partitions "
            "together contain every training-pool index exactly once."
        ),
    )

    @model_validator(mode="after")
    def validate_partition(self) -> DataSplit:
        """Require each training-pool index exactly once across partitions.

        Returns:
            This split after validating coverage and uniqueness.

        Raises:
            ValueError: If indices are missing, duplicated or overlapping.
        """
        indices = self.train_indices + self.val_indices
        # Field bounds make 50000 unique entries a complete pool.
        if len(indices) != 50000 or len(set(indices)) != 50000:
            raise ValueError(
                "train_indices and val_indices must contain each index "
                "in [0, 49999] exactly once, without duplicates or overlap"
            )
        return self


def create_split(*, data: DataConfig) -> DataSplit:
    """Shuffle and partition the official training-pool indices.

    Args:
        data: Validated split sizes and fixed split seed.

    Returns:
        The complete training/validation partition in shuffled order.
        No images are loaded and global random state is unchanged.
    """
    indices = list(range(50000))
    random.Random(x=data.split_seed).shuffle(x=indices)
    return DataSplit(
        split_seed=data.split_seed,
        train_indices=indices[: data.train_size],
        val_indices=indices[data.train_size :],
    )


def save_split(*, split: DataSplit, path: Path) -> None:
    """Write a split as readable UTF-8 JSON at an explicit path.

    Args:
        split: Validated partition to persist, preserving index order.
        path: Output file; parent directories are created as needed.
            An existing file at this path is replaced.

    Raises:
        OSError: If directories cannot be created or the file written.
    """
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        data=split.model_dump_json(indent=2) + "\n", encoding="utf-8"
    )


def load_split(*, path: Path) -> DataSplit:
    """Read and validate a persisted training/validation partition.

    Args:
        path: Explicit path to the UTF-8 JSON split artifact.

    Returns:
        The validated split with the persisted index order preserved.

    Raises:
        OSError: If the file cannot be opened or read.
        UnicodeDecodeError: If the file is not valid UTF-8.
        pydantic.ValidationError: If JSON or the partition is invalid.
    """
    return DataSplit.model_validate_json(
        json_data=path.read_text(encoding="utf-8")
    )


@app.command()
def write_split(
    *,
    config: Annotated[Path, typer.Option(help="Experiment YAML recipe.")],
    output: Annotated[Path, typer.Option(help="Output split JSON path.")],
) -> None:
    """Generate a persisted partition from an explicit experiment recipe.

    Args:
        config: Input experiment YAML path, relative to the working directory
            or absolute.
        output: Output JSON path, relative to the working directory or
            absolute; its parent directories are created as needed.

    Raises:
        OSError: If input or output paths cannot be accessed.
        UnicodeDecodeError: If the recipe is not valid UTF-8.
        yaml.YAMLError: If the recipe is not valid safe YAML.
        ValueError: If the recipe is not a mapping.
        pydantic.ValidationError: If experiment settings are invalid.
    """
    experiment = load_config(path=config)
    split = create_split(data=experiment.data)
    save_split(split=split, path=output)
    logger.info(
        "Saved split to {}: {} training, {} validation, split seed {}",
        output,
        len(split.train_indices),
        len(split.val_indices),
        split.split_seed,
    )


if __name__ == "__main__":
    app()
