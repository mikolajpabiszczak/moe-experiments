import json
import random
import subprocess
from pathlib import Path

import pytest
from pydantic import ValidationError

from moe_experiments.config.experiment import ExperimentConfig
from moe_experiments.data.split import (
    DataSplit,
    create_split,
    load_split,
    save_split,
)


@pytest.mark.parametrize(argnames="seed", argvalues=[0, 42, 4294967295])
def test_split_is_complete_disjoint_partition(seed: int) -> None:
    split = create_split(train_size=45000, val_size=5000, split_seed=seed)

    assert split.split_seed == seed
    assert len(split.train_indices) == 45000
    assert len(split.val_indices) == 5000
    train = set(split.train_indices)
    val = set(split.val_indices)
    assert len(train) == 45000
    assert len(val) == 5000
    assert train.isdisjoint(val)
    assert train | val == set(range(50000))


def test_split_depends_only_on_data_settings() -> None:
    first = ExperimentConfig(name="first", seed=1)
    second = ExperimentConfig(name="second", seed=3)
    random.seed(a=123)
    state = random.getstate()

    split = create_split(
        train_size=first.data.train_size,
        val_size=first.data.val_size,
        split_seed=first.data.split_seed,
    )
    assert random.getstate() == state
    random.seed(a=456)
    state = random.getstate()
    assert (
        create_split(
            train_size=second.data.train_size,
            val_size=second.data.val_size,
            split_seed=second.data.split_seed,
        )
        == split
    )
    assert random.getstate() == state
    different = create_split(train_size=45000, val_size=5000, split_seed=43)
    assert set(different.val_indices) != set(split.val_indices)


def test_split_preserves_shuffled_order_across_size_changes() -> None:
    baseline = create_split(train_size=45000, val_size=5000, split_seed=42)
    alternative = create_split(train_size=1, val_size=49999, split_seed=42)

    assert len(alternative.train_indices) == 1
    assert len(alternative.val_indices) == 49999
    assert alternative.train_indices + alternative.val_indices == (
        baseline.train_indices + baseline.val_indices
    )


@pytest.mark.parametrize(
    argnames=("train_size", "val_size"),
    argvalues=[
        (0, 50000),
        (50000, 0),
        (-1, 50001),
        (50001, -1),
        (45000, 4999),
        (45000, 5001),
    ],
)
def test_create_split_rejects_invalid_sizes(
    train_size: int, val_size: int
) -> None:
    with pytest.raises(
        expected_exception=ValueError, match=r"train_size|val_size"
    ):
        create_split(train_size=train_size, val_size=val_size, split_seed=42)


def test_json_round_trip_preserves_exact_indices(tmp_path: Path) -> None:
    split = create_split(train_size=45000, val_size=5000, split_seed=42)
    path = tmp_path / "nested" / "split.json"
    save_split(split=split, path=path)

    contents = path.read_text(encoding="utf-8")
    assert contents.endswith("\n")
    assert "\n  " in contents
    values = json.loads(s=contents)
    assert set(values) == {"split_seed", "train_indices", "val_indices"}
    assert values["split_seed"] == 42
    assert values["train_indices"] == split.train_indices
    assert values["val_indices"] == split.val_indices
    assert load_split(path=path) == split


@pytest.fixture
def valid_values() -> dict[str, object]:
    # A hand-defined partition independent of the generator under test.
    return {
        "split_seed": 42,
        "train_indices": list(range(45000)),
        "val_indices": list(range(45000, 50000)),
    }


@pytest.mark.parametrize(
    argnames=("field", "value"),
    argvalues=[
        ("split_seed", -1),
        ("split_seed", 4294967296),
        ("split_seed", True),
        ("split_seed", 42.0),
        ("split_seed", "42"),
        ("split_seed", None),
        ("train_indices", []),
        ("val_indices", []),
        ("train_indices", list(range(44999))),
        ("train_indices", [0] * 45000),
        ("val_indices", list(range(5000))),
        ("unexpected", 1),
    ],
    ids=[
        "negative-seed",
        "oversized-seed",
        "boolean-seed",
        "float-seed",
        "string-seed",
        "null-seed",
        "empty-train",
        "empty-val",
        "missing-index",
        "duplicate-indices",
        "overlap",
        "unknown-field",
    ],
)
def test_load_rejects_invalid_partition(
    tmp_path: Path,
    valid_values: dict[str, object],
    field: str,
    value: object,
) -> None:
    valid_values[field] = value
    path = tmp_path / "invalid.json"
    path.write_text(data=json.dumps(obj=valid_values), encoding="utf-8")

    with pytest.raises(expected_exception=ValidationError):
        load_split(path=path)


@pytest.mark.parametrize(
    argnames="index", argvalues=[-1, 50000, True, 0.0, "0", None]
)
def test_load_rejects_invalid_index(
    tmp_path: Path, valid_values: dict[str, object], index: object
) -> None:
    valid_values["train_indices"] = [index, *range(1, 45000)]
    path = tmp_path / "invalid.json"
    path.write_text(data=json.dumps(obj=valid_values), encoding="utf-8")

    with pytest.raises(
        expected_exception=ValidationError, match="train_indices"
    ):
        load_split(path=path)


@pytest.mark.parametrize(
    argnames="field", argvalues=["split_seed", "train_indices", "val_indices"]
)
def test_load_rejects_missing_field(
    tmp_path: Path, valid_values: dict[str, object], field: str
) -> None:
    del valid_values[field]
    path = tmp_path / "missing.json"
    path.write_text(data=json.dumps(obj=valid_values), encoding="utf-8")

    with pytest.raises(expected_exception=ValidationError, match=field):
        load_split(path=path)


def test_load_propagates_file_and_parsing_errors(tmp_path: Path) -> None:
    path = tmp_path / "split.json"
    with pytest.raises(expected_exception=FileNotFoundError):
        load_split(path=path)
    path.write_bytes(data=b"\xff")
    with pytest.raises(expected_exception=UnicodeDecodeError):
        load_split(path=path)
    path.write_text(data="{", encoding="utf-8")
    with pytest.raises(expected_exception=ValidationError, match="json"):
        load_split(path=path)


def test_save_propagates_filesystem_error(tmp_path: Path) -> None:
    split = create_split(train_size=45000, val_size=5000, split_seed=42)
    with pytest.raises(expected_exception=IsADirectoryError):
        save_split(split=split, path=tmp_path)


def test_artifact_fields_have_schema_descriptions() -> None:
    properties = DataSplit.model_json_schema()["properties"]
    assert set(properties) == {"split_seed", "train_indices", "val_indices"}
    for field in properties.values():
        assert field["description"].strip()


def test_cli_writes_partition_from_explicit_recipe(tmp_path: Path) -> None:
    recipe = tmp_path / "recipe.yaml"
    recipe.write_text(
        data=(
            "name: split-smoke\nseed: 3\n"
            "data:\n  split_seed: 43\n  train_size: 40000\n  val_size: 10000\n"
        ),
        encoding="utf-8",
    )
    output = tmp_path / "output" / "split.json"
    result = subprocess.run(
        args=[
            "uv",
            "run",
            "python",
            "-m",
            "moe_experiments.data.split",
            "--config",
            str(recipe),
            "--output",
            str(output),
        ],
        capture_output=True,
        text=True,
        check=False,
    )
    assert result.returncode == 0, result.stderr
    split = load_split(path=output)
    assert split.split_seed == 43
    assert len(split.train_indices) == 40000
    assert len(split.val_indices) == 10000
    assert set(split.train_indices).isdisjoint(split.val_indices)
    assert set(split.train_indices) | set(split.val_indices) == set(
        range(50000)
    )
