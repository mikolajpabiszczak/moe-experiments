import pytest
from pydantic import ValidationError

from moe_experiments.config.data import DataConfig


def test_data_defaults_match_specification() -> None:
    assert DataConfig().model_dump() == {
        "train_size": 45000,
        "val_size": 5000,
        "batch_size": 128,
        "split_seed": 42,
    }


@pytest.mark.parametrize(
    argnames="field", argvalues=["train_size", "val_size", "batch_size"]
)
@pytest.mark.parametrize(
    argnames="value", argvalues=[0, -1, 1.0, 1.5, True, "128", None]
)
def test_data_rejects_invalid_counts(field: str, value: object) -> None:
    with pytest.raises(expected_exception=ValidationError, match=field):
        DataConfig.model_validate(obj={field: value})


@pytest.mark.parametrize(
    argnames=("train_size", "val_size"),
    argvalues=[(45000, 4999), (45000, 5001)],
)
def test_data_rejects_incomplete_or_oversized_split(
    train_size: int, val_size: int
) -> None:
    with pytest.raises(
        expected_exception=ValidationError,
        match=r"train_size.*val_size.*50000",
    ):
        DataConfig(train_size=train_size, val_size=val_size)


@pytest.mark.parametrize(
    argnames=("train_size", "val_size"), argvalues=[(1, 49999), (49999, 1)]
)
def test_data_accepts_split_boundaries(train_size: int, val_size: int) -> None:
    config = DataConfig(train_size=train_size, val_size=val_size, batch_size=1)

    assert config.train_size == train_size
    assert config.val_size == val_size
    assert config.batch_size == 1


def test_data_rejects_unknown_fields() -> None:
    with pytest.raises(expected_exception=ValidationError, match="batchsize"):
        DataConfig.model_validate(obj={"batchsize": 128})


@pytest.mark.parametrize(argnames="seed", argvalues=[0, 42, 4294967295])
def test_data_accepts_split_seed(seed: int) -> None:
    assert DataConfig(split_seed=seed).split_seed == seed


@pytest.mark.parametrize(
    argnames="seed", argvalues=[-1, 4294967296, 1.0, True, "42", None]
)
def test_data_rejects_invalid_split_seed(seed: object) -> None:
    with pytest.raises(expected_exception=ValidationError, match="split_seed"):
        DataConfig.model_validate(obj={"split_seed": seed})


def test_data_field_descriptions_are_in_json_schema() -> None:
    properties = DataConfig.model_json_schema()["properties"]

    assert properties.keys() == DataConfig.model_fields.keys()
    for field in DataConfig.model_fields:
        description = properties[field]["description"]
        assert isinstance(description, str)
        assert description.strip()
