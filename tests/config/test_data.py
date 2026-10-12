import pytest
from pydantic import ValidationError

from moe_experiments.config.data import DataConfig


def test_data_defaults_match_specification() -> None:
    assert DataConfig().model_dump() == {
        "train_size": 45000,
        "val_size": 5000,
        "batch_size": 128,
        "split_seed": 42,
        "dataset": "cifar100",
        "crop_padding": 4,
        "horizontal_flip_prob": 0.5,
        "autoaugment": False,
        "num_workers": 0,
        "pin_memory": False,
        "train_drop_last": True,
    }


@pytest.mark.parametrize(argnames="enabled", argvalues=[False, True])
def test_autoaugment_roundtrip(enabled: bool) -> None:
    config = DataConfig(autoaugment=enabled)
    assert config.autoaugment is enabled
    assert (
        DataConfig.model_validate_json(json_data=config.model_dump_json())
        == config
    )
    schema = DataConfig.model_json_schema()["properties"]["autoaugment"]
    assert schema["type"] == "boolean"
    assert schema["default"] is False


@pytest.mark.parametrize(
    argnames="value", argvalues=["true", "false", 0, 1, None]
)
def test_autoaugment_rejects_non_booleans(value: object) -> None:
    with pytest.raises(
        expected_exception=ValidationError, match="autoaugment"
    ):
        DataConfig.model_validate(obj={"autoaugment": value})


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


def test_data_accepts_supported_dataset() -> None:
    assert DataConfig(dataset="cifar100").dataset == "cifar100"


@pytest.mark.parametrize(
    argnames="dataset", argvalues=["cifar10", "unknown", True, 1, None]
)
def test_data_rejects_unsupported_dataset(dataset: object) -> None:
    with pytest.raises(expected_exception=ValidationError, match="dataset"):
        DataConfig.model_validate(obj={"dataset": dataset})


@pytest.mark.parametrize(argnames="padding", argvalues=[0, 4])
def test_data_accepts_crop_padding(padding: int) -> None:
    assert DataConfig(crop_padding=padding).crop_padding == padding


@pytest.mark.parametrize(
    argnames="padding", argvalues=[-1, 4.0, True, "4", None]
)
def test_data_rejects_invalid_crop_padding(padding: object) -> None:
    with pytest.raises(
        expected_exception=ValidationError, match="crop_padding"
    ):
        DataConfig.model_validate(obj={"crop_padding": padding})


@pytest.mark.parametrize(argnames="probability", argvalues=[0.0, 0.5, 1.0])
def test_data_accepts_flip_probability(probability: float) -> None:
    assert (
        DataConfig(horizontal_flip_prob=probability).horizontal_flip_prob
        == probability
    )


@pytest.mark.parametrize(
    argnames="probability",
    argvalues=[
        -0.1,
        1.1,
        float("nan"),
        float("inf"),
        float("-inf"),
        True,
        "0.5",
        None,
    ],
)
def test_data_rejects_invalid_flip_probability(probability: object) -> None:
    with pytest.raises(
        expected_exception=ValidationError, match="horizontal_flip_prob"
    ):
        DataConfig.model_validate(obj={"horizontal_flip_prob": probability})


@pytest.mark.parametrize(
    argnames="field", argvalues=["normalization_mean", "normalization_std"]
)
def test_data_rejects_editable_dataset_statistics(field: str) -> None:
    with pytest.raises(expected_exception=ValidationError, match=field):
        DataConfig.model_validate(obj={field: [0.5, 0.5, 0.5]})


@pytest.mark.parametrize(argnames="workers", argvalues=[0, 1])
def test_data_accepts_worker_count(workers: int) -> None:
    assert DataConfig(num_workers=workers).num_workers == workers


@pytest.mark.parametrize(
    argnames="workers", argvalues=[-1, 1.0, True, "1", None]
)
def test_data_rejects_invalid_worker_count(workers: object) -> None:
    with pytest.raises(
        expected_exception=ValidationError, match="num_workers"
    ):
        DataConfig.model_validate(obj={"num_workers": workers})


@pytest.mark.parametrize(
    argnames="field", argvalues=["pin_memory", "train_drop_last"]
)
@pytest.mark.parametrize(argnames="value", argvalues=[False, True])
def test_data_accepts_loader_boolean(field: str, value: bool) -> None:
    config = DataConfig.model_validate(obj={field: value})
    assert getattr(config, field) is value


@pytest.mark.parametrize(
    argnames="field", argvalues=["pin_memory", "train_drop_last"]
)
@pytest.mark.parametrize(argnames="value", argvalues=[0, 1, "true", None])
def test_data_rejects_invalid_loader_boolean(
    field: str, value: object
) -> None:
    with pytest.raises(expected_exception=ValidationError, match=field):
        DataConfig.model_validate(obj={field: value})
