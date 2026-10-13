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


@pytest.mark.parametrize(
    argnames="field", argvalues=["train_size", "val_size", "batch_size"]
)
def test_data_requires_positive_counts(field: str) -> None:
    with pytest.raises(expected_exception=ValidationError, match=field):
        DataConfig.model_validate(obj={field: 0})


@pytest.mark.parametrize(
    argnames="value", argvalues=[True, 128.0, "128", None]
)
def test_data_counts_are_strict_integers(value: object) -> None:
    with pytest.raises(expected_exception=ValidationError, match="batch_size"):
        DataConfig.model_validate(obj={"batch_size": value})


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


@pytest.mark.parametrize(argnames="seed", argvalues=[0, 4294967295])
def test_data_accepts_split_seed(seed: int) -> None:
    assert DataConfig(split_seed=seed).split_seed == seed


@pytest.mark.parametrize(argnames="seed", argvalues=[-1, 4294967296])
def test_data_rejects_invalid_split_seed(seed: object) -> None:
    with pytest.raises(expected_exception=ValidationError, match="split_seed"):
        DataConfig.model_validate(obj={"split_seed": seed})


def test_data_rejects_unsupported_dataset() -> None:
    with pytest.raises(expected_exception=ValidationError, match="dataset"):
        DataConfig.model_validate(obj={"dataset": "cifar10"})


@pytest.mark.parametrize(
    argnames="field", argvalues=["crop_padding", "num_workers"]
)
def test_data_requires_nonnegative_loader_counts(field: str) -> None:
    with pytest.raises(expected_exception=ValidationError, match=field):
        DataConfig.model_validate(obj={field: -1})


def test_data_accepts_disabled_padding_and_workers() -> None:
    config = DataConfig(crop_padding=0, num_workers=0)
    assert config.crop_padding == config.num_workers == 0


@pytest.mark.parametrize(argnames="probability", argvalues=[0.0, 1.0])
def test_data_accepts_flip_probability(probability: float) -> None:
    assert (
        DataConfig(horizontal_flip_prob=probability).horizontal_flip_prob
        == probability
    )


@pytest.mark.parametrize(
    argnames="probability",
    argvalues=[-0.1, 1.1, float("nan"), float("inf"), True, "0.5", None],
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


@pytest.mark.parametrize(
    argnames="field",
    argvalues=["autoaugment", "pin_memory", "train_drop_last"],
)
@pytest.mark.parametrize(argnames="value", argvalues=[1, "true"])
def test_data_rejects_invalid_loader_boolean(
    field: str, value: object
) -> None:
    with pytest.raises(expected_exception=ValidationError, match=field):
        DataConfig.model_validate(obj={field: value})
