import pytest
from pydantic import ValidationError

from moe_experiments.config.optimization.adamw import AdamWConfig


def test_adamw_defaults_match_specification() -> None:
    assert AdamWConfig().model_dump() == {
        "name": "adamw",
        "lr": 3e-4,
        "weight_decay": 0.05,
        "betas": (0.9, 0.999),
        "eps": 1e-8,
    }


@pytest.mark.parametrize("value", ["muon", "sgd", "AdamW", True, 1, None])
def test_adamw_rejects_other_optimizer_names(value: object) -> None:
    with pytest.raises(ValidationError, match="name"):
        AdamWConfig.model_validate({"name": value})


@pytest.mark.parametrize("field", ["lr", "eps"])
@pytest.mark.parametrize(
    "value",
    [0.0, -0.01, float("nan"), float("inf"), -float("inf"), True, "0.1", None],
)
def test_adamw_rejects_invalid_positive_settings(
    field: str, value: object
) -> None:
    with pytest.raises(ValidationError, match=field):
        AdamWConfig.model_validate({field: value})


@pytest.mark.parametrize(
    "value",
    [-0.01, float("nan"), float("inf"), -float("inf"), True, "0.05", None],
)
def test_adamw_rejects_invalid_weight_decay(value: object) -> None:
    with pytest.raises(ValidationError, match="weight_decay"):
        AdamWConfig.model_validate({"weight_decay": value})


def test_adamw_accepts_zero_weight_decay() -> None:
    assert AdamWConfig(weight_decay=0.0).weight_decay == 0.0


@pytest.mark.parametrize("field", ["lr", "weight_decay", "eps"])
def test_adamw_accepts_integer_numeric_values(field: str) -> None:
    config = AdamWConfig.model_validate({field: 1})

    assert getattr(config, field) == 1.0
    assert isinstance(getattr(config, field), float)


@pytest.mark.parametrize(
    ("value", "expected"),
    [
        ((0.9, 0.999), (0.9, 0.999)),
        ([0.9, 0.999], (0.9, 0.999)),
        ((0.0, 0.0), (0.0, 0.0)),
        ([0, 0], (0.0, 0.0)),
        ((0.999, 0.999), (0.999, 0.999)),
    ],
)
def test_adamw_accepts_and_normalizes_valid_betas(
    value: object, expected: tuple[float, float]
) -> None:
    config = AdamWConfig.model_validate({"betas": value})

    assert config.betas == expected
    assert isinstance(config.betas, tuple)
    assert all(isinstance(beta, float) for beta in config.betas)


@pytest.mark.parametrize("index", [0, 1])
@pytest.mark.parametrize(
    "value",
    [
        -0.01,
        1.0,
        float("nan"),
        float("inf"),
        -float("inf"),
        True,
        "0.9",
        None,
    ],
)
def test_adamw_rejects_invalid_beta_elements(
    index: int, value: object
) -> None:
    betas: list[object] = [0.9, 0.999]
    betas[index] = value

    with pytest.raises(ValidationError, match="betas"):
        AdamWConfig.model_validate({"betas": betas})


@pytest.mark.parametrize(
    "value",
    [
        (),
        (0.9,),
        (0.9, 0.999, 0.5),
        [],
        [0.9],
        [0.9, 0.999, 0.5],
        "0.9,0.999",
        {"beta1": 0.9, "beta2": 0.999},
        {0.9, 0.999},
        None,
    ],
)
def test_adamw_rejects_invalid_beta_container(value: object) -> None:
    with pytest.raises(ValidationError, match="betas"):
        AdamWConfig.model_validate({"betas": value})


def test_adamw_rejects_unknown_fields() -> None:
    with pytest.raises(ValidationError, match="momentum"):
        AdamWConfig.model_validate({"momentum": 0.95})


def test_adamw_field_descriptions_are_in_json_schema() -> None:
    properties = AdamWConfig.model_json_schema()["properties"]

    assert properties.keys() == AdamWConfig.model_fields.keys()
    for field in AdamWConfig.model_fields:
        description = properties[field]["description"]
        assert isinstance(description, str)
        assert description.strip()


def test_adamw_schema_documents_beta_length_and_ranges() -> None:
    betas = AdamWConfig.model_json_schema()["properties"]["betas"]

    assert betas["minItems"] == 2
    assert betas["maxItems"] == 2
    for item in betas["prefixItems"]:
        assert item["minimum"] == 0.0
        assert item["exclusiveMaximum"] == 1.0
