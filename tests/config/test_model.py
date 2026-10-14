import pytest
from pydantic import ValidationError

from moe_experiments.config.model import ModelConfig


@pytest.mark.parametrize(
    argnames=("experts", "layers", "target", "learn", "valid"),
    argvalues=[
        (4, 6, 1.0, True, True),
        (4, 6, 1.49, True, True),
        (4, 6, 1.5, True, False),
        (4, 6, 0.99, True, False),
        (4, 1, 3.9, True, True),
        (4, 1, 4.0, True, False),
        (1, 6, 1.0, True, False),
        (1, 6, 0.5, False, True),
        (4, 6, 3.9, False, True),
    ],
)
def test_soft_model_budget_bounds(
    experts: int, layers: int, target: float, learn: bool, valid: bool
) -> None:
    values = {
        "num_layers": layers,
        "moe": {
            "num_experts": experts,
            "expert_hidden_dim": 16,
            "routing_mode": "soft_moe",
            "k_target": target,
            "alpha_start": 1.0,
            "alpha_end": 1.0,
            "tau": 0.0,
            "hard_threshold_coeff": 1.0,
            "learn_k": learn,
        },
    }
    if valid:
        config = ModelConfig.model_validate(obj=values)
        assert config.moe is not None
        assert config.moe.k_target == target
    else:
        with pytest.raises(
            expected_exception=ValidationError, match="k_target"
        ):
            ModelConfig.model_validate(obj=values)


def test_model_defaults_match_specification() -> None:
    assert ModelConfig().model_dump() == {
        "image_size": 32,
        "patch_size": 4,
        "in_channels": 3,
        "num_classes": 100,
        "d_model": 192,
        "num_layers": 6,
        "num_heads": 3,
        "ffn_hidden_dim": 768,
        "dropout": 0.0,
        "attention_dropout": 0.0,
        "cls_init_std": 0.02,
        "moe": None,
    }


def test_small_valid_model() -> None:
    values = {
        "image_size": 8,
        "patch_size": 4,
        "in_channels": 1,
        "num_classes": 2,
        "d_model": 8,
        "num_layers": 1,
        "num_heads": 2,
        "ffn_hidden_dim": 16,
    }
    config = ModelConfig.model_validate(obj=values)

    for field, value in values.items():
        assert getattr(config, field) == value


@pytest.mark.parametrize(
    argnames="value",
    argvalues=[0.0, float("nan")],
)
def test_model_rejects_invalid_cls_initialization(value: object) -> None:
    with pytest.raises(
        expected_exception=ValidationError, match="cls_init_std"
    ):
        ModelConfig.model_validate(obj={"cls_init_std": value})


@pytest.mark.parametrize(argnames="value", argvalues=[0.1, 2])
def test_model_accepts_positive_cls_initialization(value: float | int) -> None:
    config = ModelConfig.model_validate(obj={"cls_init_std": value})

    assert config.cls_init_std == value


@pytest.mark.parametrize(
    argnames="field",
    argvalues=[
        "image_size",
        "patch_size",
        "in_channels",
        "num_classes",
        "d_model",
        "num_layers",
        "num_heads",
        "ffn_hidden_dim",
    ],
)
def test_model_requires_positive_dimensions(field: str) -> None:
    with pytest.raises(expected_exception=ValidationError, match=field):
        ModelConfig.model_validate(obj={field: 0})


@pytest.mark.parametrize(argnames="value", argvalues=[True, 8.0, "8", None])
def test_model_dimensions_are_strict_integers(value: object) -> None:
    with pytest.raises(expected_exception=ValidationError, match="d_model"):
        ModelConfig.model_validate(obj={"d_model": value})


@pytest.mark.parametrize(
    argnames=("values", "message"),
    argvalues=[
        ({"image_size": 127}, "image_size.*patch_size"),
        ({"patch_size": 256}, "image_size.*patch_size"),
        ({"num_heads": 7}, "d_model.*num_heads"),
    ],
)
def test_model_rejects_incompatible_dimensions(
    values: dict[str, int], message: str
) -> None:
    with pytest.raises(expected_exception=ValidationError, match=message):
        ModelConfig.model_validate(obj=values)


@pytest.mark.parametrize(
    argnames="field", argvalues=["dropout", "attention_dropout"]
)
@pytest.mark.parametrize(
    argnames="value",
    argvalues=[-0.01, 1.01, float("nan")],
)
def test_model_rejects_invalid_dropout(field: str, value: object) -> None:
    with pytest.raises(expected_exception=ValidationError, match=field):
        ModelConfig.model_validate(obj={field: value})


@pytest.mark.parametrize(
    argnames="field", argvalues=["dropout", "attention_dropout"]
)
@pytest.mark.parametrize(argnames="value", argvalues=[0.0, 1.0])
def test_model_accepts_dropout_boundaries(field: str, value: float) -> None:
    config = ModelConfig.model_validate(obj={field: value})

    assert getattr(config, field) == value


@pytest.mark.parametrize(
    argnames="value", argvalues=[True, "0.5", None, float("inf")]
)
def test_model_float_settings_are_strict_and_finite(value: object) -> None:
    with pytest.raises(expected_exception=ValidationError, match="dropout"):
        ModelConfig.model_validate(obj={"dropout": value})


def test_model_rejects_unknown_fields() -> None:
    with pytest.raises(expected_exception=ValidationError, match="num_head"):
        ModelConfig.model_validate(obj={"num_head": 8})


def test_model_rejects_invalid_moe_type() -> None:
    with pytest.raises(expected_exception=ValidationError, match="moe"):
        ModelConfig.model_validate(obj={"moe": "dense"})


def test_model_validates_nested_moe() -> None:
    with pytest.raises(expected_exception=ValidationError, match="moe"):
        ModelConfig.model_validate(
            obj={
                "moe": {
                    "num_experts": 4,
                    "expert_hidden_dim": 256,
                    "top_k": 5,
                }
            }
        )
