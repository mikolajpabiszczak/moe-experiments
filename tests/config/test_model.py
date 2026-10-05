import pytest
from pydantic import ValidationError

from moe_experiments.config.model import ModelConfig
from moe_experiments.config.moe import MoEConfig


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
    argvalues=[
        0.0,
        -0.01,
        float("nan"),
        float("inf"),
        -float("inf"),
        True,
        "0.02",
        None,
    ],
)
def test_model_rejects_invalid_cls_initialization(value: object) -> None:
    with pytest.raises(
        expected_exception=ValidationError, match="cls_init_std"
    ):
        ModelConfig.model_validate(obj={"cls_init_std": value})


@pytest.mark.parametrize(argnames="value", argvalues=[0.02, 0.1, 2])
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
@pytest.mark.parametrize(
    argnames="value", argvalues=[0, -1, 1.5, True, "8", None]
)
def test_model_rejects_invalid_dimensions(field: str, value: object) -> None:
    with pytest.raises(expected_exception=ValidationError, match=field):
        ModelConfig.model_validate(obj={field: value})


@pytest.mark.parametrize(
    argnames=("values", "message"),
    argvalues=[
        ({"image_size": 127}, "image_size.*patch_size"),
        ({"patch_size": 256}, "image_size.*patch_size"),
        ({"num_heads": 7}, "d_model.*num_heads"),
        ({"num_heads": 512}, "d_model.*num_heads"),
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
    argvalues=[
        -0.01,
        1.01,
        float("nan"),
        float("inf"),
        -float("inf"),
        True,
        "0.5",
        None,
    ],
)
def test_model_rejects_invalid_dropout(field: str, value: object) -> None:
    with pytest.raises(expected_exception=ValidationError, match=field):
        ModelConfig.model_validate(obj={field: value})


@pytest.mark.parametrize(
    argnames="field", argvalues=["dropout", "attention_dropout"]
)
@pytest.mark.parametrize(argnames="value", argvalues=[0.0, 0.5, 1.0])
def test_model_accepts_dropout_boundaries(field: str, value: float) -> None:
    config = ModelConfig.model_validate(obj={field: value})

    assert getattr(config, field) == value


def test_model_rejects_unknown_fields() -> None:
    with pytest.raises(expected_exception=ValidationError, match="num_head"):
        ModelConfig.model_validate(obj={"num_head": 8})


@pytest.mark.parametrize(argnames="value", argvalues=["dense", False, 1])
def test_model_rejects_invalid_moe_type(value: object) -> None:
    with pytest.raises(expected_exception=ValidationError, match="moe"):
        ModelConfig.model_validate(obj={"moe": value})


@pytest.mark.parametrize(
    argnames="values",
    argvalues=[
        {"num_experts": 4, "expert_hidden_dim": 0},
        {"num_experts": 4, "expert_hidden_dim": 256, "top_k": 5},
        {"num_experts": 4, "expert_hidden_dim": 256, "expert_width": 256},
    ],
)
def test_model_validates_nested_moe(values: dict[str, int]) -> None:
    with pytest.raises(expected_exception=ValidationError, match="moe"):
        ModelConfig.model_validate(obj={"moe": values})


@pytest.mark.parametrize(
    argnames=("num_experts", "top_k", "expert_hidden_dim"),
    argvalues=[
        (None, None, None),
        (2, 1, 768),
        (4, 1, 768),
        (8, 1, 768),
        (4, 1, 192),
        (4, 2, 768),
    ],
    ids=["dense", "moe2", "moe4", "moe8", "moe4_matched", "moe4_top2"],
)
def test_documented_variants(
    num_experts: int | None,
    top_k: int | None,
    expert_hidden_dim: int | None,
) -> None:
    if num_experts is None:
        config = ModelConfig()
        assert config.moe is None
    else:
        assert top_k is not None
        assert expert_hidden_dim is not None
        moe = MoEConfig(
            num_experts=num_experts,
            top_k=top_k,
            expert_hidden_dim=expert_hidden_dim,
        )
        config = ModelConfig(moe=moe)
        assert config.moe is not None
        assert config.moe.num_experts == num_experts
        assert config.moe.top_k == top_k
        assert config.moe.expert_hidden_dim == expert_hidden_dim

    assert config.ffn_hidden_dim == 768


def test_model_field_descriptions_are_in_json_schema() -> None:
    properties = ModelConfig.model_json_schema()["properties"]

    assert properties.keys() == ModelConfig.model_fields.keys()
    for field in ModelConfig.model_fields:
        description = properties[field]["description"]
        assert isinstance(description, str)
        assert description.strip()
