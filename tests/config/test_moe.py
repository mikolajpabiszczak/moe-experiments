import pytest
from pydantic import ValidationError

from moe_experiments.config.moe import MoEConfig


def test_moe_defaults_match_specification() -> None:
    config = MoEConfig(num_experts=4, expert_hidden_dim=1024)

    assert config.model_dump() == {
        "num_experts": 4,
        "expert_hidden_dim": 1024,
        "top_k": 1,
        "capacity_factor": 1.25,
        "aux_loss_weight": 0.01,
    }


@pytest.mark.parametrize(
    argnames="field", argvalues=["num_experts", "expert_hidden_dim"]
)
def test_moe_requires_explicit_expert_dimensions(field: str) -> None:
    values = {"num_experts": 4, "expert_hidden_dim": 1024}
    del values[field]

    with pytest.raises(expected_exception=ValidationError, match=field):
        MoEConfig.model_validate(obj=values)


@pytest.mark.parametrize(
    argnames="field", argvalues=["num_experts", "expert_hidden_dim", "top_k"]
)
@pytest.mark.parametrize(
    argnames="value", argvalues=[0, -1, 1.5, True, "1", None]
)
def test_moe_rejects_invalid_counts(field: str, value: object) -> None:
    values: dict[str, object] = {
        "num_experts": 4,
        "expert_hidden_dim": 1024,
        field: value,
    }

    with pytest.raises(expected_exception=ValidationError, match=field):
        MoEConfig.model_validate(obj=values)


def test_moe_rejects_top_k_above_expert_count() -> None:
    with pytest.raises(
        expected_exception=ValidationError, match=r"top_k.*num_experts"
    ):
        MoEConfig(num_experts=2, expert_hidden_dim=16, top_k=3)


@pytest.mark.parametrize(
    argnames=("num_experts", "top_k"), argvalues=[(1, 1), (2, 1), (2, 2)]
)
def test_moe_accepts_top_k_boundaries(num_experts: int, top_k: int) -> None:
    config = MoEConfig(
        num_experts=num_experts, expert_hidden_dim=1, top_k=top_k
    )

    assert config.num_experts == num_experts
    assert config.top_k == top_k
    assert config.expert_hidden_dim == 1


@pytest.mark.parametrize(
    argnames="value",
    argvalues=[
        0.0,
        -0.1,
        float("nan"),
        float("inf"),
        -float("inf"),
        True,
        "1.25",
        None,
    ],
)
def test_moe_rejects_invalid_capacity(value: object) -> None:
    with pytest.raises(
        expected_exception=ValidationError, match="capacity_factor"
    ):
        MoEConfig.model_validate(
            obj={
                "num_experts": 2,
                "expert_hidden_dim": 16,
                "capacity_factor": value,
            }
        )


@pytest.mark.parametrize(
    argnames="value",
    argvalues=[
        -0.01,
        float("nan"),
        float("inf"),
        -float("inf"),
        True,
        "0.01",
        None,
    ],
)
def test_moe_rejects_invalid_auxiliary_weight(value: object) -> None:
    with pytest.raises(
        expected_exception=ValidationError, match="aux_loss_weight"
    ):
        MoEConfig.model_validate(
            obj={
                "num_experts": 2,
                "expert_hidden_dim": 16,
                "aux_loss_weight": value,
            }
        )


def test_moe_accepts_positive_capacity_and_zero_auxiliary_weight() -> None:
    config = MoEConfig(
        num_experts=2,
        expert_hidden_dim=16,
        capacity_factor=0.5,
        aux_loss_weight=0.0,
    )

    assert config.capacity_factor == 0.5
    assert config.aux_loss_weight == 0.0


@pytest.mark.parametrize(
    argnames="field", argvalues=["capacity_factor", "aux_loss_weight"]
)
def test_moe_accepts_integer_numeric_values_for_float_fields(
    field: str,
) -> None:
    config = MoEConfig.model_validate(
        obj={"num_experts": 2, "expert_hidden_dim": 16, field: 1}
    )

    assert getattr(config, field) == 1.0
    assert isinstance(getattr(config, field), float)


def test_moe_rejects_unknown_fields() -> None:
    with pytest.raises(
        expected_exception=ValidationError, match="expert_width"
    ):
        MoEConfig.model_validate(
            obj={
                "num_experts": 2,
                "expert_hidden_dim": 16,
                "expert_width": 16,
            }
        )


def test_moe_field_descriptions_are_in_json_schema() -> None:
    schema = MoEConfig.model_json_schema()
    properties = schema["properties"]

    assert schema["required"] == ["num_experts", "expert_hidden_dim"]
    assert properties.keys() == MoEConfig.model_fields.keys()
    for field in MoEConfig.model_fields:
        description = properties[field]["description"]
        assert isinstance(description, str)
        assert description.strip()
