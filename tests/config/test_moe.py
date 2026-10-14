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
        "routing_mode": "top_k",
        "k_target": None,
        "alpha_start": None,
        "alpha_end": None,
        "tau": None,
        "hard_threshold_coeff": None,
        "learn_k": False,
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
def test_moe_requires_positive_counts(field: str) -> None:
    values: dict[str, object] = {
        "num_experts": 4,
        "expert_hidden_dim": 1024,
        field: 0,
    }

    with pytest.raises(expected_exception=ValidationError, match=field):
        MoEConfig.model_validate(obj=values)


@pytest.mark.parametrize(argnames="value", argvalues=[True, 1.5, "4", None])
def test_moe_counts_are_strict_integers(value: object) -> None:
    with pytest.raises(
        expected_exception=ValidationError, match="num_experts"
    ):
        MoEConfig.model_validate(
            obj={"num_experts": value, "expert_hidden_dim": 16}
        )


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
    argvalues=[0.0, float("nan")],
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
    argvalues=[-0.01, float("nan")],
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


@pytest.mark.parametrize(
    argnames="value", argvalues=[True, "1.25", None, float("inf")]
)
def test_moe_float_settings_are_strict_and_finite(value: object) -> None:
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


@pytest.fixture
def soft_values() -> dict[str, object]:
    return {
        "num_experts": 4,
        "expert_hidden_dim": 16,
        "routing_mode": "soft_moe",
        "k_target": 0.5,
        "alpha_start": 1.0,
        "alpha_end": 2.0,
        "tau": 0.0,
        "hard_threshold_coeff": 1.0,
    }


@pytest.mark.parametrize(argnames="alpha_end", argvalues=[0.5, 1.0, 2.0])
def test_soft_accepts_explicit_budget_and_endpoints(
    soft_values: dict[str, object], alpha_end: float
) -> None:
    soft_values["alpha_end"] = alpha_end
    config = MoEConfig.model_validate(obj=soft_values)
    assert config.model_dump() == {
        **soft_values,
        "top_k": 1,
        "capacity_factor": 1.25,
        "aux_loss_weight": 0.01,
        "learn_k": False,
    }


@pytest.mark.parametrize(
    argnames="field",
    argvalues=[
        "k_target",
        "alpha_start",
        "alpha_end",
        "tau",
        "hard_threshold_coeff",
    ],
)
@pytest.mark.parametrize(
    argnames="value",
    argvalues=[None, True, "1", float("nan"), float("inf"), -0.1],
)
def test_soft_rejects_missing_invalid_scalars(
    soft_values: dict[str, object], field: str, value: object
) -> None:
    soft_values[field] = value
    with pytest.raises(expected_exception=ValidationError, match=field):
        MoEConfig.model_validate(obj=soft_values)


@pytest.mark.parametrize(
    argnames=("field", "value"),
    argvalues=[
        ("k_target", 0.0),
        ("k_target", 4.0),
        ("alpha_start", 0.0),
        ("alpha_end", 0.0),
        ("hard_threshold_coeff", 0.0),
        ("top_k", 2),
        ("learn_k", 1),
        ("learn_k", "true"),
        ("routing_mode", "soft"),
    ],
)
def test_soft_rejects_boundaries_and_mode_types(
    soft_values: dict[str, object], field: str, value: object
) -> None:
    soft_values[field] = value
    with pytest.raises(expected_exception=ValidationError, match=field):
        MoEConfig.model_validate(obj=soft_values)


@pytest.mark.parametrize(
    argnames="field",
    argvalues=[
        "k_target",
        "alpha_start",
        "alpha_end",
        "tau",
        "hard_threshold_coeff",
        "learn_k",
    ],
)
def test_top_k_rejects_soft_settings(field: str) -> None:
    with pytest.raises(expected_exception=ValidationError, match=field):
        MoEConfig.model_validate(
            obj={
                "num_experts": 4,
                "expert_hidden_dim": 16,
                field: True if field == "learn_k" else 1.0,
            }
        )


def test_moe_fields_have_descriptions() -> None:
    for field in MoEConfig.model_fields.values():
        assert field.description


@pytest.mark.parametrize(
    argnames="field",
    argvalues=[
        "k_target",
        "alpha_start",
        "alpha_end",
        "tau",
        "hard_threshold_coeff",
    ],
)
def test_soft_requires_omitted_scalars(
    soft_values: dict[str, object], field: str
) -> None:
    del soft_values[field]
    with pytest.raises(expected_exception=ValidationError, match=field):
        MoEConfig.model_validate(obj=soft_values)


@pytest.mark.parametrize(
    argnames="field",
    argvalues=[
        "k_target",
        "alpha_start",
        "alpha_end",
        "tau",
        "hard_threshold_coeff",
    ],
)
def test_soft_accepts_integer_numeric_scalars(
    soft_values: dict[str, object], field: str
) -> None:
    soft_values[field] = 1
    config = MoEConfig.model_validate(obj=soft_values)
    assert getattr(config, field) == 1.0
    assert isinstance(getattr(config, field), float)
