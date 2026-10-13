import pytest
from pydantic import ValidationError

from moe_experiments.config.data import DataConfig
from moe_experiments.config.experiment import ExperimentConfig
from moe_experiments.config.model import ModelConfig
from moe_experiments.config.optimization.optim import OptimConfig
from moe_experiments.config.runtime import RuntimeConfig


def test_experiment_composes_default_schemas() -> None:
    config = ExperimentConfig(name="dense", seed=1)

    assert config.name == "dense"
    assert config.seed == 1
    assert config.model == ModelConfig()
    assert config.data == DataConfig()
    assert config.optim == OptimConfig()
    assert config.runtime == RuntimeConfig()


def test_experiment_nested_defaults_are_independent() -> None:
    first = ExperimentConfig(name="first", seed=1)
    second = ExperimentConfig(name="second", seed=2)

    assert first.model is not second.model
    assert first.data is not second.data
    assert first.optim is not second.optim
    assert first.optim.optimizer is not second.optim.optimizer
    assert first.runtime is not second.runtime


@pytest.mark.parametrize(argnames="field", argvalues=["name", "seed"])
def test_experiment_requires_name_and_seed(field: str) -> None:
    values: dict[str, object] = {"name": "dense", "seed": 1}
    del values[field]

    with pytest.raises(expected_exception=ValidationError, match=field):
        ExperimentConfig.model_validate(obj=values)


@pytest.mark.parametrize(argnames="value", argvalues=["", " ", True])
def test_experiment_rejects_invalid_name(value: object) -> None:
    with pytest.raises(expected_exception=ValidationError, match="name"):
        ExperimentConfig.model_validate(obj={"name": value, "seed": 1})


def test_experiment_name_is_a_preserved_descriptive_label() -> None:
    name = "Dense baseline exploration"

    assert ExperimentConfig(name=name, seed=1).name == name


@pytest.mark.parametrize(argnames="seed", argvalues=[0, 4294967295])
def test_experiment_accepts_seed_boundaries(seed: int) -> None:
    assert ExperimentConfig(name="dense", seed=seed).seed == seed


@pytest.mark.parametrize(
    argnames="value",
    argvalues=[-1, 4294967296, 1.0, True, "1"],
)
def test_experiment_rejects_invalid_seed(value: object) -> None:
    with pytest.raises(expected_exception=ValidationError, match="seed"):
        ExperimentConfig.model_validate(obj={"name": "dense", "seed": value})


@pytest.mark.parametrize(
    argnames=("field", "value"),
    argvalues=[
        ("model", {"num_heads": 7}),
        ("data", {"val_size": 4999}),
        ("optim", {"optimizer": {"name": "muon"}}),
        ("runtime", {"device": "auto"}),
    ],
)
def test_experiment_validates_nested_settings(
    field: str, value: dict[str, object]
) -> None:
    with pytest.raises(expected_exception=ValidationError, match=field):
        ExperimentConfig.model_validate(
            obj={"name": "dense", "seed": 1, field: value}
        )


@pytest.mark.parametrize(
    argnames="field", argvalues=["model", "data", "optim", "runtime"]
)
def test_experiment_rejects_null_nested_settings(field: str) -> None:
    with pytest.raises(expected_exception=ValidationError, match=field):
        ExperimentConfig.model_validate(
            obj={"name": "dense", "seed": 1, field: None}
        )


def test_experiment_rejects_unknown_fields() -> None:
    with pytest.raises(expected_exception=ValidationError, match="run_seed"):
        ExperimentConfig.model_validate(
            obj={"name": "dense", "seed": 1, "run_seed": 2}
        )
