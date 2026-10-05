import pytest
from pydantic import ValidationError

from moe_experiments.config.experiment import ExperimentConfig


def test_experiment_composes_default_schemas() -> None:
    config = ExperimentConfig(name="dense", seed=1)

    assert config.name == "dense"
    assert config.seed == 1
    assert config.model.d_model == 256
    assert config.model.moe is None
    assert config.data.batch_size == 128
    assert config.optim.optimizer.name == "adamw"
    assert config.optim.optimizer.lr == 0.0003
    assert config.optim.epochs == 200


def test_experiment_nested_defaults_are_independent() -> None:
    first = ExperimentConfig(name="first", seed=1)
    second = ExperimentConfig(name="second", seed=2)

    assert first.model is not second.model
    assert first.data is not second.data
    assert first.optim is not second.optim
    assert first.optim.optimizer is not second.optim.optimizer


@pytest.mark.parametrize("field", ["name", "seed"])
def test_experiment_requires_name_and_seed(field: str) -> None:
    values: dict[str, object] = {"name": "dense", "seed": 1}
    del values[field]

    with pytest.raises(ValidationError, match=field):
        ExperimentConfig.model_validate(values)


@pytest.mark.parametrize("value", ["", " ", "\t\n", True, 123, None])
def test_experiment_rejects_invalid_name(value: object) -> None:
    with pytest.raises(ValidationError, match="name"):
        ExperimentConfig.model_validate({"name": value, "seed": 1})


def test_experiment_name_is_a_preserved_descriptive_label() -> None:
    name = "Dense baseline exploration"

    assert ExperimentConfig(name=name, seed=1).name == name


@pytest.mark.parametrize("seed", [0, 4294967295])
def test_experiment_accepts_seed_boundaries(seed: int) -> None:
    assert ExperimentConfig(name="dense", seed=seed).seed == seed


@pytest.mark.parametrize("value", [-1, 4294967296, 1.0, True, "1", None])
def test_experiment_rejects_invalid_seed(value: object) -> None:
    with pytest.raises(ValidationError, match="seed"):
        ExperimentConfig.model_validate({"name": "dense", "seed": value})


@pytest.mark.parametrize(
    ("field", "value"),
    [
        ("model", {"num_heads": 7}),
        ("data", {"val_size": 4999}),
        ("optim", {"optimizer": {"name": "muon"}}),
        ("model", {"unknown": 1}),
        ("data", {"unknown": 1}),
        ("optim", {"unknown": 1}),
    ],
)
def test_experiment_validates_nested_settings(
    field: str, value: dict[str, object]
) -> None:
    with pytest.raises(ValidationError, match=field):
        ExperimentConfig.model_validate(
            {"name": "dense", "seed": 1, field: value}
        )


@pytest.mark.parametrize("field", ["model", "data", "optim"])
@pytest.mark.parametrize("value", [None, "defaults", [], False])
def test_experiment_rejects_invalid_nested_types(
    field: str, value: object
) -> None:
    with pytest.raises(ValidationError, match=field):
        ExperimentConfig.model_validate(
            {"name": "dense", "seed": 1, field: value}
        )


def test_experiment_rejects_unknown_fields() -> None:
    with pytest.raises(ValidationError, match="run_seed"):
        ExperimentConfig.model_validate(
            {"name": "dense", "seed": 1, "run_seed": 2}
        )


def test_experiment_field_descriptions_are_in_json_schema() -> None:
    schema = ExperimentConfig.model_json_schema()
    properties = schema["properties"]

    assert schema["required"] == ["name", "seed"]
    assert properties.keys() == ExperimentConfig.model_fields.keys()
    for field in ExperimentConfig.model_fields:
        description = properties[field]["description"]
        assert isinstance(description, str)
        assert description.strip()
