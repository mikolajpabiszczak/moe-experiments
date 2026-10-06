import pytest
from pydantic import ValidationError

from moe_experiments.config.runtime import RuntimeConfig


def test_runtime_defaults_match_execution_contract() -> None:
    assert RuntimeConfig().model_dump(mode="json") == {
        "device": "cpu",
        "precision": "32-true",
        "log_every_n_steps": 50,
        "limit_train_batches": None,
        "limit_val_batches": None,
    }


@pytest.mark.parametrize(argnames="device", argvalues=["cpu", "mps", "cuda"])
def test_runtime_accepts_explicit_device(device: str) -> None:
    config = RuntimeConfig.model_validate(obj={"device": device})

    assert config.device == device


@pytest.mark.parametrize(
    argnames="value",
    argvalues=["auto", "gpu", "tpu", "CPU", True, 0, None],
)
def test_runtime_rejects_invalid_device(value: object) -> None:
    with pytest.raises(expected_exception=ValidationError, match="device"):
        RuntimeConfig.model_validate(obj={"device": value})


def test_runtime_accepts_float32_precision() -> None:
    assert RuntimeConfig(precision="32-true").precision == "32-true"


@pytest.mark.parametrize(
    argnames="value",
    argvalues=["16-mixed", "bf16-mixed", "32", 32, True, None],
    ids=[
        "mixed-fp16",
        "mixed-bfloat16",
        "wrong-string",
        "integer",
        "bool",
        "null",
    ],
)
def test_runtime_rejects_invalid_precision(value: object) -> None:
    with pytest.raises(expected_exception=ValidationError, match="precision"):
        RuntimeConfig.model_validate(obj={"precision": value})


@pytest.mark.parametrize(
    argnames="field",
    argvalues=[
        "log_every_n_steps",
        "limit_train_batches",
        "limit_val_batches",
    ],
)
@pytest.mark.parametrize(argnames="value", argvalues=[1, 2, 9])
def test_runtime_accepts_positive_counts(field: str, value: int) -> None:
    config = RuntimeConfig.model_validate(obj={field: value})

    assert config.model_dump()[field] == value


@pytest.mark.parametrize(
    argnames="field",
    argvalues=[
        "log_every_n_steps",
        "limit_train_batches",
        "limit_val_batches",
    ],
)
@pytest.mark.parametrize(
    argnames="value",
    argvalues=[0, -1, 1.0, "1", True, False, float("inf"), float("nan")],
)
def test_runtime_rejects_invalid_counts(field: str, value: object) -> None:
    with pytest.raises(expected_exception=ValidationError, match=field):
        RuntimeConfig.model_validate(obj={field: value})


@pytest.mark.parametrize(
    argnames="field",
    argvalues=["limit_train_batches", "limit_val_batches"],
)
def test_runtime_accepts_unlimited_batches(field: str) -> None:
    config = RuntimeConfig.model_validate(obj={field: None})

    assert config.model_dump()[field] is None


def test_runtime_rejects_null_logging_cadence() -> None:
    with pytest.raises(
        expected_exception=ValidationError, match="log_every_n_steps"
    ):
        RuntimeConfig.model_validate(obj={"log_every_n_steps": None})


@pytest.mark.parametrize(
    argnames="field", argvalues=["devices", "max_steps", "resume"]
)
def test_runtime_rejects_unknown_fields(field: str) -> None:
    with pytest.raises(expected_exception=ValidationError, match=field):
        RuntimeConfig.model_validate(obj={field: 1})


def test_runtime_field_descriptions_and_constraints_are_in_schema() -> None:
    properties = RuntimeConfig.model_json_schema()["properties"]

    assert properties.keys() == RuntimeConfig.model_fields.keys()
    for field in RuntimeConfig.model_fields:
        description = properties[field]["description"]
        assert isinstance(description, str)
        assert description.strip()
    assert properties["device"]["enum"] == ["cpu", "mps", "cuda"]
    assert properties["precision"]["const"] == "32-true"
    assert properties["log_every_n_steps"]["exclusiveMinimum"] == 0
    for field in ("limit_train_batches", "limit_val_batches"):
        assert properties[field]["anyOf"] == [
            {"exclusiveMinimum": 0, "type": "integer"},
            {"type": "null"},
        ]
