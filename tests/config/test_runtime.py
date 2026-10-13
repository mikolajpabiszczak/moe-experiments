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
    argvalues=["auto", "gpu"],
)
def test_runtime_rejects_invalid_device(value: object) -> None:
    with pytest.raises(expected_exception=ValidationError, match="device"):
        RuntimeConfig.model_validate(obj={"device": value})


@pytest.mark.parametrize(
    argnames="value",
    argvalues=["16-mixed", "bf16-mixed", 32],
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
def test_runtime_accepts_positive_count_boundary(field: str) -> None:
    config = RuntimeConfig.model_validate(obj={field: 1})

    assert config.model_dump()[field] == 1


@pytest.mark.parametrize(
    argnames="field",
    argvalues=[
        "log_every_n_steps",
        "limit_train_batches",
        "limit_val_batches",
    ],
)
def test_runtime_requires_positive_counts(field: str) -> None:
    with pytest.raises(expected_exception=ValidationError, match=field):
        RuntimeConfig.model_validate(obj={field: 0})


@pytest.mark.parametrize(argnames="value", argvalues=[1.0, "1", True])
def test_runtime_batch_caps_are_strict_integers(value: object) -> None:
    with pytest.raises(
        expected_exception=ValidationError, match="limit_train_batches"
    ):
        RuntimeConfig.model_validate(obj={"limit_train_batches": value})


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


def test_runtime_rejects_unknown_fields() -> None:
    with pytest.raises(expected_exception=ValidationError, match="devices"):
        RuntimeConfig.model_validate(obj={"devices": 1})
