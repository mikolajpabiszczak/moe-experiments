import pytest
from pydantic import ValidationError

from moe_experiments.config.optimization.adamw import AdamWConfig
from moe_experiments.config.optimization.optim import OptimConfig


def test_optim_defaults_match_specification() -> None:
    config = OptimConfig()
    assert config.optimizer == AdamWConfig()
    assert config.model_dump(exclude={"optimizer"}) == {
        "epochs": 200,
        "label_smoothing": 0.0,
        "warmup_epochs": 10,
        "min_lr": 1e-6,
        "gradient_clip_val": 1.0,
        "accumulate_grad_batches": 1,
    }


@pytest.mark.parametrize(
    argnames="field", argvalues=["epochs", "accumulate_grad_batches"]
)
def test_optim_requires_positive_counts(field: str) -> None:
    with pytest.raises(expected_exception=ValidationError, match=field):
        OptimConfig.model_validate(obj={field: 0})


@pytest.mark.parametrize(
    argnames="value", argvalues=[True, 200.0, "200", None]
)
def test_optim_counts_are_strict_integers(value: object) -> None:
    with pytest.raises(expected_exception=ValidationError, match="epochs"):
        OptimConfig.model_validate(obj={"epochs": value})


def test_optim_rejects_negative_warmup() -> None:
    with pytest.raises(
        expected_exception=ValidationError, match="warmup_epochs"
    ):
        OptimConfig(warmup_epochs=-1)


def test_optim_rejects_warmup_without_decay() -> None:
    with pytest.raises(
        expected_exception=ValidationError, match=r"warmup_epochs.*epochs"
    ):
        OptimConfig(warmup_epochs=200)


@pytest.mark.parametrize(
    argnames=("epochs", "warmup_epochs"),
    argvalues=[(1, 0), (2, 1)],
)
def test_optim_accepts_schedule_boundaries(
    epochs: int, warmup_epochs: int
) -> None:
    config = OptimConfig(epochs=epochs, warmup_epochs=warmup_epochs)

    assert config.epochs == epochs
    assert config.warmup_epochs == warmup_epochs


@pytest.mark.parametrize(
    argnames="value",
    argvalues=[-0.01, float("nan")],
)
def test_optim_rejects_invalid_minimum_lr(value: object) -> None:
    with pytest.raises(expected_exception=ValidationError, match="min_lr"):
        OptimConfig.model_validate(obj={"min_lr": value})


def test_optim_rejects_minimum_lr_above_optimizer_lr() -> None:
    with pytest.raises(
        expected_exception=ValidationError, match=r"min_lr.*optimizer.lr"
    ):
        OptimConfig(
            optimizer=AdamWConfig(lr=1e-5),
            min_lr=2e-5,
        )


@pytest.mark.parametrize(argnames="min_lr", argvalues=[0.0, 3e-4])
def test_optim_accepts_minimum_lr_boundaries(min_lr: float) -> None:
    assert OptimConfig(min_lr=min_lr).min_lr == min_lr


@pytest.mark.parametrize(
    argnames="value", argvalues=[True, "0.000001", None, float("inf")]
)
def test_optim_float_settings_are_strict_and_finite(value: object) -> None:
    with pytest.raises(expected_exception=ValidationError, match="min_lr"):
        OptimConfig.model_validate(obj={"min_lr": value})


@pytest.mark.parametrize(
    argnames="value",
    argvalues=[0.0, float("nan")],
)
def test_optim_rejects_invalid_gradient_clipping(value: object) -> None:
    with pytest.raises(
        expected_exception=ValidationError, match="gradient_clip_val"
    ):
        OptimConfig.model_validate(obj={"gradient_clip_val": value})


def test_optim_validates_nested_optimizer() -> None:
    with pytest.raises(expected_exception=ValidationError, match="optimizer"):
        OptimConfig.model_validate(obj={"optimizer": {"name": "muon"}})


def test_optim_rejects_null_optimizer() -> None:
    with pytest.raises(expected_exception=ValidationError, match="optimizer"):
        OptimConfig.model_validate(obj={"optimizer": None})


def test_optim_accepts_nested_optimizer_mapping() -> None:
    config = OptimConfig.model_validate(
        obj={
            "optimizer": {
                "name": "adamw",
                "lr": 0.001,
                "betas": [0.8, 0.99],
            }
        }
    )

    assert isinstance(config.optimizer, AdamWConfig)
    assert config.optimizer.lr == 0.001
    assert config.optimizer.betas == (0.8, 0.99)


def test_optim_rejects_flat_optimizer_fields() -> None:
    with pytest.raises(expected_exception=ValidationError, match="lr"):
        OptimConfig.model_validate(obj={"lr": 0.1})


@pytest.mark.parametrize(argnames="value", argvalues=[0.0, 1.0])
def test_optim_accepts_label_smoothing_boundaries(value: float) -> None:
    assert OptimConfig(label_smoothing=value).label_smoothing == value


@pytest.mark.parametrize(
    argnames="value",
    argvalues=[-0.1, 1.1, float("nan")],
)
def test_invalid_label_smoothing(value: object) -> None:
    with pytest.raises(
        expected_exception=ValidationError, match="label_smoothing"
    ):
        OptimConfig.model_validate(obj={"label_smoothing": value})
