import pytest
from pydantic import ValidationError

from moe_experiments.config.data import DataConfig
from moe_experiments.config.optimization.adamw import AdamWConfig
from moe_experiments.config.optimization.optim import OptimConfig


def test_optim_defaults_match_specification() -> None:
    assert OptimConfig().model_dump() == {
        "optimizer": {
            "name": "adamw",
            "lr": 3e-4,
            "weight_decay": 0.05,
            "betas": (0.9, 0.999),
            "eps": 1e-8,
        },
        "epochs": 200,
        "label_smoothing": 0.0,
        "warmup_epochs": 10,
        "min_lr": 1e-6,
        "gradient_clip_val": 1.0,
        "accumulate_grad_batches": 1,
    }


def test_optim_default_optimizer_instances_are_independent() -> None:
    first = OptimConfig()
    second = OptimConfig()

    assert first.optimizer is not second.optimizer


@pytest.mark.parametrize(
    argnames="field", argvalues=["epochs", "accumulate_grad_batches"]
)
@pytest.mark.parametrize(
    argnames="value", argvalues=[0, -1, 1.0, 1.5, True, "200", None]
)
def test_optim_rejects_invalid_positive_counts(
    field: str, value: object
) -> None:
    with pytest.raises(expected_exception=ValidationError, match=field):
        OptimConfig.model_validate(obj={field: value})


@pytest.mark.parametrize(
    argnames="value", argvalues=[-1, 1.0, True, "10", None]
)
def test_optim_rejects_invalid_warmup_count(value: object) -> None:
    with pytest.raises(
        expected_exception=ValidationError, match="warmup_epochs"
    ):
        OptimConfig.model_validate(obj={"warmup_epochs": value})


@pytest.mark.parametrize(argnames="warmup_epochs", argvalues=[200, 201])
def test_optim_rejects_warmup_without_decay(warmup_epochs: int) -> None:
    with pytest.raises(
        expected_exception=ValidationError, match=r"warmup_epochs.*epochs"
    ):
        OptimConfig(warmup_epochs=warmup_epochs)


@pytest.mark.parametrize(
    argnames=("epochs", "warmup_epochs"),
    argvalues=[(1, 0), (2, 1), (200, 0), (200, 199)],
)
def test_optim_accepts_schedule_boundaries(
    epochs: int, warmup_epochs: int
) -> None:
    config = OptimConfig(epochs=epochs, warmup_epochs=warmup_epochs)

    assert config.epochs == epochs
    assert config.warmup_epochs == warmup_epochs


@pytest.mark.parametrize(
    argnames="value",
    argvalues=[
        -0.01,
        float("nan"),
        float("inf"),
        -float("inf"),
        True,
        "0.000001",
        None,
    ],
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
    argnames="value",
    argvalues=[
        0.0,
        -1.0,
        float("nan"),
        float("inf"),
        -float("inf"),
        True,
        "1.0",
        None,
    ],
)
def test_optim_rejects_invalid_gradient_clipping(value: object) -> None:
    with pytest.raises(
        expected_exception=ValidationError, match="gradient_clip_val"
    ):
        OptimConfig.model_validate(obj={"gradient_clip_val": value})


@pytest.mark.parametrize(
    argnames="values",
    argvalues=[
        {"lr": 0.0},
        {"betas": [0.9, 1.0]},
        {"name": "muon"},
        {"momentum": 0.95},
    ],
)
def test_optim_validates_nested_optimizer(
    values: dict[str, object],
) -> None:
    with pytest.raises(expected_exception=ValidationError, match="optimizer"):
        OptimConfig.model_validate(obj={"optimizer": values})


@pytest.mark.parametrize(argnames="value", argvalues=[None, "adamw", False, 1])
def test_optim_rejects_invalid_optimizer_type(value: object) -> None:
    with pytest.raises(expected_exception=ValidationError, match="optimizer"):
        OptimConfig.model_validate(obj={"optimizer": value})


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


@pytest.mark.parametrize(
    argnames="field", argvalues=["lr", "beta1", "optimizer_name"]
)
def test_optim_rejects_unknown_or_flat_optimizer_fields(field: str) -> None:
    with pytest.raises(expected_exception=ValidationError, match=field):
        OptimConfig.model_validate(obj={field: 0.1})


@pytest.mark.parametrize(
    argnames=("batch_size", "accumulation"),
    argvalues=[(128, 1), (64, 2), (32, 4)],
)
def test_accumulation_preserves_effective_batch_size(
    batch_size: int, accumulation: int
) -> None:
    data = DataConfig(batch_size=batch_size)
    optim = OptimConfig(accumulate_grad_batches=accumulation)

    assert data.batch_size == batch_size
    assert optim.accumulate_grad_batches == accumulation
    assert data.batch_size * optim.accumulate_grad_batches == 128


def test_optim_field_descriptions_are_in_json_schema() -> None:
    properties = OptimConfig.model_json_schema()["properties"]

    assert properties.keys() == OptimConfig.model_fields.keys()
    for field in OptimConfig.model_fields:
        description = properties[field]["description"]
        assert isinstance(description, str)
        assert description.strip()


@pytest.mark.parametrize(argnames="value", argvalues=[0.0, 0.1, 1.0])
def test_label_smoothing_roundtrip(value: float) -> None:
    config = OptimConfig(label_smoothing=value)
    assert config.label_smoothing == value
    assert (
        OptimConfig.model_validate_json(json_data=config.model_dump_json())
        == config
    )
    field = OptimConfig.model_json_schema()["properties"]["label_smoothing"]
    assert field["default"] == 0.0
    assert field["minimum"] == 0.0
    assert field["maximum"] == 1.0
    assert field["description"]


@pytest.mark.parametrize(
    argnames="value",
    argvalues=[
        -0.1,
        1.1,
        float("nan"),
        float("inf"),
        -float("inf"),
        True,
        "0.1",
        None,
    ],
)
def test_invalid_label_smoothing(value: object) -> None:
    with pytest.raises(expected_exception=ValidationError):
        OptimConfig.model_validate(obj={"label_smoothing": value})
