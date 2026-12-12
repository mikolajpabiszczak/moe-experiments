from copy import deepcopy
from dataclasses import dataclass, replace
from hashlib import sha256
from pathlib import Path
from typing import Literal

import pytest
import torch
from lightning.pytorch import LightningModule, Trainer
from torch.nn import Linear

from moe_experiments.config.data import DataConfig
from moe_experiments.config.experiment import ExperimentConfig
from moe_experiments.data.split import create_split
from moe_experiments.tracking import canonical_json_bytes
from moe_experiments.tracking.files import JsonValue
from moe_experiments.training.fingerprint import FingerprintResult
from moe_experiments.training.staging import EpochBoundaryCheckpoint
from tests.training.conftest import device_advisories


@dataclass(frozen=True)
class TrainerSettings:
    accelerator: str
    max_epochs: int | None
    limit_train_batches: int | float
    limit_val_batches: int | float
    precision: Literal["32-true", "64-true"]
    accumulate_grad_batches: int
    gradient_clip_val: float | None
    gradient_clip_algorithm: Literal["norm", "value"] | None
    log_every_n_steps: int


class LinearModule(LightningModule):
    def __init__(self, *, device: str = "cpu") -> None:
        super().__init__()
        self.layer = Linear(in_features=1, out_features=1, device=device)


def make_fingerprint(
    *,
    device: Literal["cpu", "mps", "cuda"] = "cpu",
    limit_train_batches: int | None = 2,
    limit_val_batches: int | None = 2,
) -> tuple[ExperimentConfig, FingerprintResult]:
    data = DataConfig(train_size=6, val_size=49994, batch_size=2)
    config = ExperimentConfig.model_validate(
        obj={
            "name": "staging-preflight",
            "seed": 67,
            "model": {
                "patch_size": 16,
                "d_model": 8,
                "num_layers": 1,
                "num_heads": 2,
                "ffn_hidden_dim": 16,
            },
            "data": data.model_dump(mode="json"),
            "optim": {"epochs": 3, "warmup_epochs": 1},
            "runtime": {
                "device": device,
                "precision": "32-true",
                "log_every_n_steps": 1,
                "limit_train_batches": limit_train_batches,
                "limit_val_batches": limit_val_batches,
            },
        }
    )
    split = create_split(
        train_size=data.train_size,
        val_size=data.val_size,
        split_seed=data.split_seed,
    )
    payload: dict[str, JsonValue] = {
        "schema_version": 2,
        "config": config.model_dump(mode="json", exclude={"name"}),
        "split": split.model_dump(mode="json"),
        "dataset": {
            "cifar-100-python/train": "0" * 64,
            "cifar-100-python/test": "1" * 64,
            "cifar-100-python/meta": "2" * 64,
        },
        "code": "a" * 40,
        "environment": {
            "python": "test",
            "python_implementation": "test",
            "system": "test",
            "machine": "test",
        },
    }
    digest = sha256(canonical_json_bytes(payload=payload)).hexdigest()
    return config, FingerprintResult(digest=digest, payload=payload)


def change_config_setting(
    *,
    fingerprint: FingerprintResult,
    section: Literal["optim", "runtime"],
    setting: str,
    value: JsonValue,
    remove: bool,
) -> FingerprintResult:
    payload = deepcopy(fingerprint.payload)
    config = payload["config"]
    assert isinstance(config, dict)
    values = config[section]
    assert isinstance(values, dict)
    if remove:
        del values[setting]
    else:
        values[setting] = value
    digest = sha256(canonical_json_bytes(payload=payload)).hexdigest()
    return FingerprintResult(digest=digest, payload=payload)


def settings_from_config(
    *, config: ExperimentConfig, accelerator: str = "cpu"
) -> TrainerSettings:
    train_batches = config.runtime.limit_train_batches
    val_batches = config.runtime.limit_val_batches
    return TrainerSettings(
        accelerator=accelerator,
        max_epochs=config.optim.epochs,
        limit_train_batches=(1.0 if train_batches is None else train_batches),
        limit_val_batches=(1.0 if val_batches is None else val_batches),
        precision=config.runtime.precision,
        accumulate_grad_batches=config.optim.accumulate_grad_batches,
        gradient_clip_val=config.optim.gradient_clip_val,
        gradient_clip_algorithm="norm",
        log_every_n_steps=config.runtime.log_every_n_steps,
    )


def make_trainer(*, settings: TrainerSettings) -> Trainer:
    with device_advisories(device=torch.device("cpu")):
        return Trainer(
            accelerator=settings.accelerator,
            devices=1,
            max_epochs=settings.max_epochs,
            limit_train_batches=settings.limit_train_batches,
            limit_val_batches=settings.limit_val_batches,
            precision=settings.precision,
            accumulate_grad_batches=settings.accumulate_grad_batches,
            gradient_clip_val=settings.gradient_clip_val,
            gradient_clip_algorithm=settings.gradient_clip_algorithm,
            log_every_n_steps=settings.log_every_n_steps,
            logger=False,
            enable_checkpointing=False,
            enable_progress_bar=False,
            enable_model_summary=False,
        )


def invoke_setup(
    *,
    tmp_path: Path,
    fingerprint: FingerprintResult,
    trainer: Trainer,
) -> None:
    tracking_directory = tmp_path / "tracking"
    tracking_directory.mkdir()
    callback = EpochBoundaryCheckpoint(
        tracking_directory=tracking_directory,
        run_id="preflight",
        fingerprint=fingerprint,
    )
    callback.setup(
        trainer=trainer,
        pl_module=LinearModule(),
        stage="fit",
    )


@pytest.mark.parametrize(
    argnames="run_id", argvalues=["", ".", "..", "run/child", r"run\child"]
)
def test_checkpoint_rejects_non_component_run_id(
    tmp_path: Path, run_id: str
) -> None:
    # Regression: POSIX Path alone does not reject a backslash in a run ID.
    _, fingerprint = make_fingerprint()

    with pytest.raises(expected_exception=ValueError, match="path component"):
        EpochBoundaryCheckpoint(
            tracking_directory=tmp_path,
            run_id=run_id,
            fingerprint=fingerprint,
        )


@pytest.mark.parametrize(argnames="link_name", argvalues=["staging", "run"])
def test_setup_rejects_symlinked_staging_path(
    tmp_path: Path, link_name: str
) -> None:
    # Regression: fit setup must reject links rather than following them or
    # treating a linked workspace as an ordinary existing directory.
    config, fingerprint = make_fingerprint()
    tracking_directory = tmp_path / "tracking"
    tracking_directory.mkdir()
    outside = tmp_path / "outside"
    outside.mkdir()
    staging = tracking_directory / "staging"
    if link_name == "staging":
        link = staging
    else:
        staging.mkdir()
        link = staging / "run"

    callback = EpochBoundaryCheckpoint(
        tracking_directory=tracking_directory,
        run_id="run",
        fingerprint=fingerprint,
    )
    link.symlink_to(target=outside, target_is_directory=True)

    with pytest.raises(expected_exception=ValueError, match="symlink"):
        callback.setup(
            trainer=make_trainer(settings=settings_from_config(config=config)),
            pl_module=LightningModule(),
            stage="fit",
        )

    assert link.is_symlink()
    assert not list(outside.iterdir())


def test_setup_rejects_stale_fingerprint_digest(tmp_path: Path) -> None:
    # Regression: a mutated payload must not be stored under its old digest.
    config, fingerprint = make_fingerprint()
    tracking_directory = tmp_path / "tracking"
    tracking_directory.mkdir()
    callback = EpochBoundaryCheckpoint(
        tracking_directory=tracking_directory,
        run_id="preflight",
        fingerprint=fingerprint,
    )
    fingerprint.payload["code"] = "b" * 40

    with pytest.raises(expected_exception=ValueError, match="digest"):
        callback.setup(
            trainer=make_trainer(settings=settings_from_config(config=config)),
            pl_module=LinearModule(),
            stage="fit",
        )

    assert not (tracking_directory / "staging").exists()


@pytest.mark.parametrize(
    argnames="mismatch",
    argvalues=[
        "device",
        "epochs",
        "train_limit",
        "val_limit",
        "precision",
        "accumulation",
        "clip_threshold",
        "clip_disabled",
        "clip_algorithm",
        "logging_cadence",
    ],
)
def test_setup_rejects_trainer_fingerprint_mismatches(
    tmp_path: Path, mismatch: str
) -> None:
    # Regression: do not claim a different execution setup.
    config, fingerprint = make_fingerprint(
        device="mps" if mismatch == "device" else "cpu"
    )
    settings = settings_from_config(config=config, accelerator="cpu")
    if mismatch == "epochs":
        assert settings.max_epochs is not None
        settings = replace(settings, max_epochs=settings.max_epochs + 1)
    elif mismatch == "train_limit":
        settings = replace(settings, limit_train_batches=1)
    elif mismatch == "val_limit":
        settings = replace(settings, limit_val_batches=1)
    elif mismatch == "precision":
        settings = replace(settings, precision="64-true")
    elif mismatch == "accumulation":
        settings = replace(settings, accumulate_grad_batches=2)
    elif mismatch == "clip_threshold":
        settings = replace(settings, gradient_clip_val=0.5)
    elif mismatch == "clip_disabled":
        settings = replace(settings, gradient_clip_val=None)
    elif mismatch == "clip_algorithm":
        settings = replace(settings, gradient_clip_algorithm="value")
    elif mismatch == "logging_cadence":
        settings = replace(settings, log_every_n_steps=2)

    with pytest.raises(expected_exception=ValueError, match="fingerprint"):
        invoke_setup(
            tmp_path=tmp_path,
            fingerprint=fingerprint,
            trainer=make_trainer(settings=settings),
        )


@pytest.mark.parametrize(
    argnames=("field", "configured_cap"),
    argvalues=[
        ("limit_train_batches", None),
        ("limit_train_batches", 1),
        ("limit_val_batches", None),
        ("limit_val_batches", 1),
    ],
)
def test_setup_accepts_matching_full_loader_and_integer_caps(
    tmp_path: Path,
    field: Literal["limit_train_batches", "limit_val_batches"],
    configured_cap: int | None,
) -> None:
    # Regression: full-loader and one-batch limits are distinct.
    train_cap = configured_cap if field == "limit_train_batches" else 2
    val_cap = configured_cap if field == "limit_val_batches" else 2
    config, fingerprint = make_fingerprint(
        limit_train_batches=train_cap,
        limit_val_batches=val_cap,
    )
    invoke_setup(
        tmp_path=tmp_path,
        fingerprint=fingerprint,
        trainer=make_trainer(settings=settings_from_config(config=config)),
    )


@pytest.mark.parametrize(
    argnames=("field", "configured_cap", "trainer_cap"),
    argvalues=[
        ("limit_train_batches", None, 1),
        ("limit_train_batches", 1, 1.0),
        ("limit_train_batches", 2, 0.5),
        ("limit_val_batches", None, 1),
        ("limit_val_batches", 1, 1.0),
        ("limit_val_batches", 2, 0.5),
    ],
)
def test_setup_rejects_batch_limit_type_and_value_mismatches(
    tmp_path: Path,
    field: Literal["limit_train_batches", "limit_val_batches"],
    configured_cap: int | None,
    trainer_cap: int | float,
) -> None:
    # Regression: integer and float batch limits have different meanings.
    train_cap = configured_cap if field == "limit_train_batches" else 2
    val_cap = configured_cap if field == "limit_val_batches" else 2
    config, fingerprint = make_fingerprint(
        limit_train_batches=train_cap,
        limit_val_batches=val_cap,
    )
    settings = settings_from_config(config=config)
    if field == "limit_train_batches":
        settings = replace(settings, limit_train_batches=trainer_cap)
    else:
        settings = replace(settings, limit_val_batches=trainer_cap)

    with pytest.raises(expected_exception=ValueError, match="fingerprint"):
        invoke_setup(
            tmp_path=tmp_path,
            fingerprint=fingerprint,
            trainer=make_trainer(settings=settings),
        )


@pytest.mark.parametrize(
    argnames=("section", "setting"),
    argvalues=[
        ("optim", "epochs"),
        ("optim", "gradient_clip_val"),
        ("runtime", "limit_train_batches"),
        ("runtime", "limit_val_batches"),
    ],
)
def test_setup_rejects_missing_trainer_fingerprint_fields(
    tmp_path: Path,
    section: Literal["optim", "runtime"],
    setting: str,
) -> None:
    # Regression: a missing key must not inherit a matching Trainer default.
    config, fingerprint = make_fingerprint()
    fingerprint = change_config_setting(
        fingerprint=fingerprint,
        section=section,
        setting=setting,
        value=None,
        remove=True,
    )
    settings = settings_from_config(config=config)
    if setting == "epochs":
        settings = replace(settings, max_epochs=None)
    elif setting == "gradient_clip_val":
        settings = replace(settings, gradient_clip_val=None)
    elif setting == "limit_train_batches":
        settings = replace(settings, limit_train_batches=1.0)
    else:
        settings = replace(settings, limit_val_batches=1.0)

    with pytest.raises(expected_exception=ValueError, match="missing"):
        invoke_setup(
            tmp_path=tmp_path,
            fingerprint=fingerprint,
            trainer=make_trainer(settings=settings),
        )


@pytest.mark.parametrize(
    argnames="setting", argvalues=["epochs", "gradient_clip_val"]
)
def test_setup_rejects_null_required_trainer_settings(
    tmp_path: Path, setting: str
) -> None:
    # Regression: explicit null is valid only for the two batch-limit fields.
    config, fingerprint = make_fingerprint()
    fingerprint = change_config_setting(
        fingerprint=fingerprint,
        section="optim",
        setting=setting,
        value=None,
        remove=False,
    )
    settings = settings_from_config(config=config)
    if setting == "epochs":
        settings = replace(settings, max_epochs=None)
    else:
        settings = replace(settings, gradient_clip_val=None)

    with pytest.raises(expected_exception=ValueError, match="invalid"):
        invoke_setup(
            tmp_path=tmp_path,
            fingerprint=fingerprint,
            trainer=make_trainer(settings=settings),
        )


@pytest.mark.parametrize(
    argnames=("section", "setting", "value"),
    argvalues=[
        ("runtime", "precision", "64-true"),
        ("runtime", "log_every_n_steps", 0),
    ],
)
def test_setup_rejects_schema_invalid_trainer_settings(
    tmp_path: Path,
    section: Literal["optim", "runtime"],
    setting: str,
    value: JsonValue,
) -> None:
    # Regression: matching an invalid setting does not validate its schema.
    config, fingerprint = make_fingerprint()
    fingerprint = change_config_setting(
        fingerprint=fingerprint,
        section=section,
        setting=setting,
        value=value,
        remove=False,
    )
    settings = settings_from_config(config=config)
    if setting == "precision":
        settings = replace(settings, precision="64-true")
    else:
        settings = replace(settings, log_every_n_steps=0)

    with pytest.raises(expected_exception=ValueError, match="invalid"):
        invoke_setup(
            tmp_path=tmp_path,
            fingerprint=fingerprint,
            trainer=make_trainer(settings=settings),
        )


def test_fit_start_rejects_unsupported_active_device() -> None:
    # Regression: do not save CPU-only state for an unsupported device.
    config, fingerprint = make_fingerprint()
    callback = EpochBoundaryCheckpoint(
        tracking_directory=Path("unused"),
        run_id="preflight",
        fingerprint=fingerprint,
    )
    trainer = make_trainer(settings=settings_from_config(config=config))
    module = LinearModule().to(device="meta")

    with pytest.raises(
        expected_exception=ValueError, match="Unsupported device"
    ):
        callback.on_fit_start(trainer=trainer, pl_module=module)
