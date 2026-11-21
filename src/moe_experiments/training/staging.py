import hashlib
import random
from pathlib import Path
from typing import Any, override

import torch
from lightning.pytorch import LightningModule, Trainer
from lightning.pytorch.callbacks import Checkpoint
from lightning.pytorch.trainer.states import TrainerFn
from pydantic import ValidationError

from moe_experiments.config.optimization.optim import OptimConfig
from moe_experiments.config.runtime import RuntimeConfig
from moe_experiments.training._checkpoint_format import (
    EPOCH_BOUNDARY_STATE_KEY,
    CheckpointRecord,
    CheckpointRole,
    LatestCheckpointRecord,
    ValidationPoint,
    checkpoint_path,
    select_best,
)
from moe_experiments.training._durable_files import (
    sync_directory,
    sync_file,
    write_json,
)
from moe_experiments.training.fingerprint import (
    FingerprintResult,
    _canonical_json_bytes,
)


def _file_identity(*, path: Path) -> tuple[str, int]:
    size = path.stat().st_size
    with path.open(mode="rb") as stream:
        digest = hashlib.file_digest(stream, "sha256").hexdigest()
    return digest, size


class EpochBoundaryCheckpoint(Checkpoint):
    """Stage full Best and Latest checkpoints at validated epoch boundaries.

    This callback is for the future storage lifecycle; it does not publish
    artifacts, create a completion record or resume an interrupted run.

    Args:
        tracking_directory: Existing local directory containing the tracking
            store and its per-run staging workspaces.
        run_id: MLflow attempt identifier for a new staging workspace.
        fingerprint: Material-input digest and its schema-versioned payload.

    Raises:
        ValueError: If the run identifier is not one path component.
    """

    def __init__(
        self,
        *,
        tracking_directory: Path,
        run_id: str,
        fingerprint: FingerprintResult,
    ) -> None:
        super().__init__()
        if not run_id or run_id in (".", "..") or Path(run_id).name != run_id:
            raise ValueError("Run ID must be a single path component")
        self.tracking_directory = tracking_directory
        self.run_id = run_id
        self.fingerprint = fingerprint
        self._workspace = tracking_directory / "staging" / run_id
        self._checkpoints = self._workspace / "checkpoints"
        self._history: list[ValidationPoint] = []
        self._selection: ValidationPoint | None = None
        self._best: CheckpointRecord | None = None
        self._latest: LatestCheckpointRecord | None = None
        self._validation: ValidationPoint | None = None

    @override
    def setup(
        self, trainer: Trainer, pl_module: LightningModule, stage: str
    ) -> None:
        """Prepare a new staging workspace before fitting starts.

        Args:
            trainer: Trainer that will execute the fit.
            pl_module: Module attached to the Trainer.
            stage: Lightning stage; only `fit` creates staging.

        Raises:
            ValueError: If the fingerprint digest does not match its payload
                or the Trainer does not use supported epoch boundaries.
            FileExistsError: If this attempt's workspace already exists.
            OSError: If staging cannot be created or durably written.
        """
        if stage != "fit":
            return
        canonical_payload = _canonical_json_bytes(
            payload=self.fingerprint.payload
        )
        digest = hashlib.sha256(canonical_payload).hexdigest()
        if digest != self.fingerprint.digest:
            raise ValueError("Fingerprint digest does not match its payload")
        self._validate_trainer(trainer=trainer)
        staging = self.tracking_directory / "staging"
        staging.mkdir(exist_ok=True)
        sync_directory(path=self.tracking_directory)
        self._workspace.mkdir()
        sync_directory(path=staging)
        self._checkpoints.mkdir()
        sync_directory(path=self._workspace)
        write_json(
            path=self._workspace / "fingerprint.json",
            value={
                "digest": self.fingerprint.digest,
                "payload": self.fingerprint.payload,
            },
        )

    def _validate_trainer(self, *, trainer: Trainer) -> None:
        interval = getattr(trainer, "val_check_interval", None)
        device = trainer.strategy.root_device.type
        if (
            trainer.world_size != 1
            or device not in {"cpu", "mps", "cuda"}
            or trainer.max_steps != -1
            or trainer.check_val_every_n_epoch != 1
            or not isinstance(interval, float)
            or interval != 1.0
            or trainer.limit_train_batches == 0
            or trainer.limit_val_batches == 0
        ):
            raise ValueError(
                "Staging requires one supported device and one complete "
                "validation per training epoch"
            )
        self._validate_fingerprinted_settings(trainer=trainer)

    def _validate_fingerprinted_settings(self, *, trainer: Trainer) -> None:
        configuration = self.fingerprint.payload.get("config")
        if not isinstance(configuration, dict):
            raise ValueError("Fingerprint payload lacks its configuration")
        runtime = configuration.get("runtime")
        optimization = configuration.get("optim")
        if not isinstance(runtime, dict) or not isinstance(optimization, dict):
            raise ValueError(
                "Fingerprint configuration lacks Trainer settings"
            )

        required_fields = {
            "runtime": (
                "device",
                "precision",
                "log_every_n_steps",
                "limit_train_batches",
                "limit_val_batches",
            ),
            "optim": (
                "epochs",
                "accumulate_grad_batches",
                "gradient_clip_val",
            ),
        }
        missing = [
            f"{section}.{field}"
            for section, values in (
                ("runtime", runtime),
                ("optim", optimization),
            )
            for field in required_fields[section]
            if field not in values
        ]
        if missing:
            raise ValueError(
                "Fingerprint configuration is missing required Trainer "
                f"settings: {', '.join(missing)}"
            )

        try:
            runtime_config = RuntimeConfig.model_validate(obj=runtime)
            optim_config = OptimConfig.model_validate(obj=optimization)
        except ValidationError as error:
            raise ValueError(
                "Fingerprint configuration has invalid Trainer settings"
            ) from error

        expected: dict[str, object] = {
            "device": runtime_config.device,
            "precision": runtime_config.precision,
            "log_every_n_steps": runtime_config.log_every_n_steps,
            "max_epochs": optim_config.epochs,
            "limit_train_batches": (
                1.0
                if runtime_config.limit_train_batches is None
                else runtime_config.limit_train_batches
            ),
            "limit_val_batches": (
                1.0
                if runtime_config.limit_val_batches is None
                else runtime_config.limit_val_batches
            ),
            "accumulate_grad_batches": optim_config.accumulate_grad_batches,
            "gradient_clip_val": optim_config.gradient_clip_val,
            "gradient_clip_algorithm": "norm",
        }
        clip_algorithm = trainer.gradient_clip_algorithm
        actual: dict[str, object] = {
            "device": trainer.strategy.root_device.type,
            "precision": trainer.precision,
            "log_every_n_steps": getattr(trainer, "log_every_n_steps", None),
            "max_epochs": trainer.max_epochs,
            "limit_train_batches": trainer.limit_train_batches,
            "limit_val_batches": trainer.limit_val_batches,
            "accumulate_grad_batches": trainer.accumulate_grad_batches,
            "gradient_clip_val": trainer.gradient_clip_val,
            "gradient_clip_algorithm": getattr(
                clip_algorithm, "value", clip_algorithm
            ),
        }
        for name, expected_value in expected.items():
            actual_value = actual[name]
            if (
                type(actual_value) is not type(expected_value)
                or actual_value != expected_value
            ):
                raise ValueError(
                    f"Trainer {name} does not match fingerprint configuration"
                )

    @override
    def on_fit_start(
        self, trainer: Trainer, pl_module: LightningModule
    ) -> None:
        """Reject unsupported devices and epoch-interval schedulers.

        Args:
            trainer: Trainer with its configured learning-rate schedulers.
            pl_module: Module attached to the Trainer on its active device.

        Raises:
            ValueError: If the device is unsupported or a scheduler advances
                at epoch end.
        """
        if pl_module.device.type not in {"cpu", "mps", "cuda"}:
            raise ValueError(
                f"Unsupported device for checkpoint staging: "
                f"{pl_module.device.type}"
            )
        if any(
            scheduler.interval != "step"
            for scheduler in trainer.lr_scheduler_configs
        ):
            raise ValueError("Staging requires update-indexed schedulers")

    @override
    def on_validation_end(
        self, trainer: Trainer, pl_module: LightningModule
    ) -> None:
        """Remember the completed fit validation, excluding sanity checks.

        Args:
            trainer: Trainer supplying the epoch and validation metric.
            pl_module: Module attached to the Trainer.

        Raises:
            ValueError: If validation is missing, repeated or out of order.
        """
        if trainer.state.fn != TrainerFn.FITTING or trainer.sanity_checking:
            return
        metric = trainer.callback_metrics.get("val_accuracy")
        if not isinstance(metric, torch.Tensor) or metric.numel() != 1:
            raise ValueError("Epoch validation requires scalar val_accuracy")
        accuracy = float(metric.item())
        epoch = trainer.current_epoch
        step = trainer.global_step
        if (
            self._validation is not None
            or epoch != len(self._history)
            or (self._history and step <= self._history[-1].global_step)
        ):
            raise ValueError("Invalid or repeated epoch validation")
        try:
            self._validation = ValidationPoint(
                epoch=epoch, global_step=step, val_accuracy=accuracy
            )
        except ValidationError as error:
            raise ValueError("Invalid or repeated epoch validation") from error

    @override
    def on_train_epoch_end(
        self, trainer: Trainer, pl_module: LightningModule
    ) -> None:
        """Commit the completed epoch's Best/Latest recovery boundary.

        Args:
            trainer: Trainer whose full state is saved.
            pl_module: Module attached to the Trainer.

        Raises:
            ValueError: If the epoch lacks its matching validation result.
            FileExistsError: If a new checkpoint path already exists.
            OSError: If a checkpoint or recovery record cannot be committed.
            RuntimeError: If a checkpoint changes during integrity checks.
        """
        point = self._validation
        if (
            point is None
            or point.epoch != trainer.current_epoch
            or point.global_step != trainer.global_step
        ):
            raise ValueError("Training epoch lacks matching validation")
        self._history.append(point)
        previous_best = self._best
        previous_latest = self._latest
        # Only compare the incumbent and the new point, in epoch order.
        if (
            previous_best is None
            or select_best(incumbent=previous_best, candidate=point) is point
        ):
            self._selection = point
            # A Best checkpoint cannot contain its own not-yet-known digest.
            self._best = None
            best = self._save_checkpoint(
                trainer=trainer, role="best", point=point
            )
            write_json(
                path=self._workspace / "best.json", value=best.model_dump()
            )
            self._best = best
        best = self._best
        assert best is not None
        latest_record = self._save_checkpoint(
            trainer=trainer, role="latest", point=point
        )
        latest = LatestCheckpointRecord.model_validate(
            obj={**latest_record.model_dump(), "best": best}
        )
        write_json(
            path=self._workspace / "latest.json", value=latest.model_dump()
        )
        self._latest = latest
        self._validation = None
        self._remove_superseded(
            previous_best=previous_best, previous_latest=previous_latest
        )

    def _save_checkpoint(
        self,
        *,
        trainer: Trainer,
        role: CheckpointRole,
        point: ValidationPoint,
    ) -> CheckpointRecord:
        relative_path = checkpoint_path(role=role, epoch=point.epoch)
        path = self._workspace / relative_path
        if path.exists() or path.is_symlink():
            raise FileExistsError(f"Checkpoint already exists: {path}")
        trainer.save_checkpoint(filepath=path, weights_only=False)
        sync_file(path=path)
        sync_directory(path=self._checkpoints)
        digest, size = _file_identity(path=path)
        if _file_identity(path=path) != (digest, size):
            raise RuntimeError(
                f"Checkpoint changed during verification: {path}"
            )
        return CheckpointRecord(
            schema_version=1,
            role=role,
            run_id=self.run_id,
            fingerprint=self.fingerprint.digest,
            epoch=point.epoch,
            global_step=point.global_step,
            val_accuracy=point.val_accuracy,
            checkpoint=relative_path,
            checkpoint_sha256=digest,
            checkpoint_bytes=size,
        )

    def _remove_superseded(
        self,
        *,
        previous_best: CheckpointRecord | None,
        previous_latest: LatestCheckpointRecord | None,
    ) -> None:
        assert self._best is not None
        assert self._latest is not None
        retained = {self._best.checkpoint, self._latest.checkpoint}
        removed = False
        for record in (previous_best, previous_latest):
            if record is not None and record.checkpoint not in retained:
                (self._workspace / record.checkpoint).unlink()
                removed = True
        if removed:
            sync_directory(path=self._checkpoints)

    @property
    @override
    def state_key(self) -> str:
        """Return the stable key for the callback's persisted state.

        Returns:
            The key under which Lightning stores the epoch-boundary state.
        """
        return EPOCH_BOUNDARY_STATE_KEY

    @override
    def state_dict(self) -> dict[str, Any]:
        """Save the validation prefix and Best selection in full checkpoints.

        Returns:
            Ordered history, selected point and current Best recovery record.
        """
        return {
            "history": [point.model_dump() for point in self._history],
            "selection": self._selection.model_dump()
            if self._selection
            else None,
            "best": self._best.model_dump() if self._best else None,
        }

    @override
    def on_save_checkpoint(
        self,
        trainer: Trainer,
        pl_module: LightningModule,
        checkpoint: dict[str, Any],
    ) -> None:
        """Capture process RNG state not included in Lightning checkpoints.

        Args:
            trainer: Trainer creating the full checkpoint.
            pl_module: Module identifying the active device.
            checkpoint: Lightning checkpoint dictionary to extend.
        """
        rng: dict[str, Any] = {
            "python": random.getstate(),
            "torch_cpu": torch.get_rng_state(),
        }
        if pl_module.device.type == "mps":
            rng["accelerator"] = torch.mps.get_rng_state()
        elif pl_module.device.type == "cuda":
            rng["accelerator"] = torch.cuda.get_rng_state(
                device=pl_module.device
            )
        checkpoint["recovery_rng"] = rng
