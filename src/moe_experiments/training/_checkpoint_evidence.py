"""Verify the full checkpoints and validation history of a completed fit."""

import math
from itertools import pairwise
from pathlib import Path
from typing import cast

import torch

from moe_experiments.tracking import measure_file
from moe_experiments.training._checkpoint_format import (
    EPOCH_BOUNDARY_STATE_KEY,
    CheckpointRecord,
    LatestCheckpointRecord,
    ValidationPoint,
    select_best,
)


def _has_single_state(*, value: object) -> bool:
    return (
        isinstance(value, list)
        and len(value) == 1
        and isinstance(value[0], dict)
        and bool(value[0])
    )


def _has_loader_generators(*, data: object) -> bool:
    if not isinstance(data, dict):
        return False
    generators = data.get("generators")
    return (
        isinstance(generators, dict)
        and set(generators) == {"train", "val", "test"}
        and all(
            isinstance(value, torch.Tensor) for value in generators.values()
        )
    )


def _validate_recovery_state(
    *, saved: dict[str, object], requires_accelerator_rng: bool
) -> dict[str, object]:
    state = saved.get("state_dict")
    rng = saved.get("recovery_rng")
    if (
        not isinstance(state, dict)
        or not state
        or not _has_single_state(value=saved.get("optimizer_states"))
        or not _has_single_state(value=saved.get("lr_schedulers"))
        or not isinstance(saved.get("callbacks"), dict)
        or not isinstance(rng, dict)
        or "python" not in rng
        or not isinstance(rng.get("torch_cpu"), torch.Tensor)
        or not _has_loader_generators(data=saved.get("CIFAR100DataModule"))
    ):
        raise ValueError("Checkpoint lacks full recovery state")
    if requires_accelerator_rng and not isinstance(
        rng.get("accelerator"), torch.Tensor
    ):
        raise ValueError("Checkpoint lacks accelerator RNG state")
    return cast(dict[str, object], state)


def _validate_soft_temperature(*, state: dict[str, object]) -> None:
    alpha = state.get("soft_alpha")
    if not isinstance(alpha, torch.Tensor) or alpha.numel() != 1:
        raise ValueError("Checkpoint lacks valid soft temperature")
    temperature = float(alpha.item())
    if not math.isfinite(temperature) or temperature <= 0.0:
        raise ValueError("Checkpoint lacks valid soft temperature")


def _checkpoint(
    *,
    path: Path,
    record: CheckpointRecord,
    requires_accelerator_rng: bool,
    requires_soft_temperature: bool,
    identity_verified: bool = False,
) -> dict[str, object]:
    if path.is_symlink() or not path.is_file():
        raise ValueError(f"Checkpoint is not a regular file: {path}")
    if not identity_verified and measure_file(path=path) != (
        record.checkpoint_sha256,
        record.checkpoint_bytes,
    ):
        raise ValueError("Checkpoint size or digest does not match its record")
    loaded = torch.load(f=path, map_location="cpu", weights_only=True)
    if not isinstance(loaded, dict):
        raise ValueError("Checkpoint is not a mapping")
    saved = cast(dict[str, object], loaded)
    if (
        saved.get("epoch") != record.epoch
        or saved.get("global_step") != record.global_step
    ):
        raise ValueError("Checkpoint boundary does not match its record")
    state = _validate_recovery_state(
        saved=saved, requires_accelerator_rng=requires_accelerator_rng
    )
    if requires_soft_temperature:
        _validate_soft_temperature(state=state)
    return saved


def _callback_state(*, saved: dict[str, object]) -> dict[str, object]:
    callbacks = saved.get("callbacks")
    if not isinstance(callbacks, dict):
        raise ValueError("Checkpoint lacks callback state")
    state = callbacks.get(EPOCH_BOUNDARY_STATE_KEY)
    if not isinstance(state, dict):
        raise ValueError("Checkpoint lacks epoch-boundary selection state")
    return cast(dict[str, object], state)


def _history(*, state: dict[str, object]) -> list[ValidationPoint]:
    values = state.get("history")
    if not isinstance(values, list):
        raise ValueError("Checkpoint lacks validation history")
    return [ValidationPoint.model_validate(obj=value) for value in values]


def _ordered_history(
    *, state: dict[str, object], latest: LatestCheckpointRecord, epochs: int
) -> list[ValidationPoint]:
    history = _history(state=state)
    if (
        len(history) != epochs
        or [point.epoch for point in history] != list(range(epochs))
        or any(
            left.global_step >= right.global_step
            for left, right in pairwise(history)
        )
        or latest.epoch != epochs - 1
    ):
        raise ValueError(
            "Checkpoint lacks a complete ordered validation history"
        )
    last = history[-1]
    if (last.epoch, last.global_step, last.val_accuracy) != (
        latest.epoch,
        latest.global_step,
        latest.val_accuracy,
    ):
        raise ValueError("Latest record disagrees with checkpoint history")
    return history


def validate_best_checkpoint(
    *,
    best: CheckpointRecord,
    path: Path,
    requires_accelerator_rng: bool,
    requires_soft_temperature: bool,
    identity_verified: bool = False,
) -> dict[str, object]:
    """Verify and load one published Best checkpoint.

    Args:
        best: Best recovery record with ownership already checked.
        path: Downloaded Best checkpoint file.
        requires_accelerator_rng: Whether the fit used MPS or CUDA.
        requires_soft_temperature: Whether the fit used soft routing.
        identity_verified: Whether the caller already verified the identity
            against the recovery record.

    Returns:
        Deserialized Best checkpoint contents for inference.

    Raises:
        ValueError: If checkpoint identity, boundary or state is invalid.
        OSError: If the checkpoint cannot be read.
        RuntimeError: If PyTorch cannot load the checkpoint.
        pickle.UnpicklingError: If weights-only loading rejects the contents.
    """
    if best.role != "best":
        raise ValueError("Recovery record has invalid role")
    return _checkpoint(
        path=path,
        record=best,
        requires_accelerator_rng=requires_accelerator_rng,
        requires_soft_temperature=requires_soft_temperature,
        identity_verified=identity_verified,
    )


def validate_completed_checkpoints(
    *,
    best: CheckpointRecord,
    latest: LatestCheckpointRecord,
    paths: dict[str, Path],
    epochs: int,
    requires_accelerator_rng: bool,
    requires_soft_temperature: bool,
) -> list[ValidationPoint]:
    """Verify checkpoint evidence without proving completion or publication.

    Args:
        best: Best record with ownership and relative path already checked.
        latest: Latest record with ownership and relative path already checked.
        paths: Local paths keyed by the records' relative checkpoint paths.
        epochs: Positive configured count of training epochs.
        requires_accelerator_rng: Whether the fit used MPS or CUDA.
        requires_soft_temperature: Whether the fit used soft routing.

    Returns:
        Verified validation history in epoch order.

    Raises:
        ValueError: If the records, checkpoint state, or history disagree.
        OSError: If a checkpoint cannot be read.
        RuntimeError: If PyTorch cannot load a checkpoint.
        pickle.UnpicklingError: If weights-only loading rejects the contents.
    """
    if best.role != "best" or latest.best.role != "best":
        raise ValueError("Recovery records have invalid roles")
    # Matching the checked Best record also binds Latest's embedded Best.
    if latest.best != best or best.epoch > latest.epoch:
        raise ValueError("Latest does not bind the committed Best record")
    if best.checkpoint not in paths or latest.checkpoint not in paths:
        raise ValueError("Recovery checkpoints are missing")
    best_saved = _checkpoint(
        path=paths[best.checkpoint],
        record=best,
        requires_accelerator_rng=requires_accelerator_rng,
        requires_soft_temperature=requires_soft_temperature,
    )
    latest_saved = _checkpoint(
        path=paths[latest.checkpoint],
        record=latest,
        requires_accelerator_rng=requires_accelerator_rng,
        requires_soft_temperature=requires_soft_temperature,
    )
    latest_state = _callback_state(saved=latest_saved)
    history = _ordered_history(
        state=latest_state, latest=latest, epochs=epochs
    )
    selected = history[0]
    for point in history[1:]:
        selected = select_best(incumbent=selected, candidate=point)
    if (
        (selected.epoch, selected.global_step, selected.val_accuracy)
        != (best.epoch, best.global_step, best.val_accuracy)
        or latest_state.get("selection") != selected.model_dump()
        or latest_state.get("best") != best.model_dump()
    ):
        raise ValueError("Checkpoint selection does not match earliest Best")
    best_state = _callback_state(saved=best_saved)
    if (
        _history(state=best_state) != history[: best.epoch + 1]
        or best_state.get("selection") != selected.model_dump()
    ):
        raise ValueError("Best checkpoint selection does not match history")
    return history
