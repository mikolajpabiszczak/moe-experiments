import math
from pathlib import Path
from typing import override

import pytest
import torch
from lightning.pytorch import Callback, LightningModule, Trainer
from torch.nn import functional as F
from torch.optim import AdamW, Optimizer
from torch.utils.data import TensorDataset

from moe_experiments.training.module import ClassificationModule
from tests.training.conftest import (
    assert_accuracy_reset,
    loader_advisory,
    make_loader,
    make_trainer,
    set_constant_logits,
)


def gradient_norm(*, optimizer: Optimizer) -> float:
    norms = [
        parameter.grad.detach().norm()
        for group in optimizer.param_groups
        for parameter in group["params"]
        if parameter.grad is not None
    ]
    return torch.stack(tensors=norms).norm().item()


class OptimizationTrace(Callback):
    def __init__(self) -> None:
        self.rates: list[float] = []
        self.unclipped_norms: list[float] = []
        self.clipped_norms: list[float] = []
        self.train_updates: list[int] = []
        self.val_updates: list[int] = []
        self.train_accuracies: list[float] = []
        self.val_accuracies: list[float] = []

    def record_rate(
        self,
        optimizer: Optimizer,
        args: tuple[object, ...],
        kwargs: dict[str, object],
    ) -> None:
        self.rates.append(optimizer.param_groups[0]["lr"])

    def record_clipped_gradient(
        self,
        optimizer: Optimizer,
        args: tuple[object, ...],
        kwargs: dict[str, object],
    ) -> None:
        self.clipped_norms.append(gradient_norm(optimizer=optimizer))

    @override
    def on_fit_start(
        self, trainer: Trainer, pl_module: LightningModule
    ) -> None:
        optimizer = trainer.optimizers[0]
        optimizer.register_step_pre_hook(hook=self.record_rate)
        optimizer.register_step_post_hook(hook=self.record_clipped_gradient)

    @override
    def on_before_optimizer_step(
        self,
        trainer: Trainer,
        pl_module: LightningModule,
        optimizer: Optimizer,
    ) -> None:
        self.unclipped_norms.append(gradient_norm(optimizer=optimizer))

    @override
    def on_train_epoch_start(
        self, trainer: Trainer, pl_module: LightningModule
    ) -> None:
        assert isinstance(pl_module, ClassificationModule)
        assert_accuracy_reset(metric=pl_module.train_accuracy)
        assert_accuracy_reset(metric=pl_module.val_accuracy)
        assert_accuracy_reset(metric=pl_module.test_accuracy)

    @override
    def on_train_epoch_end(
        self, trainer: Trainer, pl_module: LightningModule
    ) -> None:
        assert isinstance(pl_module, ClassificationModule)
        self.train_updates.append(pl_module.train_accuracy.update_count)
        self.train_accuracies.append(
            trainer.callback_metrics["train_accuracy"].item()
        )

    @override
    def on_validation_epoch_end(
        self, trainer: Trainer, pl_module: LightningModule
    ) -> None:
        assert isinstance(pl_module, ClassificationModule)
        self.val_updates.append(pl_module.val_accuracy.update_count)
        self.val_accuracies.append(
            trainer.callback_metrics["val_accuracy"].item()
        )


class ShiftLabels(Callback):
    def __init__(
        self, *, train_dataset: TensorDataset, val_dataset: TensorDataset
    ) -> None:
        self.train_dataset = train_dataset
        self.val_dataset = val_dataset

    @override
    def on_train_epoch_start(
        self, trainer: Trainer, pl_module: LightningModule
    ) -> None:
        labels = (
            [0, 0, 0, 1, 2] if trainer.current_epoch == 0 else [1, 1, 1, 0, 2]
        )
        for dataset in (self.train_dataset, self.val_dataset):
            dataset.tensors[1].copy_(
                other=torch.tensor(
                    data=labels, device=dataset.tensors[1].device
                )
            )


def test_adamw_settings_and_parameter_coverage(
    module: ClassificationModule, device: torch.device, tmp_path: Path
) -> None:
    loader = make_loader(device=device, labels=[0, 1, 2])
    trainer = make_trainer(device=device, tmp_path=tmp_path, epochs=2)
    with loader_advisory(stage="train"):
        trainer.fit(
            model=module, train_dataloaders=loader, val_dataloaders=loader
        )

    optimizer = trainer.optimizers[0]
    assert isinstance(optimizer, AdamW)
    assert optimizer.defaults["lr"] == 0.03
    assert optimizer.defaults["weight_decay"] == 0.05
    assert optimizer.defaults["betas"] == (0.9, 0.999)
    assert optimizer.defaults["eps"] == 1e-8
    assert len(optimizer.param_groups) == 1
    assert {
        id(parameter) for parameter in optimizer.param_groups[0]["params"]
    } == {id(parameter) for parameter in module.model.parameters()}
    assert trainer.lr_scheduler_configs[0].interval == "step"
    assert trainer.lr_scheduler_configs[0].frequency == 1


def test_accumulation_counts_updates_and_uses_expected_rates(
    module: ClassificationModule, device: torch.device, tmp_path: Path
) -> None:
    loader = make_loader(device=device, labels=[0, 1, 2] * 3)
    trace = OptimizationTrace()
    trainer = make_trainer(
        device=device,
        tmp_path=tmp_path,
        epochs=3,
        accumulate_grad_batches=2,
        callbacks=[trace],
    )
    with loader_advisory(stage="train"):
        trainer.fit(
            model=module, train_dataloaders=loader, val_dataloaders=loader
        )

    # Three full batches per epoch flush as two updates, not one.
    expected_rates = [
        0.015,
        0.03,
        0.003 + 0.027 * (2.0 + math.sqrt(2.0)) / 4.0,
        0.0165,
        0.003 + 0.027 * (2.0 - math.sqrt(2.0)) / 4.0,
        0.003,
    ]
    assert trainer.global_step == 6
    assert len(trace.rates) == 6
    torch.testing.assert_close(
        actual=torch.tensor(data=trace.rates, device=device),
        expected=torch.tensor(data=expected_rates, device=device),
    )


def test_native_clipping_bounds_the_applied_gradient_norm(
    module: ClassificationModule, device: torch.device, tmp_path: Path
) -> None:
    loader = make_loader(device=device, labels=[0, 1, 2])
    trace = OptimizationTrace()
    trainer = make_trainer(
        device=device,
        tmp_path=tmp_path,
        epochs=2,
        gradient_clip_val=0.01,
        callbacks=[trace],
    )
    with loader_advisory(stage="train"):
        trainer.fit(
            model=module, train_dataloaders=loader, val_dataloaders=loader
        )

    assert len(trace.unclipped_norms) == len(trace.clipped_norms) == 2
    assert all(norm > 0.01 for norm in trace.unclipped_norms)
    assert all(0.0 < norm <= 0.01 + 1e-7 for norm in trace.clipped_norms)


def test_fixed_batch_loss_drops_by_half_within_twenty_updates(
    module: ClassificationModule, device: torch.device, tmp_path: Path
) -> None:
    loader = make_loader(device=device, labels=[0, 0, 0])
    images, targets = next(iter(loader))
    with torch.no_grad():
        initial_loss = F.cross_entropy(
            input=module.model(x=images), target=targets
        ).item()
    initial_parameters = [
        parameter.detach().clone() for parameter in module.parameters()
    ]
    trainer = make_trainer(device=device, tmp_path=tmp_path, epochs=20)
    with loader_advisory(stage="train"):
        trainer.fit(
            model=module, train_dataloaders=loader, val_dataloaders=loader
        )
    # Lightning releases accelerator memory by moving the module to CPU.
    module.to(device=device)
    with torch.no_grad():
        final_loss = F.cross_entropy(
            input=module.model(x=images), target=targets
        ).item()

    assert trainer.global_step == 20
    assert math.isfinite(final_loss)
    assert final_loss <= 0.5 * initial_loss
    assert any(
        not torch.equal(input=before, other=after)
        for before, after in zip(
            initial_parameters, module.parameters(), strict=True
        )
    )


def test_fit_resets_metrics_between_epochs_and_stages(
    module: ClassificationModule, device: torch.device, tmp_path: Path
) -> None:
    set_constant_logits(module=module, device=device)
    train_loader = make_loader(device=device, labels=[0, 0, 0, 1, 2])
    val_loader = make_loader(device=device, labels=[0, 0, 0, 1, 2])
    assert isinstance(train_loader.dataset, TensorDataset)
    assert isinstance(val_loader.dataset, TensorDataset)
    shift = ShiftLabels(
        train_dataset=train_loader.dataset, val_dataset=val_loader.dataset
    )
    trace = OptimizationTrace()
    trainer = make_trainer(
        device=device, tmp_path=tmp_path, epochs=2, callbacks=[shift, trace]
    )
    with loader_advisory(stage="train"):
        trainer.fit(
            model=module,
            train_dataloaders=train_loader,
            val_dataloaders=val_loader,
        )

    for accuracies in (trace.train_accuracies, trace.val_accuracies):
        torch.testing.assert_close(
            actual=torch.tensor(data=accuracies, device=device),
            expected=torch.tensor(data=[0.6, 0.2], device=device),
        )
    assert trace.train_updates == [2, 2]
    assert trace.val_updates == [2, 2]
    assert_accuracy_reset(metric=module.train_accuracy)
    assert_accuracy_reset(metric=module.val_accuracy)
    assert_accuracy_reset(metric=module.test_accuracy)


def test_unbounded_training_length_fails_before_updates(
    module: ClassificationModule, device: torch.device, tmp_path: Path
) -> None:
    loader = make_loader(device=device, labels=[0, 1, 2])
    trainer = make_trainer(device=device, tmp_path=tmp_path, epochs=-1)
    with (
        loader_advisory(stage="train"),
        pytest.raises(
            expected_exception=ValueError, match=r"finite.*positive"
        ),
    ):
        trainer.fit(
            model=module, train_dataloaders=loader, val_dataloaders=loader
        )
    assert trainer.global_step == 0
