import math
from pathlib import Path
from typing import override

import pytest
import torch
from lightning.pytorch import Callback, LightningModule, Trainer
from torch.nn import functional as F
from torch.optim import AdamW, Optimizer
from torch.utils.data import DataLoader, TensorDataset

from moe_experiments.models.vit import ViT
from moe_experiments.training.module import ClassificationModule
from tests.models.test_vit import make_soft_vit
from tests.training.conftest import (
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
    def on_train_epoch_end(
        self, trainer: Trainer, pl_module: LightningModule
    ) -> None:
        self.train_accuracies.append(
            trainer.callback_metrics["train_accuracy"].item()
        )

    @override
    def on_validation_epoch_end(
        self, trainer: Trainer, pl_module: LightningModule
    ) -> None:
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


@pytest.mark.parametrize(
    argnames=("epochs", "accumulation", "cap", "training_alpha", "val_alpha"),
    argvalues=[
        (2, 2, 3, [4.0, 4.0, 3.25, 1.75, 1.75, 1.0], [3.25] * 4 + [1.0] * 4),
        (1, 1, 1, [1.0], [1.0] * 4),
    ],
    ids=["capped-accumulation-tails", "single-update"],
)
def test_soft_temperature_counts_capped_updates_and_accumulation_tails(
    device: torch.device,
    tmp_path: Path,
    epochs: int,
    accumulation: int,
    cap: int,
    training_alpha: list[float],
    val_alpha: list[float],
) -> None:
    module = ClassificationModule(
        model=make_soft_vit(device=device, learn_k=False),
        lr=0.001,
        weight_decay=0.0,
        betas=(0.9, 0.999),
        eps=1e-8,
        warmup_epochs=0,
        min_lr=0.001,
        label_smoothing=0.0,
        alpha_start=4.0,
        alpha_end=1.0,
    ).to(device=device)
    training: list[float] = []
    validation: list[float] = []

    class TemperatureTrace(Callback):
        @override
        def on_train_batch_end(
            self,
            trainer: Trainer,
            pl_module: LightningModule,
            outputs: object,
            batch: object,
            batch_idx: int,
        ) -> None:
            assert module.soft_alpha is not None
            training.append(module.soft_alpha.item())

        @override
        def on_validation_batch_end(
            self,
            trainer: Trainer,
            pl_module: LightningModule,
            outputs: object,
            batch: object,
            batch_idx: int,
            dataloader_idx: int = 0,
        ) -> None:
            assert module.soft_alpha is not None
            validation.append(module.soft_alpha.item())

    trainer = make_trainer(
        device=device,
        tmp_path=tmp_path,
        epochs=epochs,
        accumulate_grad_batches=accumulation,
        limit_train_batches=cap,
        callbacks=[TemperatureTrace()],
    )
    loader = make_loader(device=device, labels=[0, 1, 2] * 4)
    with loader_advisory(stage="train"):
        trainer.fit(
            model=module, train_dataloaders=loader, val_dataloaders=loader
        )
    # Regression: minibatch clocks and floor-counted tails anneal too early.
    assert trainer.global_step == epochs * math.ceil(cap / accumulation)
    assert training == pytest.approx(expected=training_alpha)
    assert validation == pytest.approx(expected=val_alpha)
    with loader_advisory(stage="test"):
        trainer.test(model=module, dataloaders=loader, verbose=False)
    assert module.soft_alpha is not None
    assert module.soft_alpha.item() == 1.0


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


@pytest.mark.parametrize(argnames="use_moe", argvalues=[False, True])
def test_balanced_images_are_learned_within_forty_updates(
    device: torch.device, tmp_path: Path, use_moe: bool
) -> None:
    torch.manual_seed(seed=0)
    with device:
        model = ViT(
            image_size=4,
            patch_size=2,
            in_channels=3,
            num_classes=3,
            d_model=8,
            num_layers=1,
            num_heads=2,
            ffn_hidden_dim=16,
            dropout=0.0,
            attention_dropout=0.0,
            cls_init_std=0.02,
            num_experts=2 if use_moe else None,
            expert_hidden_dim=16 if use_moe else None,
            capacity_factor=2.0 if use_moe else None,
            top_k=1,
        )
        module = ClassificationModule(
            model=model,
            lr=0.03,
            weight_decay=0.0,
            betas=(0.9, 0.999),
            eps=1e-8,
            warmup_epochs=0,
            min_lr=0.03,
            label_smoothing=0.0,
            alpha_start=None,
            alpha_end=None,
            aux_loss_weight=0.01,
        )
    labels = [0, 1, 2, 0, 1, 2]
    targets = torch.tensor(data=labels, device=device)
    images = torch.zeros(size=(6, 3, 4, 4), device=device)
    for index, label in enumerate(iterable=labels):
        images[index, label].fill_(value=0.5 if index < 3 else 1.0)
    torch.testing.assert_close(
        actual=torch.bincount(input=targets, minlength=3),
        expected=torch.tensor(data=[2, 2, 2], device=device),
    )
    loader = DataLoader(
        dataset=TensorDataset(images, targets),
        batch_size=6,
        shuffle=False,
        num_workers=0,
    )
    module.eval()
    with torch.no_grad():
        initial_logits = module(x=images)
        assert initial_logits.shape == (6, 3)
        initial_loss = F.cross_entropy(
            input=initial_logits, target=targets
        ).item()
    assert math.isfinite(initial_loss)
    module.train()
    trainer = make_trainer(device=device, tmp_path=tmp_path, epochs=40)
    with loader_advisory(stage="train"):
        trainer.fit(
            model=module, train_dataloaders=loader, val_dataloaders=loader
        )
    # Lightning releases accelerator memory by moving the module to CPU.
    module.to(device=device)
    module.eval()
    order = torch.tensor(data=[5, 1, 3, 0, 4, 2], device=device)
    with torch.no_grad():
        logits = module(x=images[order])
        assert logits.shape == (6, 3)
        final_loss = F.cross_entropy(
            input=logits, target=targets[order]
        ).item()
        accuracy = (
            (logits.argmax(dim=-1) == targets[order]).float().mean().item()
        )

    assert trainer.global_step == 40
    assert math.isfinite(final_loss)
    assert final_loss <= 0.25 * initial_loss, (
        f"Loss {initial_loss:.6f} -> {final_loss:.6f}; "
        f"required <= {0.25 * initial_loss:.6f}"
    )
    assert accuracy >= 0.95, f"Accuracy {accuracy:.6f}; required >= 0.95"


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
