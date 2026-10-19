import math
from collections.abc import Sequence
from copy import deepcopy
from pathlib import Path
from typing import Literal, override

import pytest
import torch
from torch import Tensor
from torchmetrics.classification import MulticlassAccuracy

from moe_experiments.metrics.routing import SoftRoutingMetrics
from moe_experiments.models.moe.ffn import MoEFFN
from moe_experiments.models.transformer_block import TransformerBlock
from moe_experiments.models.vit import ViT
from moe_experiments.training.module import ClassificationModule
from tests.models.test_vit import make_small_moe_vit, make_soft_vit
from tests.training.conftest import (
    loader_advisory,
    make_loader,
    make_trainer,
    set_constant_logits,
    unattached_logging,
)


def expected_loss(*, labels: list[int]) -> float:
    log_partition = math.log(math.exp(2.0) + 1.0 + math.exp(-1.0))
    return log_partition - sum(
        [2.0, 0.0, -1.0][label] for label in labels
    ) / len(labels)


@pytest.mark.parametrize(argnames="stage", argvalues=["train", "val", "test"])
def test_soft_steps_use_classification_loss_and_preserve_gradients(
    device: torch.device, stage: str
) -> None:
    model = make_soft_vit(device=device)
    reference = deepcopy(x=model)
    module = ClassificationModule(
        model=model,
        lr=0.03,
        weight_decay=0.0,
        betas=(0.9, 0.999),
        eps=1e-8,
        warmup_epochs=0,
        min_lr=0.03,
        label_smoothing=0.1,
        alpha_start=0.9,
        alpha_end=0.2,
        aux_loss_weight=0.0,
    ).to(device=device)
    images = torch.randn(size=(3, 3, 4, 4), device=device)
    targets = torch.tensor(data=[0, 1, 2], device=device)
    logits = reference.forward_with_soft_routing(
        x=images, alpha=images.new_tensor(data=0.9)
    )
    assert logits.shape == (3, 5)
    epsilon = 0.1 if stage == "train" else 0.0
    q = torch.full_like(input=logits, fill_value=epsilon / 5.0)
    q[torch.arange(end=3, device=device), targets] += 1.0 - epsilon
    expected = -(q * logits.log_softmax(dim=-1)).sum(dim=-1).mean()
    step = {
        "train": module.training_step,
        "val": module.validation_step,
        "test": module.test_step,
    }[stage]
    # Regression: automatic steps previously selected the discrete forward.
    with unattached_logging():
        actual = step(batch=[images, targets], batch_idx=0)
    assert actual.shape == ()
    torch.testing.assert_close(actual=actual, expected=expected)
    torch.testing.assert_close(actual=module(x=images), expected=logits)
    actual.backward()
    expected.backward()
    for name, parameter in model.named_parameters():
        assert parameter.grad is not None
        torch.testing.assert_close(
            actual=parameter.grad,
            expected=reference.get_parameter(target=name).grad,
        )
    for fragment in (".router.proj.", ".router.eta", ".experts."):
        assert any(
            parameter.grad is not None
            and torch.count_nonzero(input=parameter.grad).item() > 0
            for name, parameter in model.named_parameters()
            if fragment in name
        )


def test_soft_logging_weights_tokens_and_resets(
    module: ClassificationModule, tmp_path: Path
) -> None:
    class DiagnosticModule(ClassificationModule):
        offset: float = 0.0

        @override
        def validation_step(
            self, batch: Sequence[Tensor], batch_idx: int
        ) -> Tensor:
            count = batch[0].shape[0]
            value = float(batch_idx + 1) + self.offset
            self.log_soft_routing_metrics(
                stage="val",
                layer_metrics={
                    2: SoftRoutingMetrics(
                        mean_active_experts=torch.tensor(data=value),
                        k=torch.tensor(data=value + 0.25),
                        router_entropy=torch.tensor(data=value / 2),
                        tokens_dropped=torch.tensor(data=batch_idx),
                        capacity_overflow=torch.tensor(
                            data=[batch_idx, batch_idx + 1]
                        ),
                        token_count=count,
                        capacity=1,
                    )
                },
            )
            return torch.tensor(data=0.0)

    diagnostics = DiagnosticModule(
        model=module.model.cpu(),
        lr=0.03,
        weight_decay=0.0,
        betas=(0.9, 0.999),
        eps=1e-8,
        warmup_epochs=0,
        min_lr=0.03,
        label_smoothing=0.0,
        alpha_start=None,
        alpha_end=None,
    )
    trainer = make_trainer(
        device=torch.device(device="cpu"), tmp_path=tmp_path
    )
    loader = make_loader(
        device=torch.device(device="cpu"), labels=[0, 1, 2, 0, 1]
    )
    # Regression: equal batch weighting and stale reductions corrupt epochs.
    for offset in (0.0, 3.0):
        diagnostics.offset = offset
        with loader_advisory(stage="val"):
            trainer.validate(
                model=diagnostics, dataloaders=loader, verbose=False
            )
        expected = {
            "mean_active_experts": 1.4 + offset,
            "k": 1.65 + offset,
            "router_entropy": 0.7 + offset / 2,
            "tokens_dropped": 1.0,
            "capacity_overflow_expert_0": 1.0,
            "capacity_overflow_expert_1": 3.0,
        }
        assert set(trainer.callback_metrics) == {
            f"val_moe_layer_2_{name}" for name in expected
        }
        for name, value in expected.items():
            torch.testing.assert_close(
                actual=trainer.callback_metrics[f"val_moe_layer_2_{name}"],
                expected=torch.tensor(data=value),
            )


@pytest.mark.parametrize(argnames="stage", argvalues=["train", "val", "test"])
def test_dense_smoothing_stage_loss_accuracy_and_gradient(
    module: ClassificationModule,
    device: torch.device,
    stage: str,
) -> None:
    epsilon = 0.1
    smoothed = ClassificationModule(
        model=module.model,
        lr=0.03,
        weight_decay=0.05,
        betas=(0.9, 0.999),
        eps=1e-8,
        warmup_epochs=1,
        min_lr=0.003,
        label_smoothing=epsilon,
        alpha_start=None,
        alpha_end=None,
    ).to(device=device)
    set_constant_logits(module=smoothed, device=device)
    images = torch.randn(size=(3, 3, 4, 4), device=device)
    targets = torch.tensor(data=[0, 0, 2], device=device)
    logits = smoothed(x=images)
    effective = epsilon if stage == "train" else 0.0
    q = torch.full_like(input=logits, fill_value=effective / 3.0)
    q[torch.arange(end=3, device=device), targets] += 1.0 - effective
    expected = -(q * logits.log_softmax(dim=-1)).sum(dim=-1).mean()
    step = {
        "train": smoothed.training_step,
        "val": smoothed.validation_step,
        "test": smoothed.test_step,
    }[stage]
    with unattached_logging():
        actual = step(batch=[images, targets], batch_idx=0)
    assert actual.shape == ()
    torch.testing.assert_close(actual=actual, expected=expected)
    actual.backward()
    assert smoothed.model.head.bias.grad is not None
    torch.testing.assert_close(
        actual=smoothed.model.head.bias.grad,
        expected=(logits.detach().softmax(dim=-1) - q).mean(dim=0),
    )
    metric = {
        "train": smoothed.train_accuracy,
        "val": smoothed.val_accuracy,
        "test": smoothed.test_accuracy,
    }[stage]
    torch.testing.assert_close(
        actual=MulticlassAccuracy.compute(self=metric),
        expected=torch.tensor(data=2.0 / 3.0, device=device),
    )


def make_balanced_loss_module(
    *,
    device: torch.device,
    weight: float,
    lr: float = 0.03,
    label_smoothing: float = 0.0,
) -> ClassificationModule:
    model = make_small_moe_vit(device=device)
    with torch.no_grad():
        model.head.weight.zero_()
        model.head.bias.copy_(
            other=torch.tensor(data=[2.0, 0.0, -1.0, -2.0, 1.0], device=device)
        )
        for block, probabilities in zip(
            model.blocks,
            ([0.6, 0.3, 0.1], [0.2, 0.3, 0.5]),
            strict=True,
        ):
            assert isinstance(block, TransformerBlock)
            assert isinstance(block.ffn, MoEFFN)
            block.ffn.router.proj.weight.zero_()
            block.ffn.router.proj.bias.copy_(
                other=torch.tensor(data=probabilities, device=device).log()
            )
    with device:
        return ClassificationModule(
            label_smoothing=label_smoothing,
            alpha_start=None,
            alpha_end=None,
            model=model,
            lr=lr,
            weight_decay=0.05,
            betas=(0.9, 0.999),
            eps=1e-8,
            warmup_epochs=0,
            min_lr=0.0,
            aux_loss_weight=weight,
        )


@pytest.mark.parametrize(
    argnames=("stage", "weight"),
    argvalues=[("train", 0.0), ("train", 0.2), ("val", 0.2), ("test", 0.2)],
)
def test_auxiliary_objective_and_stage_separation(
    device: torch.device,
    weight: float,
    stage: str,
) -> None:
    torch.manual_seed(seed=0)
    epsilon = 0.1
    module = make_balanced_loss_module(
        device=device, weight=weight, label_smoothing=epsilon
    )
    images = torch.randn(size=(2, 3, 4, 4), device=device)
    targets = torch.tensor(data=[0, 1], device=device)
    classification = (
        math.log(sum(math.exp(value) for value in (2.0, 0.0, -1.0, -2.0, 1.0)))
        - 1.0
    )
    if stage == "train":
        classification += epsilon
    # Losses are 3*.6 and 3*.5; their mean is 1.65, regardless of overflow.
    expected = classification + (weight * 1.65 if stage == "train" else 0.0)
    step = {
        "train": module.training_step,
        "val": module.validation_step,
        "test": module.test_step,
    }[stage]
    calls: list[int] = []

    def observe(
        model: torch.nn.Module, inputs: tuple[object, ...], output: object
    ) -> None:
        calls.append(id(model))

    watched: list[torch.nn.Module] = [module.model]
    for block, selected in zip(module.model.blocks, (0, 2), strict=True):
        assert isinstance(block, TransformerBlock)
        assert isinstance(block.ffn, MoEFFN)
        watched.extend((block.ffn.router, block.ffn.experts[selected]))
    handles = [model.register_forward_hook(hook=observe) for model in watched]
    try:
        with unattached_logging():
            actual = step(batch=[images, targets], batch_idx=0)
    finally:
        for handle in handles:
            handle.remove()

    assert sorted(calls) == sorted(id(model) for model in watched[1:])
    assert actual.shape == ()
    torch.testing.assert_close(
        actual=actual, expected=torch.tensor(data=expected, device=device)
    )
    if stage == "train":
        actual.backward()
        for block, probabilities, selected in zip(
            module.model.blocks,
            ([0.6, 0.3, 0.1], [0.2, 0.3, 0.5]),
            (0, 2),
            strict=True,
        ):
            assert isinstance(block, TransformerBlock)
            assert isinstance(block.ffn, MoEFFN)
            p = torch.tensor(data=probabilities, device=device)
            indicator = torch.zeros(size=(3,), device=device)
            indicator[selected] = 1.0
            expected_gradient = weight * 1.5 * p * (indicator - p[selected])
            assert block.ffn.router.proj.bias.grad is not None
            torch.testing.assert_close(
                actual=block.ffn.router.proj.bias.grad,
                expected=expected_gradient,
            )


def test_auxiliary_training_metrics_weight_examples(
    device: torch.device,
    tmp_path: Path,
) -> None:
    epsilon = 0.1
    # A negligible positive LR preserves the hand-calculated reference.
    module = make_balanced_loss_module(
        device=device, weight=0.2, lr=1e-30, label_smoothing=epsilon
    )
    loader = make_loader(device=device, labels=[0, 0, 0, 1, 2])
    trainer = make_trainer(device=device, tmp_path=tmp_path)

    with loader_advisory(stage="train"):
        trainer.fit(
            model=module, train_dataloaders=loader, val_dataloaders=loader
        )

    metrics = {
        name: value.to(device=device)
        for name, value in trainer.callback_metrics.items()
    }
    assert {"train_loss", "train_classification_loss", "train_aux_loss"} <= (
        metrics.keys()
    )
    torch.testing.assert_close(
        actual=metrics["train_loss"],
        expected=metrics["train_classification_loss"]
        + 0.2 * metrics["train_aux_loss"],
    )
    classification = (
        math.log(sum(math.exp(value) for value in (2.0, 0.0, -1.0, -2.0, 1.0)))
        - 1.0
        + epsilon
    )
    torch.testing.assert_close(
        actual=metrics["train_classification_loss"],
        expected=torch.tensor(data=classification, device=device),
    )
    torch.testing.assert_close(
        actual=metrics["train_aux_loss"],
        expected=torch.tensor(data=1.65, device=device),
    )


def test_forward_shape_and_model_delegation(
    module: ClassificationModule,
    device: torch.device,
) -> None:
    torch.manual_seed(seed=2)
    images = torch.randn(size=(1, 3, 4, 4), device=device)

    actual = module(x=images)
    expected = module.model(x=images)

    assert actual.shape == (1, 3)
    torch.testing.assert_close(actual=actual, expected=expected)


def test_accuracy_aggregates_counts_and_isolates_stages(
    module: ClassificationModule, device: torch.device
) -> None:
    set_constant_logits(module=module, device=device)
    torch.manual_seed(seed=5)
    images = torch.randn(size=(5, 3, 4, 4), device=device)
    targets = torch.tensor(data=[0, 0, 0, 1, 2], device=device)
    for start, end in ((0, 3), (3, 5)):
        with unattached_logging():
            module.validation_step(
                batch=[images[start:end], targets[start:end]], batch_idx=start
            )

    torch.testing.assert_close(
        actual=module.val_accuracy.compute(),  # ty: ignore[missing-argument]
        expected=torch.tensor(data=3.0 / 5.0, device=device),
    )
    with unattached_logging():
        module.training_step(batch=[images[3:], targets[3:]], batch_idx=0)
    with unattached_logging():
        module.test_step(batch=[images[:2], targets[:2]], batch_idx=0)
    torch.testing.assert_close(
        actual=module.train_accuracy.compute(),  # ty: ignore[missing-argument]
        expected=torch.tensor(data=0.0, device=device),
    )
    torch.testing.assert_close(
        actual=module.test_accuracy.compute(),  # ty: ignore[missing-argument]
        expected=torch.tensor(data=1.0, device=device),
    )
    torch.testing.assert_close(
        actual=module.val_accuracy.compute(),  # ty: ignore[missing-argument]
        expected=torch.tensor(data=3.0 / 5.0, device=device),
    )


def test_one_class_model_retains_supported_accuracy(
    device: torch.device,
) -> None:
    torch.manual_seed(seed=6)
    with device:
        model = ViT(
            image_size=4,
            patch_size=2,
            in_channels=3,
            num_classes=1,
            d_model=8,
            num_layers=1,
            num_heads=2,
            ffn_hidden_dim=16,
            dropout=0.0,
            attention_dropout=0.0,
            cls_init_std=0.02,
        )
        module = ClassificationModule(
            label_smoothing=0.0,
            alpha_start=None,
            alpha_end=None,
            model=model,
            lr=0.03,
            weight_decay=0.05,
            betas=(0.9, 0.999),
            eps=1e-8,
            warmup_epochs=1,
            min_lr=0.003,
        )
    images = torch.randn(size=(2, 3, 4, 4), device=device)
    targets = torch.zeros(size=(2,), dtype=torch.int64, device=device)

    with unattached_logging():
        loss = module.validation_step(batch=[images, targets], batch_idx=0)

    torch.testing.assert_close(
        actual=loss, expected=torch.tensor(data=0.0, device=device)
    )
    torch.testing.assert_close(
        actual=module.val_accuracy.compute(),  # ty: ignore[missing-argument]
        expected=torch.tensor(data=1.0, device=device),
    )


def test_training_step_accepts_tuple_batch(
    module: ClassificationModule,
    device: torch.device,
) -> None:
    set_constant_logits(module=module, device=device)
    torch.manual_seed(seed=3)
    images = torch.randn(size=(3, 3, 4, 4), device=device)
    targets = torch.tensor(data=[0, 1, 2], device=device)
    with unattached_logging():
        actual = module.training_step(batch=(images, targets), batch_idx=0)

    assert actual.shape == ()
    torch.testing.assert_close(
        actual=actual,
        expected=torch.tensor(
            data=expected_loss(labels=[0, 1, 2]), device=device
        ),
    )


def test_training_loss_preserves_model_gradients(
    module: ClassificationModule, device: torch.device
) -> None:
    torch.manual_seed(seed=4)
    images = torch.randn(size=(3, 3, 4, 4), device=device)
    targets = torch.tensor(data=[0, 0, 2], device=device)
    probabilities = module(x=images).detach().softmax(dim=-1)
    probabilities[torch.arange(end=3, device=device), targets] -= 1.0
    expected_bias_gradient = probabilities.mean(dim=0)

    with unattached_logging():
        loss = module.training_step(batch=[images, targets], batch_idx=0)
    loss.backward()

    assert module.model.head.bias.grad is not None
    torch.testing.assert_close(
        actual=module.model.head.bias.grad,
        expected=expected_bias_gradient,
    )
    for parameter in module.parameters():
        assert parameter.grad is not None
        assert torch.isfinite(input=parameter.grad).all()
        assert parameter.grad.abs().sum() > 0


@pytest.mark.parametrize(argnames="stage", argvalues=["val", "test"])
def test_trainer_metrics_weight_examples_not_batches(
    module: ClassificationModule,
    device: torch.device,
    tmp_path: Path,
    stage: Literal["val", "test"],
) -> None:
    set_constant_logits(module=module, device=device)
    labels = [0, 0, 0, 1, 2]
    loader = make_loader(device=device, labels=labels)
    trainer = make_trainer(device=device, tmp_path=tmp_path)

    with loader_advisory(stage=stage):
        if stage == "val":
            results = trainer.validate(
                model=module, dataloaders=loader, verbose=False
            )
        else:
            results = trainer.test(
                model=module, dataloaders=loader, verbose=False
            )

    assert len(results) == 1
    assert set(results[0]) == {f"{stage}_loss", f"{stage}_accuracy"}
    torch.testing.assert_close(
        actual=torch.tensor(
            data=results[0][f"{stage}_accuracy"], device=device
        ),
        expected=torch.tensor(data=3.0 / 5.0, device=device),
    )
    torch.testing.assert_close(
        actual=torch.tensor(data=results[0][f"{stage}_loss"], device=device),
        expected=torch.tensor(
            data=expected_loss(labels=labels), device=device
        ),
    )


def test_repeated_validation_resets_and_test_is_separate(
    module: ClassificationModule,
    device: torch.device,
    tmp_path: Path,
) -> None:
    set_constant_logits(module=module, device=device)
    trainer = make_trainer(device=device, tmp_path=tmp_path)
    for labels in ([0, 0, 0, 1, 2], [1, 1, 1, 0, 2]):
        with loader_advisory(stage="val"):
            results = trainer.validate(
                model=module,
                dataloaders=make_loader(device=device, labels=labels),
                verbose=False,
            )
        torch.testing.assert_close(
            actual=torch.tensor(
                data=results[0]["val_accuracy"], device=device
            ),
            expected=torch.tensor(
                data=labels.count(0) / len(labels), device=device
            ),
        )
        torch.testing.assert_close(
            actual=torch.tensor(data=results[0]["val_loss"], device=device),
            expected=torch.tensor(
                data=expected_loss(labels=labels), device=device
            ),
        )

    with loader_advisory(stage="test"):
        results = trainer.test(
            model=module,
            dataloaders=make_loader(device=device, labels=[0, 0]),
            verbose=False,
        )
    assert set(results[0]) == {"test_loss", "test_accuracy"}
    assert results[0]["test_accuracy"] == 1.0


def test_routing_diagnostics_defer_logging_to_epoch_end(
    device: torch.device,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    module = make_balanced_loss_module(device=device, weight=0.0, lr=1e-30)
    logged_names: list[str] = []
    original_log = ClassificationModule.log

    def record_log(
        self: ClassificationModule,
        name: str,
        value: Tensor | MulticlassAccuracy,
        *,
        on_step: bool = False,
        on_epoch: bool = True,
        reduce_fx: str = "mean",
        batch_size: int | None = None,
    ) -> None:
        logged_names.append(name)
        original_log(
            self=self,
            name=name,
            value=value,
            on_step=on_step,
            on_epoch=on_epoch,
            reduce_fx=reduce_fx,
            batch_size=batch_size,
        )

    monkeypatch.setattr(
        target=ClassificationModule, name="log", value=record_log
    )
    trainer = make_trainer(device=device, tmp_path=tmp_path)
    loader = make_loader(device=device, labels=[0, 1, 2, 0, 1])

    with loader_advisory(stage="val"):
        trainer.validate(model=module, dataloaders=loader, verbose=False)

    routing_logs = [name for name in logged_names if "_moe_layer_" in name]
    # Regression: logging per batch invoked self.log on every validation step
    # instead of accumulating per stage/layer and logging once at epoch end.
    assert len(routing_logs) == 2 * (3 * 3 + 3)
    assert len(routing_logs) == len(set(routing_logs))
    assert "moe" not in " ".join(module.state_dict().keys())
