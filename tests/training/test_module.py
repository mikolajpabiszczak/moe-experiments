import math
from pathlib import Path
from typing import Literal

import pytest
import torch
from torchmetrics.classification import MulticlassAccuracy

from moe_experiments.models.moe import MoEFFN
from moe_experiments.models.transformer_block import TransformerBlock
from moe_experiments.models.vit import ViT
from moe_experiments.training.module import ClassificationModule
from tests.models.test_vit import make_small_moe_vit
from tests.training.conftest import (
    assert_accuracy_reset,
    loader_advisory,
    make_loader,
    make_trainer,
    set_constant_logits,
)


def expected_loss(*, labels: list[int]) -> float:
    log_partition = math.log(math.exp(2.0) + 1.0 + math.exp(-1.0))
    return log_partition - sum(
        [2.0, 0.0, -1.0][label] for label in labels
    ) / len(labels)


@pytest.mark.parametrize(argnames="stage", argvalues=["train", "val", "test"])
@pytest.mark.parametrize(argnames="epsilon", argvalues=[0.0, 0.1, 1.0])
def test_dense_smoothing_stage_loss_accuracy_and_gradient(
    module: ClassificationModule,
    device: torch.device,
    stage: str,
    epsilon: float,
) -> None:
    smoothed = ClassificationModule(
        model=module.model,
        lr=0.03,
        weight_decay=0.05,
        betas=(0.9, 0.999),
        eps=1e-8,
        warmup_epochs=1,
        min_lr=0.003,
        label_smoothing=epsilon,
    ).to(device=device)
    assert smoothed.state_dict().keys() == module.state_dict().keys()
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
    with pytest.warns(
        expected_warning=UserWarning, match="self.trainer.*not registered"
    ):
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
    assert metric.update_count == 1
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
            model=model,
            lr=lr,
            weight_decay=0.05,
            betas=(0.9, 0.999),
            eps=1e-8,
            warmup_epochs=0,
            min_lr=0.003,
            aux_loss_weight=weight,
        )


@pytest.mark.parametrize(argnames="weight", argvalues=[0.0, 0.01, 0.2])
@pytest.mark.parametrize(argnames="epsilon", argvalues=[0.0, 0.1, 1.0])
@pytest.mark.parametrize(argnames="stage", argvalues=["train", "val", "test"])
def test_auxiliary_objective_and_stage_separation(
    device: torch.device,
    weight: float,
    stage: str,
    epsilon: float,
) -> None:
    torch.manual_seed(seed=0)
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
    ordinary_calls: list[int] = []

    def observe(
        model: torch.nn.Module, inputs: tuple[object, ...], output: object
    ) -> None:
        ordinary_calls.append(id(model))

    handle = module.model.register_forward_hook(hook=observe)
    try:
        with pytest.warns(
            expected_warning=UserWarning,
            match="self.trainer.*not registered",
        ):
            actual = step(batch=[images, targets], batch_idx=0)
    finally:
        handle.remove()

    assert len(ordinary_calls) == 0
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


@pytest.mark.parametrize(argnames="epsilon", argvalues=[0.0, 0.1, 1.0])
def test_auxiliary_training_metrics_weight_examples(
    device: torch.device,
    tmp_path: Path,
    epsilon: float,
) -> None:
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


@pytest.mark.parametrize(argnames="weight", argvalues=[0.0, 0.2])
@pytest.mark.parametrize(argnames="stage", argvalues=["train", "val", "test"])
def test_routing_diagnostics_execute_each_router_and_expert_once(
    device: torch.device,
    weight: float,
    stage: str,
) -> None:
    torch.manual_seed(seed=3)
    module = make_balanced_loss_module(device=device, weight=weight)
    images = torch.randn(size=(2, 3, 4, 4), device=device)
    targets = torch.tensor(data=[0, 1], device=device)
    calls: list[int] = []

    def observe(
        model: torch.nn.Module, inputs: tuple[object, ...], output: object
    ) -> None:
        calls.append(id(model))

    watched: list[torch.nn.Module] = []
    for block, selected in zip(module.model.blocks, (0, 2), strict=True):
        assert isinstance(block, TransformerBlock)
        assert isinstance(block.ffn, MoEFFN)
        watched.extend((block.ffn.router, block.ffn.experts[selected]))
    handles = [model.register_forward_hook(hook=observe) for model in watched]
    step = {
        "train": module.training_step,
        "val": module.validation_step,
        "test": module.test_step,
    }[stage]
    try:
        with pytest.warns(
            expected_warning=UserWarning,
            match="self.trainer.*not registered",
        ):
            step(batch=[images, targets], batch_idx=0)
    finally:
        for handle in handles:
            handle.remove()
    assert sorted(calls) == sorted(id(model) for model in watched)


@pytest.mark.parametrize(argnames="batch_size", argvalues=[1, 3])
def test_forward_shape_and_model_delegation(
    module: ClassificationModule,
    device: torch.device,
    batch_size: int,
) -> None:
    torch.manual_seed(seed=2)
    images = torch.randn(size=(batch_size, 3, 4, 4), device=device)

    actual = module(x=images)
    expected = module.model(x=images)

    assert actual.shape == (batch_size, 3)
    torch.testing.assert_close(actual=actual, expected=expected)


def test_accuracy_objects_are_registered_and_independent(
    module: ClassificationModule,
) -> None:
    metrics = (
        module.train_accuracy,
        module.val_accuracy,
        module.test_accuracy,
    )
    assert len({id(metric) for metric in metrics}) == 3
    registered = dict(module.named_modules())
    for stage, metric in zip(("train", "val", "test"), metrics, strict=True):
        assert isinstance(metric, MulticlassAccuracy)
        assert registered[f"{stage}_accuracy"] is metric
        assert metric.average == "micro"
        assert metric.top_k == 1
        assert metric.device == next(module.model.parameters()).device
        assert_accuracy_reset(metric=metric)


def test_accuracy_aggregates_counts_and_isolates_stages(
    module: ClassificationModule, device: torch.device
) -> None:
    set_constant_logits(module=module, device=device)
    torch.manual_seed(seed=5)
    images = torch.randn(size=(5, 3, 4, 4), device=device)
    targets = torch.tensor(data=[0, 0, 0, 1, 2], device=device)
    for start, end in ((0, 3), (3, 5)):
        with pytest.warns(
            expected_warning=UserWarning,
            match="self.trainer.*not registered",
        ):
            module.validation_step(
                batch=[images[start:end], targets[start:end]], batch_idx=start
            )

    torch.testing.assert_close(
        actual=module.val_accuracy.compute(),  # ty: ignore[missing-argument]
        expected=torch.tensor(data=3.0 / 5.0, device=device),
    )
    assert module.val_accuracy.update_count == 2
    assert_accuracy_reset(metric=module.train_accuracy)
    assert_accuracy_reset(metric=module.test_accuracy)

    with pytest.warns(
        expected_warning=UserWarning,
        match="self.trainer.*not registered",
    ):
        module.training_step(batch=[images[3:], targets[3:]], batch_idx=0)
    with pytest.warns(
        expected_warning=UserWarning,
        match="self.trainer.*not registered",
    ):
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

    with pytest.warns(
        expected_warning=UserWarning,
        match="self.trainer.*not registered",
    ):
        loss = module.validation_step(batch=[images, targets], batch_idx=0)

    torch.testing.assert_close(
        actual=loss, expected=torch.tensor(data=0.0, device=device)
    )
    torch.testing.assert_close(
        actual=module.val_accuracy.compute(),  # ty: ignore[missing-argument]
        expected=torch.tensor(data=1.0, device=device),
    )


@pytest.mark.parametrize(
    argnames="step_name",
    argvalues=["training_step", "validation_step", "test_step"],
)
@pytest.mark.parametrize(argnames="as_tuple", argvalues=[False, True])
def test_step_returns_scalar_reference_loss(
    module: ClassificationModule,
    device: torch.device,
    step_name: str,
    as_tuple: bool,
) -> None:
    set_constant_logits(module=module, device=device)
    torch.manual_seed(seed=3)
    images = torch.randn(size=(3, 3, 4, 4), device=device)
    targets = torch.tensor(data=[0, 1, 2], device=device)
    batch = (images, targets) if as_tuple else [images, targets]

    with pytest.warns(
        expected_warning=UserWarning,
        match="self.trainer.*not registered",
    ):
        actual = getattr(module, step_name)(batch=batch, batch_idx=0)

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

    with pytest.warns(
        expected_warning=UserWarning,
        match="self.trainer.*not registered",
    ):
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
    assert_accuracy_reset(metric=module.train_accuracy)
    assert_accuracy_reset(metric=module.val_accuracy)
    assert_accuracy_reset(metric=module.test_accuracy)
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
        assert_accuracy_reset(metric=module.val_accuracy)
        assert_accuracy_reset(metric=module.train_accuracy)
        assert_accuracy_reset(metric=module.test_accuracy)

    with loader_advisory(stage="test"):
        results = trainer.test(
            model=module,
            dataloaders=make_loader(device=device, labels=[0, 0]),
            verbose=False,
        )
    assert set(results[0]) == {"test_loss", "test_accuracy"}
    assert results[0]["test_accuracy"] == 1.0
    assert_accuracy_reset(metric=module.test_accuracy)
    assert_accuracy_reset(metric=module.val_accuracy)
    assert_accuracy_reset(metric=module.train_accuracy)
