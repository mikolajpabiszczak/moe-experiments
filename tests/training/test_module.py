import math
import re
import warnings
from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path
from typing import Literal

import pytest
import torch
from lightning.fabric.utilities.warnings import PossibleUserWarning
from lightning.pytorch import Trainer
from torch import Tensor
from torch.utils.data import DataLoader, TensorDataset
from torchmetrics.classification import MulticlassAccuracy

from moe_experiments.models.vit import ViT
from moe_experiments.training.module import ClassificationModule


@pytest.fixture
def module(device: torch.device) -> ClassificationModule:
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
        )
        return ClassificationModule(model=model)


def set_constant_logits(
    *, module: ClassificationModule, device: torch.device
) -> None:
    with torch.no_grad():
        module.model.head.weight.zero_()
        module.model.head.bias.copy_(
            other=torch.tensor(data=[2.0, 0.0, -1.0], device=device)
        )


def expected_loss(*, labels: list[int]) -> float:
    log_partition = math.log(math.exp(2.0) + 1.0 + math.exp(-1.0))
    return log_partition - sum(
        [2.0, 0.0, -1.0][label] for label in labels
    ) / len(labels)


def assert_accuracy_reset(*, metric: MulticlassAccuracy) -> None:
    assert metric.update_count == 0
    for state in metric.metric_state.values():
        assert isinstance(state, Tensor)
        assert torch.count_nonzero(input=state) == 0


def make_loader(
    *, device: torch.device, labels: list[int]
) -> DataLoader[tuple[Tensor, ...]]:
    torch.manual_seed(seed=1)
    images = torch.randn(size=(len(labels), 3, 4, 4), device=device)
    targets = torch.tensor(data=labels, device=device)
    return DataLoader(
        dataset=TensorDataset(images, targets),
        batch_size=3,
        shuffle=False,
        num_workers=0,
    )


def make_trainer(*, device: torch.device, tmp_path: Path) -> Trainer:
    with warnings.catch_warnings(record=True) as caught:
        if device.type == "cpu":
            warnings.filterwarnings(
                action="always",
                message=r"GPU available but not used\.",
                category=PossibleUserWarning,
            )
        trainer = Trainer(
            accelerator="gpu" if device.type == "cuda" else device.type,
            devices=1,
            default_root_dir=tmp_path,
            logger=False,
            enable_checkpointing=False,
            enable_progress_bar=False,
            enable_model_summary=False,
        )
    for warning in caught:
        assert device.type == "cpu"
        assert issubclass(warning.category, PossibleUserWarning)
        assert str(warning.message).startswith("GPU available but not used.")
    return trainer


@contextmanager
def loader_advisory(*, stage: Literal["val", "test"]) -> Iterator[None]:
    message = f"The '{stage}_dataloader' does not have many workers"
    deprecation = (
        "`isinstance(treespec, LeafSpec)` is deprecated, use "
        "`isinstance(treespec, TreeSpec) and treespec.is_leaf()` instead."
    )
    with warnings.catch_warnings(record=True) as caught:
        warnings.filterwarnings(
            action="always", message=message, category=PossibleUserWarning
        )
        warnings.filterwarnings(
            action="always",
            message=re.escape(deprecation),
            category=FutureWarning,
            module=(
                r"(lightning\.pytorch\.utilities\._pytree"
                r"|torch\.utils\._pytree)$"
            ),
        )
        yield
    for warning in caught:
        if issubclass(warning.category, FutureWarning):
            assert str(warning.message) == deprecation
            assert warning.filename.endswith(
                (
                    "/lightning/pytorch/utilities/_pytree.py",
                    "/torch/utils/_pytree.py",
                )
            )
        else:
            assert issubclass(warning.category, PossibleUserWarning)
            assert str(warning.message).startswith(message)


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
        module = ClassificationModule(model=model)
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
