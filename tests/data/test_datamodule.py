import json
import shutil
from collections.abc import Callable, Sized
from copy import deepcopy
from dataclasses import dataclass
from pathlib import Path

import pytest
import torch
from torch.utils.data import Subset
from torchvision.datasets import FakeData
from torchvision.transforms import v2

from moe_experiments.config.data import DataConfig
from moe_experiments.config.model import ModelConfig
from moe_experiments.data import datamodule
from moe_experiments.data.datamodule import CIFAR100DataModule
from moe_experiments.data.transforms import (
    build_eval_transform,
    build_train_transform,
)
from tests.data.conftest import CifarArchive


@dataclass
class DatasetBoundary:
    calls: list[bool]
    sizes: dict[bool, int]


@pytest.fixture
def dataset_boundary(monkeypatch: pytest.MonkeyPatch) -> DatasetBoundary:
    boundary = DatasetBoundary(calls=[], sizes={True: 50000, False: 10000})

    def construct(
        *,
        root: Path,
        train: bool,
        transform: v2.Compose,
        download: bool,
    ) -> FakeData:
        assert not download
        boundary.calls.append(train)
        return FakeData(
            size=boundary.sizes[train],
            image_size=(3, 32, 32),
            num_classes=100,
            transform=transform,
            random_offset=0 if train else 50000,
        )

    monkeypatch.setattr(target=datamodule, name="CIFAR100", value=construct)
    return boundary


@pytest.fixture
def make_module(
    tmp_path: Path, dataset_boundary: DatasetBoundary
) -> Callable[..., CIFAR100DataModule]:
    def build(
        *,
        data: DataConfig | None = None,
        seed: int = 7,
        root: Path | None = None,
    ) -> CIFAR100DataModule:
        if data is None:
            data = DataConfig(
                batch_size=4, crop_padding=0, horizontal_flip_prob=0.0
            )
        split = tmp_path / "split.json"
        split.write_text(
            data=json.dumps(
                obj={
                    "split_seed": data.split_seed,
                    "train_indices": list(range(data.train_size)),
                    "val_indices": list(range(data.train_size, 50000)),
                }
            ),
            encoding="utf-8",
        )
        return CIFAR100DataModule(
            root=root if root is not None else tmp_path / "dataset",
            split_path=split,
            seed=seed,
            image_size=32,
            in_channels=3,
            num_classes=100,
            dataset=data.dataset,
            train_size=data.train_size,
            val_size=data.val_size,
            split_seed=data.split_seed,
            crop_padding=data.crop_padding,
            horizontal_flip_prob=data.horizontal_flip_prob,
            autoaugment=data.autoaugment,
            batch_size=data.batch_size,
            num_workers=data.num_workers,
            pin_memory=data.pin_memory,
            train_drop_last=data.train_drop_last,
        )

    return build


def test_fit_uses_persisted_partition_without_loading_test_data(
    make_module: Callable[..., CIFAR100DataModule],
    dataset_boundary: DatasetBoundary,
) -> None:
    module = make_module()
    with pytest.raises(expected_exception=RuntimeError, match="setup"):
        module.train_dataloader()
    with pytest.raises(expected_exception=RuntimeError, match="setup"):
        module.val_dataloader()
    module.setup(stage="fit")
    train = module.train_dataloader()
    validation = module.val_dataloader()

    assert isinstance(train.dataset, Subset)
    assert isinstance(validation.dataset, Subset)
    assert list(train.dataset.indices) == list(range(45000))
    assert list(validation.dataset.indices) == list(range(45000, 50000))
    assert train.dataset.dataset is not validation.dataset.dataset
    assert dataset_boundary.calls == [True, True]
    images, labels = next(iter(train))
    assert images.shape == (4, 3, 32, 32)
    assert images.dtype == torch.float32
    assert labels.shape == (4,)
    assert labels.dtype == torch.int64
    images, labels = next(iter(validation))
    reference = FakeData(size=50000, image_size=(3, 32, 32), num_classes=100)
    samples = [reference[index] for index in range(45000, 45004)]
    expected_labels = torch.tensor(
        data=[label for _, label in samples], dtype=torch.int64
    )
    transform = build_eval_transform(dataset="cifar100")
    expected_images = torch.stack(
        tensors=[transform(image) for image, _ in samples]
    )
    assert images.shape == (4, 3, 32, 32)
    assert images.dtype == torch.float32
    torch.testing.assert_close(actual=labels, expected=expected_labels)
    torch.testing.assert_close(actual=images, expected=expected_images)
    with pytest.raises(expected_exception=RuntimeError, match="test"):
        module.test_dataloader()


@pytest.mark.parametrize("stage", ["fit", "validate", "test"])
def test_explicit_none_split_is_only_valid_for_test_setup(
    tmp_path: Path, dataset_boundary: DatasetBoundary, stage: str
) -> None:
    module = CIFAR100DataModule(
        root=tmp_path / "dataset",
        split_path=None,
        seed=7,
        image_size=32,
        in_channels=3,
        num_classes=100,
        dataset="cifar100",
        train_size=45000,
        val_size=5000,
        split_seed=42,
        crop_padding=0,
        horizontal_flip_prob=0.0,
        autoaugment=False,
        batch_size=4,
        num_workers=0,
        pin_memory=False,
        train_drop_last=True,
    )
    if stage == "test":
        module.setup(stage=stage)
        dataset = module.test_dataloader().dataset
        assert isinstance(dataset, Sized)
        assert len(dataset) == 10000
        assert dataset_boundary.calls == [False]
    else:
        with pytest.raises(expected_exception=ValueError, match="split path"):
            module.setup(stage=stage)
        assert not dataset_boundary.calls


def test_validate_stage_is_isolated_and_setup_is_idempotent(
    make_module: Callable[..., CIFAR100DataModule],
    dataset_boundary: DatasetBoundary,
) -> None:
    module = make_module()
    module.setup(stage="validate")
    original = module.val_dataloader().dataset
    module.setup(stage="validate")
    assert module.val_dataloader().dataset is original
    assert dataset_boundary.calls == [True]
    with pytest.raises(expected_exception=RuntimeError, match="fit"):
        module.train_dataloader()
    module.setup(stage="fit")
    module.setup(stage="fit")
    assert module.val_dataloader().dataset is original
    assert dataset_boundary.calls == [True, True]


def test_test_stage_needs_no_split_and_preserves_official_order(
    tmp_path: Path, dataset_boundary: DatasetBoundary
) -> None:
    module = CIFAR100DataModule(
        root=tmp_path / "dataset",
        split_path=tmp_path / "absent.json",
        seed=1,
        image_size=32,
        in_channels=3,
        num_classes=100,
        dataset="cifar100",
        train_size=45000,
        val_size=5000,
        split_seed=42,
        crop_padding=4,
        horizontal_flip_prob=0.5,
        autoaugment=False,
        batch_size=3,
        num_workers=0,
        pin_memory=False,
        train_drop_last=True,
    )
    with pytest.raises(expected_exception=RuntimeError, match="setup"):
        module.test_dataloader()
    module.setup(stage="test")
    loader = module.test_dataloader()
    images, labels = next(iter(loader))
    assert isinstance(loader.dataset, Sized)
    assert len(loader.dataset) == 10000
    assert len(loader) == 3334
    assert not loader.drop_last
    assert images.shape == (3, 3, 32, 32)
    reference = FakeData(
        size=10000,
        image_size=(3, 32, 32),
        num_classes=100,
        random_offset=50000,
    )
    expected = torch.tensor(
        data=[reference[index][1] for index in range(3)],
        dtype=torch.int64,
    )
    torch.testing.assert_close(actual=labels, expected=expected)
    module.setup(stage="test")
    assert dataset_boundary.calls == [False]
    with pytest.raises(expected_exception=RuntimeError, match=r"validate|fit"):
        module.val_dataloader()


def test_unsupported_stage_fails_before_dataset_loading(
    make_module: Callable[..., CIFAR100DataModule],
    dataset_boundary: DatasetBoundary,
) -> None:
    with pytest.raises(expected_exception=ValueError, match="stage"):
        make_module().setup(stage="predict")
    assert not dataset_boundary.calls


@pytest.mark.parametrize(
    argnames=("train_size", "val_size"),
    argvalues=[(45000, 4999), (44999, 5001)],
)
def test_split_size_mismatch_or_invalid_partition_fails(
    make_module: Callable[..., CIFAR100DataModule],
    tmp_path: Path,
    dataset_boundary: DatasetBoundary,
    train_size: int,
    val_size: int,
) -> None:
    module = make_module()
    (tmp_path / "split.json").write_text(
        data=json.dumps(
            obj={
                "split_seed": 42,
                "train_indices": list(range(train_size)),
                "val_indices": list(range(train_size, train_size + val_size)),
            }
        ),
        encoding="utf-8",
    )
    with pytest.raises(
        expected_exception=ValueError, match=r"train_size|val_size|indices"
    ):
        module.setup(stage="fit")
    assert not dataset_boundary.calls


def test_split_seed_mismatch_fails_before_loading(
    make_module: Callable[..., CIFAR100DataModule],
    tmp_path: Path,
    dataset_boundary: DatasetBoundary,
) -> None:
    module = make_module()
    path = tmp_path / "split.json"
    values = json.loads(s=path.read_text(encoding="utf-8"))
    values["split_seed"] = 43
    path.write_text(data=json.dumps(obj=values), encoding="utf-8")
    with pytest.raises(expected_exception=ValueError, match="split_seed"):
        module.setup(stage="fit")
    assert not dataset_boundary.calls


def test_missing_split_propagates(
    make_module: Callable[..., CIFAR100DataModule], tmp_path: Path
) -> None:
    module = make_module()
    (tmp_path / "split.json").unlink()
    with pytest.raises(expected_exception=FileNotFoundError):
        module.setup(stage="fit")


@pytest.mark.parametrize(
    argnames=("stage", "training", "size"),
    argvalues=[("fit", True, 4), ("test", False, 2)],
)
def test_wrong_dataset_cardinality_is_rejected(
    make_module: Callable[..., CIFAR100DataModule],
    dataset_boundary: DatasetBoundary,
    stage: str,
    training: bool,
    size: int,
) -> None:
    dataset_boundary.sizes[training] = size
    with pytest.raises(
        expected_exception=ValueError, match=r"examples|length"
    ):
        make_module().setup(stage=stage)


@pytest.mark.parametrize(argnames="drop_last", argvalues=[False, True])
def test_training_tail_policy(
    make_module: Callable[..., CIFAR100DataModule], drop_last: bool
) -> None:
    data = DataConfig(
        train_size=4,
        val_size=49996,
        batch_size=3,
        train_drop_last=drop_last,
        crop_padding=0,
        horizontal_flip_prob=0.0,
    )
    module = make_module(data=data)
    module.setup(stage="fit")
    batches = list(module.train_dataloader())
    assert [images.shape[0] for images, _ in batches] == (
        [3] if drop_last else [3, 1]
    )


def test_validation_never_drops_its_tail(
    make_module: Callable[..., CIFAR100DataModule],
) -> None:
    data = DataConfig(train_size=49998, val_size=2, batch_size=3)
    module = make_module(data=data)
    module.setup(stage="validate")
    batches = list(module.val_dataloader())
    assert len(batches) == 1
    images, labels = batches[0]
    assert images.shape == (2, 3, 32, 32)
    assert labels.shape == (2,)


def test_training_shuffle_is_reproducible_and_uses_separate_generator(
    make_module: Callable[..., CIFAR100DataModule],
) -> None:
    first = make_module(seed=7)
    second = make_module(seed=7)
    different = make_module(seed=8)
    for module in (first, second, different):
        module.setup(stage="fit")
    next(iter(first.val_dataloader()))
    order = list(first.train_dataloader().sampler)
    assert set(order) == set(range(45000))
    assert order != list(range(45000))
    assert list(second.train_dataloader().sampler) == order
    assert list(different.train_dataloader().sampler) != order


@pytest.mark.parametrize(argnames="num_workers", argvalues=[0, 1])
@pytest.mark.parametrize(argnames="autoaugment", argvalues=[False, True])
def test_seed_67_replays_augmented_batches_across_epochs(
    make_module: Callable[..., CIFAR100DataModule],
    num_workers: int,
    autoaugment: bool,
) -> None:
    data = DataConfig(
        train_size=4,
        val_size=49996,
        batch_size=2,
        num_workers=num_workers,
        autoaugment=autoaugment,
    )
    replays: list[list[list[tuple[torch.Tensor, torch.Tensor]]]] = []
    for _ in range(2):
        torch.manual_seed(seed=67)
        module = make_module(data=data, seed=67)
        module.setup(stage="fit")
        replays.append(
            [
                [
                    (images, labels)
                    for images, labels in module.train_dataloader()
                ]
                for _ in range(2)
            ]
        )
    for first_epoch, second_epoch in zip(replays[0], replays[1], strict=True):
        assert len(first_epoch) == len(second_epoch) == 2
        for first_batch, second_batch in zip(
            first_epoch, second_epoch, strict=True
        ):
            for actual, expected in zip(
                first_batch, second_batch, strict=True
            ):
                torch.testing.assert_close(
                    actual=actual, expected=expected, rtol=0.0, atol=0.0
                )
    assert not torch.equal(
        input=replays[0][0][0][0], other=replays[0][1][0][0]
    )


@pytest.mark.parametrize(argnames="num_workers", argvalues=[0, 1])
def test_loader_state_restores_next_augmented_batches(
    make_module: Callable[..., CIFAR100DataModule], num_workers: int
) -> None:
    # Regression: reseeding loses the loader generators' advancing epoch state.
    data = DataConfig(
        train_size=6,
        val_size=49994,
        batch_size=2,
        num_workers=num_workers,
        autoaugment=True,
    )
    torch.manual_seed(seed=67)
    reference = make_module(data=data, seed=67)
    reference.setup(stage="fit")
    reference.setup(stage="test")
    for loader in (
        reference.train_dataloader(),
        reference.val_dataloader(),
        reference.test_dataloader(),
    ):
        next(iter(loader))

    saved = deepcopy(x=reference.state_dict())
    assert saved, "Loader generator states must be saved"
    restored = make_module(data=data, seed=8)
    restored.setup(stage="fit")
    restored.setup(stage="test")
    restored.load_state_dict(state_dict=saved)
    for expected_loader, actual_loader in zip(
        (
            reference.train_dataloader(),
            reference.val_dataloader(),
            reference.test_dataloader(),
        ),
        (
            restored.train_dataloader(),
            restored.val_dataloader(),
            restored.test_dataloader(),
        ),
        strict=True,
    ):
        assert expected_loader.generator is not None
        assert actual_loader.generator is not None
        torch.testing.assert_close(
            actual=actual_loader.generator.get_state(),
            expected=expected_loader.generator.get_state(),
            rtol=0.0,
            atol=0.0,
        )

    global_state = torch.get_rng_state()
    expected_batches = list(reference.train_dataloader())
    torch.set_rng_state(new_state=global_state)
    actual_batches = list(restored.train_dataloader())
    assert len(actual_batches) == len(expected_batches)
    for actual, expected in zip(actual_batches, expected_batches, strict=True):
        for actual_tensor, expected_tensor in zip(
            actual, expected, strict=True
        ):
            torch.testing.assert_close(
                actual=actual_tensor,
                expected=expected_tensor,
                rtol=0.0,
                atol=0.0,
            )


def test_autoaugment_changes_training_but_not_validation_or_test(
    make_module: Callable[..., CIFAR100DataModule],
) -> None:
    outputs: dict[bool, list[torch.Tensor]] = {}
    for enabled in (False, True):
        module = make_module(
            data=DataConfig(
                train_size=4,
                val_size=49996,
                batch_size=2,
                crop_padding=0,
                horizontal_flip_prob=0.0,
                autoaugment=enabled,
            )
        )
        module.setup(stage="fit")
        module.setup(stage="test")
        assert module.train_dataset is not None
        assert module.val_dataset is not None
        assert module.test_dataset is not None
        torch.manual_seed(seed=17)
        outputs[enabled] = [
            module.train_dataset[0][0],
            module.val_dataset[0][0],
            module.test_dataset[0][0],
        ]
    raw = FakeData(size=50000, image_size=(3, 32, 32), num_classes=100)[0][0]
    transform = build_train_transform(
        image_size=32,
        dataset="cifar100",
        crop_padding=0,
        horizontal_flip_prob=0.0,
        autoaugment=True,
    )
    torch.manual_seed(seed=17)
    expected = transform(raw)
    torch.testing.assert_close(actual=outputs[True][0], expected=expected)
    for stage in (1, 2):
        torch.testing.assert_close(
            actual=outputs[True][stage], expected=outputs[False][stage]
        )


def test_persisted_split_reuses_single_loaded_snapshot(
    make_module: Callable[..., CIFAR100DataModule],
) -> None:
    module = make_module(
        data=DataConfig(
            train_size=4,
            val_size=49996,
            batch_size=2,
            crop_padding=0,
            horizontal_flip_prob=0.0,
        )
    )
    module.setup(stage="fit")
    assert module.split_path is not None
    module.split_path.unlink()
    snapshot = module.persisted_split
    assert len(snapshot.train_indices) == 4
    assert len(snapshot.val_indices) == 49996


def test_configured_loader_controls_are_used(
    make_module: Callable[..., CIFAR100DataModule],
) -> None:
    module = make_module(data=DataConfig(pin_memory=True, num_workers=1))
    module.setup(stage="fit")
    module.setup(stage="test")
    for loader in (
        module.train_dataloader(),
        module.val_dataloader(),
        module.test_dataloader(),
    ):
        assert loader.pin_memory
        assert loader.num_workers == 1
        assert not loader.persistent_workers


@pytest.mark.parametrize(
    argnames=("field", "value"),
    argvalues=[("image_size", 16), ("in_channels", 1), ("num_classes", 10)],
)
def test_incompatible_model_settings_are_rejected(
    tmp_path: Path, field: str, value: int
) -> None:
    model = ModelConfig.model_validate(obj={field: value})
    with pytest.raises(expected_exception=ValueError, match=field):
        CIFAR100DataModule(
            root=tmp_path / "dataset",
            split_path=tmp_path / "split.json",
            seed=1,
            image_size=model.image_size,
            in_channels=model.in_channels,
            num_classes=model.num_classes,
            dataset="cifar100",
            train_size=45000,
            val_size=5000,
            split_seed=42,
            crop_padding=4,
            horizontal_flip_prob=0.5,
            autoaugment=False,
            batch_size=128,
            num_workers=0,
            pin_memory=False,
            train_drop_last=True,
        )


def test_empty_training_loader_is_rejected(
    make_module: Callable[..., CIFAR100DataModule],
) -> None:
    with pytest.raises(expected_exception=ValueError, match="batch"):
        make_module(
            data=DataConfig(train_size=1, val_size=49999, batch_size=2)
        )


def test_prepare_data_only_verifies_existing_files(
    make_module: Callable[..., CIFAR100DataModule],
    cifar_archive: CifarArchive,
    dataset_boundary: DatasetBoundary,
) -> None:
    shutil.copytree(
        src=cifar_archive.source / "cifar-100-python",
        dst=cifar_archive.root / "cifar-100-python",
    )
    requests = list(cifar_archive.requests)
    module = make_module(root=cifar_archive.root)
    module.prepare_data()
    assert cifar_archive.requests == requests
    assert not dataset_boundary.calls
    (cifar_archive.root / "cifar-100-python" / "meta").write_bytes(
        data=b"corrupt"
    )
    with pytest.raises(expected_exception=RuntimeError, match="meta"):
        module.prepare_data()
    assert cifar_archive.requests == requests
