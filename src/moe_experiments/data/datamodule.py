from functools import partial
from pathlib import Path
from typing import Any, Literal, override

import torch
from jaxtyping import Float
from lightning.fabric.utilities.seed import pl_worker_init_function
from lightning.pytorch import LightningDataModule
from torch import Tensor
from torch.utils.data import DataLoader, Dataset, Subset
from torchvision.datasets import CIFAR100
from torchvision.transforms import v2

from moe_experiments.data.download import verify_cifar100
from moe_experiments.data.split import DataSplit, load_split
from moe_experiments.data.transforms import (
    build_eval_transform,
    build_train_transform,
)

type _Sample = tuple[Float[Tensor, "3 32 32"], int]


class CIFAR100DataModule(LightningDataModule):
    """Load native CIFAR-100 splits with explicit stage and loader policies.

    Args:
        root: Explicit root of the already prepared official dataset.
        split_path: Explicit persisted training/validation JSON path.
            Test-only setup does not read this file and accepts None.
        seed: Run seed in `[0, 4294967295]` for independent loader generators.
        image_size: Model image size; must be 32 for native CIFAR-100.
        in_channels: Model channel count; must be 3.
        num_classes: Model class count; must be 100.
        dataset: Dataset identifier selecting fixed normalization statistics.
        train_size: Expected positive training partition size.
        val_size: Expected positive validation size; sizes total 50000.
        split_seed: Expected fixed partition seed, independent of run seed.
        crop_padding: Nonnegative constant-zero training crop padding.
        horizontal_flip_prob: Finite training flip probability in `[0, 1]`.
        autoaugment: Enable fixed CIFAR10 AutoAugment for training only.
        batch_size: Positive number of examples per loader batch.
        num_workers: Nonnegative number of loader worker processes.
        pin_memory: Whether loaders request pinned host memory.
        train_drop_last: Whether training discards its incomplete final batch.

    Raises:
        ValueError: If model settings are incompatible with native CIFAR-100
            or dropping incomplete batches would leave no training batches.
    """

    def __init__(
        self,
        *,
        root: Path,
        split_path: Path | None,
        seed: int,
        image_size: int,
        in_channels: int,
        num_classes: int,
        dataset: Literal["cifar100"],
        train_size: int,
        val_size: int,
        split_seed: int,
        crop_padding: int,
        horizontal_flip_prob: float,
        autoaugment: bool,
        batch_size: int,
        num_workers: int,
        pin_memory: bool,
        train_drop_last: bool,
    ) -> None:
        super().__init__()
        for field, actual, expected in (
            ("image_size", image_size, 32),
            ("in_channels", in_channels, 3),
            ("num_classes", num_classes, 100),
        ):
            if actual != expected:
                raise ValueError(
                    f"Native CIFAR-100 requires {field}={expected}, "
                    f"got {actual}"
                )
        if train_drop_last and train_size < batch_size:
            raise ValueError(
                "train_drop_last would leave zero training batches: "
                "train_size must be at least batch_size"
            )
        self.root = root
        self.split_path = split_path
        self.image_size = image_size
        self.dataset = dataset
        self.train_size = train_size
        self.val_size = val_size
        self.split_seed = split_seed
        self.crop_padding = crop_padding
        self.horizontal_flip_prob = horizontal_flip_prob
        self.autoaugment = autoaugment
        self.batch_size = batch_size
        self.num_workers = num_workers
        self.pin_memory = pin_memory
        self.train_drop_last = train_drop_last
        self.train_dataset: Subset[_Sample] | None = None
        self.val_dataset: Subset[_Sample] | None = None
        self.test_dataset: Dataset[_Sample] | None = None
        self._split: DataSplit | None = None
        self._generators: dict[str, torch.Generator] = {
            stage: torch.Generator().manual_seed(seed)
            for stage in ("train", "val", "test")
        }

    @override
    def state_dict(self) -> dict[str, Any]:
        """Capture the independent loader generators for a checkpoint.

        Returns:
            Generator state tensors keyed by training, validation and test.
        """
        return {
            "generators": {
                stage: generator.get_state()
                for stage, generator in self._generators.items()
            }
        }

    @override
    def load_state_dict(self, state_dict: dict[str, Any]) -> None:
        """Restore the generator objects already shared with the loaders.

        Args:
            state_dict: DataModule state captured by `state_dict`.

        Raises:
            KeyError: If a generator state is missing.
            RuntimeError: If PyTorch rejects a generator state.
        """
        states = state_dict["generators"]
        for stage, generator in self._generators.items():
            generator.set_state(states[stage])

    @override
    def prepare_data(self) -> None:
        """Verify prepared data without downloading or loading images.

        Raises:
            OSError: If dataset files cannot be read.
            RuntimeError: If training, test or metadata files are invalid.
        """
        verify_cifar100(root=self.root)

    def _load_split(self) -> DataSplit:
        if self.split_path is None:
            raise ValueError("Fit/validate requires an explicit split path")
        if self._split is None:
            split = load_split(path=self.split_path)
            for field, actual, expected in (
                ("split_seed", split.split_seed, self.split_seed),
                (
                    "train_size",
                    len(split.train_indices),
                    self.train_size,
                ),
                (
                    "val_size",
                    len(split.val_indices),
                    self.val_size,
                ),
            ):
                if actual != expected:
                    raise ValueError(
                        f"Persisted {field}={actual} does not match "
                        f"configured {field}={expected}"
                    )
            self._split = split
        return self._split

    @property
    def persisted_split(self) -> DataSplit:
        """Return the validated train/validation split, loading once if needed.

        Returns:
            Validated train and validation indices with their split seed.

        Raises:
            ValueError: If no split path was configured or the split does not
                match the configured seed and partition sizes.
            OSError: If the split file cannot be read.
        """
        return self._load_split()

    def _load_dataset(
        self, *, train: bool, transform: v2.Compose
    ) -> Dataset[_Sample]:
        dataset = CIFAR100(
            root=self.root, train=train, transform=transform, download=False
        )
        expected = 50000 if train else 10000
        if len(dataset) != expected:
            raise ValueError(
                f"CIFAR-100 {'training' if train else 'test'} dataset "
                f"must contain {expected} examples, got {len(dataset)}"
            )
        return dataset

    @override
    def setup(self, stage: str) -> None:
        """Prepare only the datasets required by an explicit Lightning stage.

        Args:
            stage: `fit`, `validate` or `test`. Repeated setup reuses the
                module's loaded split and prepared datasets.

        Raises:
            OSError: If dataset/split files cannot be accessed.
            UnicodeDecodeError: If the split is not valid UTF-8.
            ValueError: If the stage, dataset cardinality or persisted split
                is invalid or the split does not match supplied settings.
            RuntimeError: If torchvision finds missing/corrupt dataset files.
        """
        if stage not in ("fit", "validate", "test"):
            raise ValueError(f"Unsupported data setup stage: {stage!r}")
        if stage == "test":
            if self.test_dataset is None:
                self.test_dataset = self._load_dataset(
                    train=False,
                    transform=build_eval_transform(dataset=self.dataset),
                )
            return
        split = self._load_split()
        if stage == "fit" and self.train_dataset is None:
            self.train_dataset = Subset(
                dataset=self._load_dataset(
                    train=True,
                    transform=build_train_transform(
                        image_size=self.image_size,
                        dataset=self.dataset,
                        crop_padding=self.crop_padding,
                        horizontal_flip_prob=self.horizontal_flip_prob,
                        autoaugment=self.autoaugment,
                    ),
                ),
                indices=split.train_indices,
            )
        if self.val_dataset is None:
            self.val_dataset = Subset(
                dataset=self._load_dataset(
                    train=True,
                    transform=build_eval_transform(dataset=self.dataset),
                ),
                indices=split.val_indices,
            )

    def _loader(
        self,
        *,
        dataset: Dataset[_Sample],
        stage: Literal["train", "val", "test"],
    ) -> DataLoader[_Sample]:
        return DataLoader(
            dataset=dataset,
            batch_size=self.batch_size,
            shuffle=stage == "train",
            num_workers=self.num_workers,
            pin_memory=self.pin_memory,
            drop_last=stage == "train" and self.train_drop_last,
            generator=self._generators[stage],
            worker_init_fn=partial(pl_worker_init_function, rank=0),
            persistent_workers=False,
        )

    @override
    def train_dataloader(self) -> DataLoader[_Sample]:
        """Return shuffled training batches using the configured tail policy.

        Returns:
            A loader collating float32 images `(B, 3, 32, 32)` and int64
            labels `(B,)`, with a run-seeded generator preserved across calls.

        Raises:
            RuntimeError: If `setup("fit")` has not prepared training data.
        """
        if self.train_dataset is None:
            raise RuntimeError(
                'Call setup(stage="fit") before train_dataloader'
            )
        return self._loader(dataset=self.train_dataset, stage="train")

    @override
    def val_dataloader(self) -> DataLoader[_Sample]:
        """Return ordered validation batches without dropping examples.

        Returns:
            A loader collating float32 images `(B, 3, 32, 32)` and int64
            labels `(B,)` in persisted validation-index order.

        Raises:
            RuntimeError: If fit/validation setup has not prepared data.
        """
        if self.val_dataset is None:
            raise RuntimeError(
                'Call setup(stage="fit") or setup(stage="validate") '
                "before val_dataloader"
            )
        return self._loader(dataset=self.val_dataset, stage="val")

    @override
    def test_dataloader(self) -> DataLoader[_Sample]:
        """Return ordered official-test batches without dropping examples.

        Returns:
            A loader collating float32 images `(B, 3, 32, 32)` and int64
            labels `(B,)` in the original official-test order.

        Raises:
            RuntimeError: If explicit test setup has not prepared data.
        """
        if self.test_dataset is None:
            raise RuntimeError(
                'Call setup(stage="test") before test_dataloader'
            )
        return self._loader(dataset=self.test_dataset, stage="test")
