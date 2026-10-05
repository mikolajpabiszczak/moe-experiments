from functools import partial
from pathlib import Path
from typing import Literal, override

import torch
from jaxtyping import Float
from lightning.fabric.utilities.seed import pl_worker_init_function
from lightning.pytorch import LightningDataModule
from torch import Tensor
from torch.utils.data import DataLoader, Dataset, Subset
from torchvision.datasets import CIFAR100
from torchvision.transforms import v2

from moe_experiments.config.experiment import ExperimentConfig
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
        config: Validated experiment settings, including run/split seeds,
            native model dimensions and data-loader controls.
        root: Explicit root of the already prepared official dataset.
        split_path: Explicit persisted training/validation JSON path.
            Test-only setup does not read this file.

    Raises:
        ValueError: If model settings are incompatible with native CIFAR-100
            or dropping incomplete batches would leave no training batches.
    """

    def __init__(
        self, *, config: ExperimentConfig, root: Path, split_path: Path
    ) -> None:
        super().__init__()
        for field, actual, expected in (
            ("image_size", config.model.image_size, 32),
            ("in_channels", config.model.in_channels, 3),
            ("num_classes", config.model.num_classes, 100),
        ):
            if actual != expected:
                raise ValueError(
                    f"Native CIFAR-100 requires model.{field}={expected}, "
                    f"got {actual}"
                )
        if (
            config.data.train_drop_last
            and config.data.train_size < config.data.batch_size
        ):
            raise ValueError(
                "train_drop_last would leave zero training batches: "
                "train_size must be at least batch_size"
            )
        self.config = config
        self.root = root
        self.split_path = split_path
        self.train_dataset: Subset[_Sample] | None = None
        self.val_dataset: Subset[_Sample] | None = None
        self.test_dataset: Dataset[_Sample] | None = None
        self._split: DataSplit | None = None
        self._generators: dict[str, torch.Generator] = {
            stage: torch.Generator().manual_seed(config.seed)
            for stage in ("train", "val", "test")
        }

    @override
    def prepare_data(self) -> None:
        """Verify prepared data without downloading or loading images.

        Raises:
            OSError: If dataset files cannot be read.
            RuntimeError: If training, test or metadata files are invalid.
        """
        verify_cifar100(root=self.root)

    def _load_split(self) -> DataSplit:
        if self._split is None:
            split = load_split(path=self.split_path)
            for field, actual, expected in (
                ("split_seed", split.split_seed, self.config.data.split_seed),
                (
                    "train_size",
                    len(split.train_indices),
                    self.config.data.train_size,
                ),
                (
                    "val_size",
                    len(split.val_indices),
                    self.config.data.val_size,
                ),
            ):
                if actual != expected:
                    raise ValueError(
                        f"Persisted {field}={actual} does not match "
                        f"configured {field}={expected}"
                    )
            self._split = split
        return self._split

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
                is invalid or the split does not match configuration.
            RuntimeError: If torchvision finds missing/corrupt dataset files.
        """
        if stage not in ("fit", "validate", "test"):
            raise ValueError(f"Unsupported data setup stage: {stage!r}")
        if stage == "test":
            if self.test_dataset is None:
                self.test_dataset = self._load_dataset(
                    train=False,
                    transform=build_eval_transform(data=self.config.data),
                )
            return
        split = self._load_split()
        if stage == "fit" and self.train_dataset is None:
            self.train_dataset = Subset(
                dataset=self._load_dataset(
                    train=True,
                    transform=build_train_transform(
                        image_size=self.config.model.image_size,
                        data=self.config.data,
                    ),
                ),
                indices=split.train_indices,
            )
        if self.val_dataset is None:
            self.val_dataset = Subset(
                dataset=self._load_dataset(
                    train=True,
                    transform=build_eval_transform(data=self.config.data),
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
            batch_size=self.config.data.batch_size,
            shuffle=stage == "train",
            num_workers=self.config.data.num_workers,
            pin_memory=self.config.data.pin_memory,
            drop_last=stage == "train" and self.config.data.train_drop_last,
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
