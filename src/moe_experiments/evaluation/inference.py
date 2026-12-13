"""Shared post-training inference preparation."""

from pathlib import Path

from moe_experiments.data.datamodule import CIFAR100DataModule
from moe_experiments.training.module import ClassificationModule
from moe_experiments.training.publication import PublishedTraining


def prepare_inference(
    *, published: PublishedTraining, root: Path
) -> tuple[ClassificationModule, CIFAR100DataModule]:
    """Prepare a saved training model and the official test data.

    Args:
        published: Verified training publication with config and checkpoint.
        root: Prepared CIFAR-100 root.

    Returns:
        Classification module with restored Best weights and test-only data.

    Raises:
        NotImplementedError: Until the post-training implementation is moved.
    """
    raise NotImplementedError
