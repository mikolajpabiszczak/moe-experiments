from typing import Literal

import torch
from torchvision.transforms import AutoAugmentPolicy, InterpolationMode, v2

_NORMALIZATION: dict[str, tuple[tuple[float, ...], tuple[float, ...]]] = {
    "cifar100": (
        (0.5071, 0.4867, 0.4408),  # mean for CIFAR-100
        (0.2675, 0.2565, 0.2761),  # std for CIFAR-100
    ),
}


def _normalization(*, dataset: Literal["cifar100"]) -> v2.Normalize:
    mean, std = _NORMALIZATION[dataset]
    return v2.Normalize(mean=mean, std=std)


def build_train_transform(
    *,
    image_size: int,
    dataset: Literal["cifar100"],
    crop_padding: int,
    horizontal_flip_prob: float,
    autoaugment: bool,
) -> v2.Compose:
    """Build training augmentation and dataset-specific normalization.

    Args:
        image_size: Square crop size; 32 for the native CIFAR-100 baseline.
        dataset: Dataset identifier selecting fixed normalization statistics.
        crop_padding: Nonnegative constant-zero padding on each image edge.
        horizontal_flip_prob: Finite horizontal flip probability in `[0, 1]`.
        autoaugment: Enable fixed CIFAR10 AutoAugment on uint8 training images.

    Returns:
        A transform for PIL RGB images or uint8 tensors shaped `(3, H, W)`,
        producing float32 `(3, image_size, image_size)` images. It scales
        uint8 pixels to `[0, 1]` before normalization, never resizes images
        and does not reset random seeds.
    """
    transforms = [
        v2.ToImage(),
        v2.RandomCrop(size=image_size, padding=crop_padding),
        v2.RandomHorizontalFlip(p=horizontal_flip_prob),
    ]
    if autoaugment:
        transforms.append(
            v2.AutoAugment(
                policy=AutoAugmentPolicy.CIFAR10,
                interpolation=InterpolationMode.NEAREST,
                fill=0,
            )
        )
    return v2.Compose(
        transforms=[
            *transforms,
            v2.ToDtype(dtype=torch.float32, scale=True),
            _normalization(dataset=dataset),
        ]
    )


def build_eval_transform(*, dataset: Literal["cifar100"]) -> v2.Compose:
    """Build deterministic dataset-specific evaluation normalization.

    Args:
        dataset: Dataset identifier selecting fixed normalization statistics.

    Returns:
        A transform for PIL RGB images or uint8 tensors shaped `(3, H, W)`,
        producing float32 images of the same shape. It scales uint8 pixels
        to `[0, 1]` before normalization, preserving spatial size and order
        without consuming random state.
    """
    return v2.Compose(
        transforms=[
            v2.ToImage(),
            v2.ToDtype(dtype=torch.float32, scale=True),
            _normalization(dataset=dataset),
        ]
    )
