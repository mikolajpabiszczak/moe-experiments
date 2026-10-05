import torch
from torchvision.transforms import v2

from moe_experiments.config.data import DataConfig

_NORMALIZATION: dict[str, tuple[tuple[float, ...], tuple[float, ...]]] = {
    "cifar100": (
        (0.5071, 0.4867, 0.4408),  # mean for CIFAR-100
        (0.2675, 0.2565, 0.2761),  # std for CIFAR-100
    ),
}


def _normalization(*, data: DataConfig) -> v2.Normalize:
    mean, std = _NORMALIZATION[data.dataset]
    return v2.Normalize(mean=mean, std=std)


def build_train_transform(*, image_size: int, data: DataConfig) -> v2.Compose:
    """Build training augmentation and dataset-specific normalization.

    Args:
        image_size: Square crop size; 32 for the native CIFAR-100 baseline.
        data: Validated dataset, crop padding and horizontal flip settings.

    Returns:
        A transform for PIL RGB images or uint8 tensors shaped `(3, H, W)`,
        producing float32 `(3, image_size, image_size)` images. It scales
        uint8 pixels to `[0, 1]` before normalization, never resizes images
        and does not reset random seeds.
    """
    return v2.Compose(
        transforms=[
            v2.ToImage(),
            v2.RandomCrop(size=image_size, padding=data.crop_padding),
            v2.RandomHorizontalFlip(p=data.horizontal_flip_prob),
            v2.ToDtype(dtype=torch.float32, scale=True),
            _normalization(data=data),
        ]
    )


def build_eval_transform(*, data: DataConfig) -> v2.Compose:
    """Build deterministic dataset-specific evaluation normalization.

    Args:
        data: Validated dataset selection; training augmentation is unused.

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
            _normalization(data=data),
        ]
    )
