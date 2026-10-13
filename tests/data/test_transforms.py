import pytest
import torch
from torch import Tensor
from torchvision.transforms import AutoAugmentPolicy, InterpolationMode, v2
from torchvision.transforms import functional as F

from moe_experiments.data.transforms import (
    build_eval_transform,
    build_train_transform,
)


@pytest.fixture
def image() -> Tensor:
    return (
        torch.arange(end=3 * 32 * 32)
        .remainder(other=251)
        .reshape(shape=(3, 32, 32))
        .to(dtype=torch.uint8)
    )


def test_eval_normalization_preserves_rng_and_pil_agreement() -> None:
    image = torch.tensor(
        data=[[[0, 255]], [[128, 64]], [[255, 0]]],
        dtype=torch.uint8,
    )
    torch.manual_seed(seed=7)
    state = torch.random.get_rng_state().clone()
    transform = build_eval_transform(dataset="cifar100")
    output = transform(image)
    expected = torch.tensor(
        data=[
            [[(0.0 - 0.5071) / 0.2675, (1.0 - 0.5071) / 0.2675]],
            [[(128 / 255 - 0.4867) / 0.2565, (64 / 255 - 0.4867) / 0.2565]],
            [[(1.0 - 0.4408) / 0.2761, (0.0 - 0.4408) / 0.2761]],
        ],
    )

    assert output.shape == (3, 1, 2)
    assert output.dtype == torch.float32
    assert output.device == image.device
    torch.testing.assert_close(actual=output, expected=expected)
    torch.testing.assert_close(actual=transform(image), expected=expected)
    pil = F.to_pil_image(pic=image, mode="RGB")
    torch.testing.assert_close(actual=transform(pil), expected=expected)
    assert torch.equal(input=torch.random.get_rng_state(), other=state)


@pytest.mark.parametrize(argnames="flip_probability", argvalues=[0.0, 1.0])
def test_disabled_crop_and_configured_flip(
    image: Tensor, flip_probability: float
) -> None:
    train = build_train_transform(
        image_size=32,
        dataset="cifar100",
        crop_padding=0,
        horizontal_flip_prob=flip_probability,
        autoaugment=False,
    )(image)
    pixels = image.flip(dims=(-1,)) if flip_probability == 1.0 else image
    expected = build_eval_transform(dataset="cifar100")(pixels)

    assert train.shape == (3, 32, 32)
    assert train.dtype == torch.float32
    torch.testing.assert_close(actual=train, expected=expected)


def test_train_matches_a_manually_padded_crop_and_flip(
    image: Tensor,
) -> None:
    # Independent spatial oracle: enumerate crops of a manually padded image.
    padded = torch.zeros(size=(3, 40, 40))
    padded[:, 4:36, 4:36] = image.to(dtype=torch.float32) / 255
    mean = torch.tensor(data=[0.5071, 0.4867, 0.4408]).reshape(shape=(3, 1, 1))
    std = torch.tensor(data=[0.2675, 0.2565, 0.2761]).reshape(shape=(3, 1, 1))
    torch.manual_seed(seed=0)
    actual = build_train_transform(
        image_size=32,
        dataset="cifar100",
        crop_padding=4,
        horizontal_flip_prob=0.5,
        autoaugment=False,
    )(image)
    assert actual.shape == (3, 32, 32)
    assert actual.dtype == torch.float32
    recovered = actual * std + mean
    matched = False
    for row in range(9):
        for column in range(9):
            crop = padded[:, row : row + 32, column : column + 32]
            for candidate in (crop, crop.flip(dims=(-1,))):
                if torch.allclose(input=recovered, other=candidate, atol=1e-6):
                    matched = True
    assert matched
    assert not torch.allclose(
        input=recovered, other=image.to(dtype=torch.float32) / 255
    )


@pytest.mark.parametrize(argnames="enabled", argvalues=[False, True])
def test_autoaugment_wiring_replay_and_pil_agreement(
    image: Tensor, enabled: bool
) -> None:
    operations = [
        v2.ToImage(),
        v2.RandomCrop(size=32, padding=4),
        v2.RandomHorizontalFlip(p=0.5),
    ]
    if enabled:
        operations.append(
            v2.AutoAugment(
                policy=AutoAugmentPolicy.CIFAR10,
                interpolation=InterpolationMode.NEAREST,
                fill=0,
            )
        )
    reference = v2.Compose(
        transforms=[
            *operations,
            v2.ToDtype(dtype=torch.float32, scale=True),
            v2.Normalize(
                mean=(0.5071, 0.4867, 0.4408),
                std=(0.2675, 0.2565, 0.2761),
            ),
        ]
    )
    torch.manual_seed(seed=17)
    expected = reference(image)
    state = torch.random.get_rng_state().clone()
    torch.manual_seed(seed=17)
    transform = build_train_transform(
        image_size=32,
        dataset="cifar100",
        crop_padding=4,
        horizontal_flip_prob=0.5,
        autoaugment=enabled,
    )
    actual = transform(image)
    assert actual.shape == (3, 32, 32)
    assert actual.dtype == torch.float32
    assert actual.device == image.device
    torch.testing.assert_close(actual=actual, expected=expected)
    assert torch.equal(input=torch.random.get_rng_state(), other=state)
    torch.manual_seed(seed=17)
    torch.testing.assert_close(actual=transform(image), expected=actual)
    pil = F.to_pil_image(pic=image, mode="RGB")
    torch.manual_seed(seed=17)
    torch.testing.assert_close(actual=transform(pil), expected=actual)
