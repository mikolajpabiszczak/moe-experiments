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
def image(device: torch.device) -> Tensor:
    return (
        torch.arange(end=3 * 32 * 32, device=device)
        .remainder(other=251)
        .reshape(shape=(3, 32, 32))
        .to(dtype=torch.uint8)
    )


@pytest.mark.parametrize(argnames="training", argvalues=[False, True])
def test_transform_output_shape_dtype_and_device(
    image: Tensor, training: bool
) -> None:
    torch.manual_seed(seed=0)
    transform = (
        build_train_transform(
            image_size=32,
            dataset="cifar100",
            crop_padding=4,
            horizontal_flip_prob=0.5,
            autoaugment=False,
        )
        if training
        else build_eval_transform(dataset="cifar100")
    )
    output = transform(image)

    assert output.shape == (3, 32, 32)
    assert output.dtype == torch.float32
    assert output.device == image.device


def test_eval_matches_manual_cifar100_normalization(
    device: torch.device,
) -> None:
    image = torch.tensor(
        data=[[[0, 255]], [[128, 64]], [[255, 0]]],
        dtype=torch.uint8,
        device=device,
    )
    output = build_eval_transform(dataset="cifar100")(image)
    expected = torch.tensor(
        data=[
            [[(0.0 - 0.5071) / 0.2675, (1.0 - 0.5071) / 0.2675]],
            [[(128 / 255 - 0.4867) / 0.2565, (64 / 255 - 0.4867) / 0.2565]],
            [[(1.0 - 0.4408) / 0.2761, (0.0 - 0.4408) / 0.2761]],
        ],
        device=device,
    )

    assert output.shape == (3, 1, 2)
    torch.testing.assert_close(actual=output, expected=expected)


def test_eval_is_deterministic_and_consumes_no_randomness(
    image: Tensor,
) -> None:
    torch.manual_seed(seed=7)
    state = torch.random.get_rng_state().clone()
    transform = build_eval_transform(dataset="cifar100")
    first = transform(image)
    second = transform(image)

    torch.testing.assert_close(actual=first, expected=second)
    assert torch.equal(input=torch.random.get_rng_state(), other=state)


def test_disabled_augmentation_matches_eval(image: Tensor) -> None:
    train = build_train_transform(
        image_size=32,
        dataset="cifar100",
        crop_padding=0,
        horizontal_flip_prob=0.0,
        autoaugment=False,
    )(image)
    evaluation = build_eval_transform(dataset="cifar100")(image)

    torch.testing.assert_close(actual=train, expected=evaluation)


def test_forced_flip_matches_manual_reversal(image: Tensor) -> None:
    train = build_train_transform(
        image_size=32,
        dataset="cifar100",
        crop_padding=0,
        horizontal_flip_prob=1.0,
        autoaugment=False,
    )(image)
    expected = build_eval_transform(dataset="cifar100")(image.flip(dims=(-1,)))

    torch.testing.assert_close(actual=train, expected=expected)


@pytest.mark.parametrize(argnames="seed", argvalues=[0, 1, 2])
def test_train_matches_a_manually_padded_crop_and_flip(
    device: torch.device, image: Tensor, seed: int
) -> None:
    # Independent spatial oracle: enumerate crops of a manually padded image.
    padded = torch.zeros(size=(3, 40, 40), device=device)
    padded[:, 4:36, 4:36] = image.to(dtype=torch.float32) / 255
    mean = torch.tensor(data=[0.5071, 0.4867, 0.4408], device=device).reshape(
        shape=(3, 1, 1)
    )
    std = torch.tensor(data=[0.2675, 0.2565, 0.2761], device=device).reshape(
        shape=(3, 1, 1)
    )
    torch.manual_seed(seed=seed)
    actual = build_train_transform(
        image_size=32,
        dataset="cifar100",
        crop_padding=4,
        horizontal_flip_prob=0.5,
        autoaugment=False,
    )(image)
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


def test_reseeding_reproduces_training_augmentation(image: Tensor) -> None:
    transform = build_train_transform(
        image_size=32,
        dataset="cifar100",
        crop_padding=4,
        horizontal_flip_prob=0.5,
        autoaugment=False,
    )
    torch.manual_seed(seed=17)
    first = transform(image)
    torch.manual_seed(seed=17)
    second = transform(image)

    torch.testing.assert_close(actual=first, expected=second)


@pytest.mark.parametrize(argnames="training", argvalues=[False, True])
def test_pil_rgb_input_matches_uint8_tensor(
    device: torch.device, image: Tensor, training: bool
) -> None:
    # PIL is CPU-only; source tensors are created on the selected test device.
    pil = F.to_pil_image(pic=image.cpu(), mode="RGB")
    transform = (
        build_train_transform(
            image_size=32,
            dataset="cifar100",
            crop_padding=0,
            horizontal_flip_prob=0.0,
            autoaugment=False,
        )
        if training
        else build_eval_transform(dataset="cifar100")
    )
    output = transform(pil)
    expected = transform(image)

    assert output.shape == (3, 32, 32)
    assert output.dtype == torch.float32
    torch.testing.assert_close(
        actual=output.to(device=device), expected=expected
    )


@pytest.mark.parametrize(argnames="enabled", argvalues=[False, True])
@pytest.mark.parametrize(argnames="seed", argvalues=[0, 1, 2, 17])
def test_autoaugment_matches_independent_pipeline_and_rng(
    image: Tensor, enabled: bool, seed: int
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
    torch.manual_seed(seed=seed)
    expected = reference(image)
    state = torch.random.get_rng_state().clone()
    torch.manual_seed(seed=seed)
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
    torch.manual_seed(seed=seed)
    torch.testing.assert_close(actual=transform(image), expected=actual)


def test_autoaugment_seeded_inversion_and_pil_agreement(image: Tensor) -> None:
    transform = build_train_transform(
        image_size=32,
        dataset="cifar100",
        crop_padding=0,
        horizontal_flip_prob=0.0,
        autoaugment=True,
    )
    # Seed 185 selects an inversion-only outcome after the flip draw.
    # Expected pixels follow the inversion formula, not another policy call.
    mean = torch.tensor(
        data=[0.5071, 0.4867, 0.4408], device=image.device
    ).reshape(shape=(3, 1, 1))
    std = torch.tensor(
        data=[0.2675, 0.2565, 0.2761], device=image.device
    ).reshape(shape=(3, 1, 1))
    expected = ((255 - image).to(dtype=torch.float32) / 255 - mean) / std
    torch.manual_seed(seed=185)
    actual = transform(image)
    torch.testing.assert_close(actual=actual, expected=expected)
    pil = F.to_pil_image(pic=image.cpu(), mode="RGB")
    torch.manual_seed(seed=185)
    torch.testing.assert_close(
        actual=transform(pil).to(device=image.device), expected=expected
    )
