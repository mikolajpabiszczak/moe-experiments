import pytest
import torch
from torch import Tensor

from moe_experiments.models.embedding import PatchEmbedding, ViTEmbedding


def reference_patches(
    layer: PatchEmbedding, x: Tensor, patch_size: int
) -> Tensor:
    assert layer.proj.bias is not None
    patches: list[Tensor] = []
    weight = layer.proj.weight.flatten(start_dim=1)
    for row in range(0, x.shape[-2], patch_size):
        for column in range(0, x.shape[-1], patch_size):
            patch = x[
                :, :, row : row + patch_size, column : column + patch_size
            ].flatten(start_dim=1)
            patches.append(
                patch @ weight.transpose(dim0=0, dim1=1) + layer.proj.bias
            )
    return torch.stack(tensors=patches, dim=1)


def reference_embeddings(layer: ViTEmbedding, x: Tensor) -> Tensor:
    patches = reference_patches(
        layer=layer.patch_embedding,
        x=x,
        patch_size=layer.patch_embedding.patch_size,
    )
    cls = layer.cls_token.expand(size=(x.shape[0], 1, patches.shape[-1]))
    return torch.cat(tensors=(cls, patches), dim=1) + layer.position_embedding


@pytest.fixture
def embedding(device: torch.device) -> ViTEmbedding:
    torch.manual_seed(seed=0)
    with device:
        return ViTEmbedding(
            image_size=4,
            patch_size=2,
            in_channels=3,
            d_model=8,
            dropout=0.0,
            cls_init_std=0.02,
        )


@pytest.mark.parametrize(
    argnames=("image_size", "patch_size", "in_channels"),
    argvalues=[(4, 4, 1), (4, 2, 3)],
)
def test_patch_projection_matches_manual_reference(
    device: torch.device,
    image_size: int,
    patch_size: int,
    in_channels: int,
) -> None:
    torch.manual_seed(seed=0)
    with device:
        layer = PatchEmbedding(
            image_size=image_size,
            patch_size=patch_size,
            in_channels=in_channels,
            d_model=5,
        )
    # Distinct values at every pixel make channel and patch order observable.
    x = torch.arange(
        end=2 * in_channels * image_size**2,
        dtype=torch.float32,
        device=device,
    ).reshape(shape=(2, in_channels, image_size, image_size))
    x = x / x.numel()
    actual = layer(x=x)

    assert actual.shape == (2, (image_size // patch_size) ** 2, 5)
    torch.testing.assert_close(
        actual=actual,
        expected=reference_patches(layer=layer, x=x, patch_size=patch_size),
    )


def test_cls_placement_batch_expansion_and_positions(
    device: torch.device, embedding: ViTEmbedding
) -> None:
    with torch.no_grad():
        embedding.cls_token.copy_(
            other=torch.arange(
                end=8, dtype=torch.float32, device=device
            ).reshape(shape=(1, 1, 8))
        )
        embedding.position_embedding.copy_(
            other=torch.arange(
                end=40, dtype=torch.float32, device=device
            ).reshape(shape=(1, 5, 8))
            / 10.0
        )
    x = torch.randn(size=(3, 3, 4, 4), device=device)
    actual = embedding(x=x)

    assert actual.shape == (3, 5, 8)
    torch.testing.assert_close(
        actual=actual, expected=reference_embeddings(layer=embedding, x=x)
    )
    torch.testing.assert_close(
        actual=actual[:, :1, :],
        expected=(
            embedding.cls_token + embedding.position_embedding[:, :1, :]
        ).expand(size=(3, 1, 8)),
    )


@pytest.mark.parametrize(argnames="cls_init_std", argvalues=[0.02, 0.1])
def test_initialization_uses_configured_scale_and_zero_positions(
    device: torch.device, cls_init_std: float
) -> None:
    torch.manual_seed(seed=0)
    with device:
        layer = ViTEmbedding(
            image_size=1,
            patch_size=1,
            in_channels=1,
            d_model=4096,
            dropout=0.0,
            cls_init_std=cls_init_std,
        )

    assert layer.cls_token.shape == (1, 1, 4096)
    assert abs(layer.cls_token.mean().item()) < 0.1 * cls_init_std
    torch.testing.assert_close(
        actual=layer.cls_token.std(),
        expected=torch.tensor(data=cls_init_std, device=device),
        rtol=0.1,
        atol=0.0,
    )
    torch.testing.assert_close(
        actual=layer.position_embedding,
        expected=torch.zeros(size=(1, 2, 4096), device=device),
        rtol=0.0,
        atol=0.0,
    )


def test_cls_initialization_is_reproducible_and_varies_with_seed(
    device: torch.device,
) -> None:
    samples: list[Tensor] = []
    for seed in (0, 0, 1):
        torch.manual_seed(seed=seed)
        with device:
            layer = ViTEmbedding(
                image_size=4,
                patch_size=2,
                in_channels=3,
                d_model=8,
                dropout=0.0,
                cls_init_std=0.02,
            )
        samples.append(layer.cls_token.detach().clone())

    torch.testing.assert_close(
        actual=samples[0], expected=samples[1], rtol=0.0, atol=0.0
    )
    assert not torch.equal(input=samples[0], other=samples[2])


def test_input_and_embedding_parameter_gradients(
    device: torch.device, embedding: ViTEmbedding
) -> None:
    torch.manual_seed(seed=1)
    x = torch.randn(size=(2, 3, 4, 4), device=device, requires_grad=True)
    target = torch.randn(size=(2, 5, 8), device=device)

    (embedding(x=x) - target).square().mean().backward()

    assert x.grad is not None
    assert torch.isfinite(input=x.grad).all()
    assert x.grad.abs().sum() > 0
    for name, parameter in embedding.named_parameters():
        assert parameter.grad is not None, name
        assert torch.isfinite(input=parameter.grad).all(), name
        assert parameter.grad.abs().sum() > 0, name


def test_dropout_is_applied_once_after_assembly(
    device: torch.device,
) -> None:
    torch.manual_seed(seed=0)
    with device:
        layer = ViTEmbedding(
            image_size=4,
            patch_size=2,
            in_channels=3,
            d_model=8,
            dropout=0.5,
            cls_init_std=0.02,
        )
    with torch.no_grad():
        layer.position_embedding.fill_(value=0.3)
    x = torch.randn(size=(2, 3, 4, 4), device=device)
    assembled = reference_embeddings(layer=layer, x=x)
    actual = layer(x=x)

    assert actual.shape == assembled.shape == (2, 5, 8)
    assert (actual == 0.0).any()
    assert (actual != 0.0).any()
    assert (
        (actual == 0.0) | torch.isclose(input=actual, other=2.0 * assembled)
    ).all()
    layer.eval()
    torch.testing.assert_close(actual=layer(x=x), expected=assembled)
    torch.testing.assert_close(actual=layer(x=x), expected=assembled)


def test_full_training_dropout_yields_zero(device: torch.device) -> None:
    torch.manual_seed(seed=0)
    with device:
        layer = ViTEmbedding(
            image_size=4,
            patch_size=2,
            in_channels=3,
            d_model=8,
            dropout=1.0,
            cls_init_std=0.02,
        )
    x = torch.randn(size=(2, 3, 4, 4), device=device)

    torch.testing.assert_close(
        actual=layer(x=x),
        expected=torch.zeros(size=(2, 5, 8), device=device),
    )


@pytest.mark.parametrize(
    argnames=("shape", "message"),
    argvalues=[
        ((2, 1, 4, 4), r"channels.*3.*1"),
        ((2, 3, 2, 4), r"spatial.*4.*2"),
        ((2, 3, 4, 6), r"spatial.*4.*6"),
    ],
)
def test_incompatible_images_raise(
    device: torch.device,
    embedding: ViTEmbedding,
    shape: tuple[int, int, int, int],
    message: str,
) -> None:
    with pytest.raises(expected_exception=ValueError, match=message):
        embedding.patch_embedding(x=torch.randn(size=shape, device=device))
