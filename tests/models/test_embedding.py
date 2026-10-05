import pytest
import torch
from jaxtyping import TypeCheckError
from torch import Tensor, nn
from torch.nn import functional as F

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
    argnames=(
        "batch_size",
        "image_size",
        "patch_size",
        "in_channels",
        "d_model",
    ),
    argvalues=[(1, 4, 4, 1, 3), (2, 4, 2, 3, 8), (3, 6, 3, 2, 5)],
)
def test_output_shapes(
    device: torch.device,
    batch_size: int,
    image_size: int,
    patch_size: int,
    in_channels: int,
    d_model: int,
) -> None:
    torch.manual_seed(seed=0)
    with device:
        patches = PatchEmbedding(
            image_size=image_size,
            patch_size=patch_size,
            in_channels=in_channels,
            d_model=d_model,
        )
        tokens = ViTEmbedding(
            image_size=image_size,
            patch_size=patch_size,
            in_channels=in_channels,
            d_model=d_model,
            dropout=0.0,
            cls_init_std=0.02,
        )
    x = torch.randn(
        size=(batch_size, in_channels, image_size, image_size), device=device
    )
    num_patches = (image_size // patch_size) ** 2

    assert patches(x=x).shape == (batch_size, num_patches, d_model)
    assert tokens(x=x).shape == (batch_size, num_patches + 1, d_model)


@pytest.mark.parametrize(argnames="seed", argvalues=[0, 1, 2])
@pytest.mark.parametrize(
    argnames=("image_size", "patch_size", "in_channels"),
    argvalues=[(4, 1, 1), (4, 2, 3), (6, 3, 2)],
)
def test_patch_projection_matches_manual_reference(
    device: torch.device,
    seed: int,
    image_size: int,
    patch_size: int,
    in_channels: int,
) -> None:
    torch.manual_seed(seed=seed)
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

    torch.testing.assert_close(
        actual=layer(x=x),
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

    torch.testing.assert_close(
        actual=actual, expected=reference_embeddings(layer=embedding, x=x)
    )
    torch.testing.assert_close(
        actual=actual[:, :1, :],
        expected=(
            embedding.cls_token + embedding.position_embedding[:, :1, :]
        ).expand(size=(3, 1, 8)),
    )


@pytest.mark.parametrize(argnames="seed", argvalues=[0, 1])
@pytest.mark.parametrize(argnames="cls_init_std", argvalues=[0.02, 0.1])
def test_initialization_matches_normal_sample_and_zero_positions(
    device: torch.device, seed: int, cls_init_std: float
) -> None:
    torch.manual_seed(seed=seed)
    with device:
        layer = ViTEmbedding(
            image_size=4,
            patch_size=2,
            in_channels=3,
            d_model=8,
            dropout=0.0,
            cls_init_std=cls_init_std,
        )
    torch.manual_seed(seed=seed)
    with device:
        # Replay only the default patch projection's initialization draws.
        nn.Conv2d(
            in_channels=3, out_channels=8, kernel_size=2, stride=2, bias=True
        )
    expected = torch.empty(size=(1, 1, 8), device=device).normal_(
        mean=0.0, std=cls_init_std
    )

    torch.testing.assert_close(
        actual=layer.cls_token, expected=expected, rtol=0.0, atol=0.0
    )
    torch.testing.assert_close(
        actual=layer.position_embedding,
        expected=torch.zeros(size=(1, 5, 8), device=device),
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


@pytest.mark.parametrize(argnames="seed", argvalues=[0, 1, 2])
def test_dropout_is_applied_once_after_assembly(
    device: torch.device, seed: int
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
    torch.manual_seed(seed=seed)
    actual = layer(x=x)
    torch.manual_seed(seed=seed)
    expected = F.dropout(input=assembled, p=0.5, training=True)

    torch.testing.assert_close(actual=actual, expected=expected)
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


@pytest.mark.parametrize(argnames="component", argvalues=["patch", "vit"])
@pytest.mark.parametrize(
    argnames=("shape", "message"),
    argvalues=[
        ((2, 1, 4, 4), r"channels.*3.*1"),
        ((2, 3, 2, 4), r"spatial.*4.*2"),
        ((2, 3, 4, 6), r"spatial.*4.*6"),
        ((2, 3, 6, 6), r"spatial.*4.*6"),
    ],
)
def test_incompatible_images_raise(
    device: torch.device,
    embedding: ViTEmbedding,
    component: str,
    shape: tuple[int, int, int, int],
    message: str,
) -> None:
    layer = embedding.patch_embedding if component == "patch" else embedding

    with pytest.raises(expected_exception=ValueError, match=message):
        layer(x=torch.randn(size=shape, device=device))


@pytest.mark.parametrize(argnames="component", argvalues=["patch", "vit"])
def test_wrong_rank_raises_jaxtyping_error(
    device: torch.device, embedding: ViTEmbedding, component: str
) -> None:
    layer = embedding.patch_embedding if component == "patch" else embedding

    with pytest.raises(expected_exception=TypeCheckError, match="x"):
        layer(x=torch.randn(size=(3, 4, 4), device=device))
