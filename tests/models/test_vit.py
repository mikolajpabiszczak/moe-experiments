import pytest
import torch
from jaxtyping import TypeCheckError
from torch import Tensor

from moe_experiments.models.vit import ViT


def make_small_vit(
    device: torch.device,
    dropout: float = 0.0,
    attention_dropout: float = 0.0,
) -> ViT:
    with device:
        return ViT(
            image_size=4,
            patch_size=2,
            in_channels=3,
            num_classes=5,
            d_model=8,
            num_layers=2,
            num_heads=2,
            ffn_hidden_dim=16,
            dropout=dropout,
            attention_dropout=attention_dropout,
            cls_init_std=0.02,
        )


@pytest.fixture
def vit(device: torch.device) -> ViT:
    torch.manual_seed(seed=0)
    return make_small_vit(device=device)


def reference_normalized_tokens(model: ViT, x: Tensor) -> Tensor:
    tokens = model.embedding(x=x)
    for block in model.blocks:
        tokens = block(x=tokens)
    centered = tokens - tokens.mean(dim=-1, keepdim=True)
    variance = centered.square().mean(dim=-1, keepdim=True)
    return (
        centered
        * torch.rsqrt(input=variance + model.norm.eps)
        * model.norm.weight
        + model.norm.bias
    )


@pytest.mark.parametrize(
    argnames=("batch_size", "in_channels", "num_layers", "num_classes"),
    argvalues=[(1, 1, 1, 2), (2, 3, 2, 5), (3, 2, 3, 7)],
)
def test_logits_shape(
    device: torch.device,
    batch_size: int,
    in_channels: int,
    num_layers: int,
    num_classes: int,
) -> None:
    torch.manual_seed(seed=0)
    with device:
        model = ViT(
            image_size=4,
            patch_size=2,
            in_channels=in_channels,
            num_classes=num_classes,
            d_model=8,
            num_layers=num_layers,
            num_heads=2,
            ffn_hidden_dim=16,
            dropout=0.0,
            attention_dropout=0.0,
            cls_init_std=0.02,
        )
    x = torch.randn(size=(batch_size, in_channels, 4, 4), device=device)

    assert model(x=x).shape == (batch_size, num_classes)


@pytest.mark.parametrize(argnames="seed", argvalues=[0, 1, 2])
def test_assembly_uses_final_normalization_and_cls(
    device: torch.device, seed: int
) -> None:
    torch.manual_seed(seed=seed)
    model = make_small_vit(device=device)
    with torch.no_grad():
        model.norm.weight.copy_(
            other=torch.linspace(start=0.7, end=1.3, steps=8, device=device)
        )
        model.norm.bias.fill_(value=0.2)
        model.head.bias.fill_(value=-0.3)
    x = torch.randn(size=(2, 3, 4, 4), device=device)
    normalized = reference_normalized_tokens(model=model, x=x)
    expected = (
        normalized[:, 0, :] @ model.head.weight.transpose(dim0=0, dim1=1)
        + model.head.bias
    )
    patch_average = (
        normalized[:, 1:, :].mean(dim=1)
        @ model.head.weight.transpose(dim0=0, dim1=1)
        + model.head.bias
    )
    actual = model(x=x)

    torch.testing.assert_close(actual=actual, expected=expected)
    assert not torch.allclose(input=actual, other=patch_average)


def test_forward_backward_has_finite_nonzero_gradients(
    device: torch.device, vit: ViT
) -> None:
    torch.manual_seed(seed=1)
    x = torch.randn(size=(2, 3, 4, 4), device=device, requires_grad=True)
    target = torch.randn(size=(2, 5), device=device)
    logits = vit(x=x)
    assert torch.isfinite(input=logits).all()

    (logits - target).square().mean().backward()

    assert x.grad is not None
    assert torch.isfinite(input=x.grad).all()
    assert x.grad.abs().sum() > 0
    for name, parameter in vit.named_parameters():
        assert parameter.grad is not None, name
        assert torch.isfinite(input=parameter.grad).all(), name
        assert parameter.grad.abs().sum() > 0, name


def test_blocks_have_independent_parameters(vit: ViT) -> None:
    first, second = vit.blocks
    first_parameters = list(first.parameters())
    second_parameters = list(second.parameters())
    assert {id(parameter) for parameter in first_parameters}.isdisjoint(
        {id(parameter) for parameter in second_parameters}
    )
    original_second = [
        parameter.detach().clone() for parameter in second_parameters
    ]

    with torch.no_grad():
        for parameter in first_parameters:
            parameter.add_(other=1.0)

    for actual, expected in zip(
        second_parameters, original_second, strict=True
    ):
        torch.testing.assert_close(
            actual=actual, expected=expected, rtol=0.0, atol=0.0
        )


def test_evaluation_is_deterministic_with_dropout(
    device: torch.device,
) -> None:
    torch.manual_seed(seed=0)
    model = make_small_vit(device=device, dropout=0.5, attention_dropout=0.5)
    model.eval()
    assert all(not module.training for module in model.modules())
    x = torch.randn(size=(2, 3, 4, 4), device=device)

    torch.testing.assert_close(actual=model(x=x), expected=model(x=x))


def test_state_dict_round_trip(device: torch.device, vit: ViT) -> None:
    torch.manual_seed(seed=1)
    restored = make_small_vit(device=device)
    restored.load_state_dict(state_dict=vit.state_dict())
    vit.eval()
    restored.eval()
    x = torch.randn(size=(2, 3, 4, 4), device=device)

    torch.testing.assert_close(
        actual=restored(x=x), expected=vit(x=x), rtol=0.0, atol=0.0
    )


def test_tiny_baseline_forward(device: torch.device) -> None:
    torch.manual_seed(seed=0)
    with device:
        model = ViT(
            image_size=32,
            patch_size=4,
            in_channels=3,
            num_classes=100,
            d_model=192,
            num_layers=6,
            num_heads=3,
            ffn_hidden_dim=768,
            dropout=0.0,
            attention_dropout=0.0,
            cls_init_std=0.02,
        )
    model.eval()
    x = torch.randn(size=(1, 3, 32, 32), device=device)

    with torch.no_grad():
        assert model.embedding(x=x).shape == (1, 65, 192)
        assert len(model.blocks) == 6
        logits = model(x=x)

    assert logits.shape == (1, 100)
    assert torch.isfinite(input=logits).all()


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
    vit: ViT,
    shape: tuple[int, int, int, int],
    message: str,
) -> None:
    with pytest.raises(expected_exception=ValueError, match=message):
        vit(x=torch.randn(size=shape, device=device))


def test_wrong_rank_raises_jaxtyping_error(
    device: torch.device, vit: ViT
) -> None:
    with pytest.raises(expected_exception=TypeCheckError, match="x"):
        vit(x=torch.randn(size=(3, 4, 4), device=device))
