import math

import pytest
import torch
from jaxtyping import TypeCheckError
from torch import Tensor
from torch.nn import functional as F

from moe_experiments.config.model import ModelConfig
from moe_experiments.models.attention import MultiHeadSelfAttention


def reference_attention(
    layer: MultiHeadSelfAttention, x: Tensor, num_heads: int
) -> Tensor:
    weights = layer.qkv.weight.chunk(chunks=3)
    biases = layer.qkv.bias.chunk(chunks=3)
    q, k, v = (
        F.linear(input=x, weight=weight, bias=bias)
        for weight, bias in zip(weights, biases, strict=True)
    )
    head_dim = x.shape[-1] // num_heads
    heads: list[Tensor] = []
    for head in range(num_heads):
        start = head * head_dim
        end = start + head_dim
        scores = q[..., start:end] @ k[..., start:end].transpose(
            dim0=-2, dim1=-1
        )
        probabilities = (scores / math.sqrt(head_dim)).softmax(dim=-1)
        heads.append(probabilities @ v[..., start:end])
    return F.linear(
        input=torch.cat(tensors=heads, dim=-1),
        weight=layer.proj.weight,
        bias=layer.proj.bias,
    )


@pytest.mark.parametrize(
    argnames=("batch_size", "num_tokens", "d_model", "num_heads"),
    argvalues=[(1, 1, 4, 1), (2, 5, 8, 2), (3, 2, 12, 3)],
)
def test_output_shape(
    device: torch.device,
    batch_size: int,
    num_tokens: int,
    d_model: int,
    num_heads: int,
) -> None:
    torch.manual_seed(seed=0)
    layer = MultiHeadSelfAttention(
        config=ModelConfig(d_model=d_model, num_heads=num_heads)
    ).to(device=device)
    x = torch.randn(size=(batch_size, num_tokens, d_model), device=device)

    assert layer(x=x).shape == (batch_size, num_tokens, d_model)


@pytest.mark.parametrize(argnames="seed", argvalues=[0, 1, 2])
@pytest.mark.parametrize(argnames="num_heads", argvalues=[1, 2, 4])
def test_matches_per_head_reference(
    device: torch.device, seed: int, num_heads: int
) -> None:
    torch.manual_seed(seed=seed)
    layer = MultiHeadSelfAttention(
        config=ModelConfig(d_model=8, num_heads=num_heads)
    ).to(device=device)
    x = torch.randn(size=(2, 5, 8), device=device)

    torch.testing.assert_close(
        actual=layer(x=x),
        expected=reference_attention(layer=layer, x=x, num_heads=num_heads),
    )


def test_input_and_projection_gradients(device: torch.device) -> None:
    torch.manual_seed(seed=0)
    layer = MultiHeadSelfAttention(
        config=ModelConfig(d_model=8, num_heads=2)
    ).to(device=device)
    x = torch.randn(size=(2, 5, 8), device=device, requires_grad=True)
    target = torch.randn(size=(2, 5, 8), device=device)

    (layer(x=x) - target).square().mean().backward()

    for value in (
        x,
        layer.qkv.weight,
        layer.qkv.bias,
        layer.proj.weight,
        layer.proj.bias,
    ):
        assert value.grad is not None
        assert torch.isfinite(input=value.grad).all()
        assert value.grad.abs().sum() > 0


def test_evaluation_disables_dropout(device: torch.device) -> None:
    torch.manual_seed(seed=0)
    layer = MultiHeadSelfAttention(
        config=ModelConfig(
            d_model=8,
            num_heads=2,
            dropout=0.7,
            attention_dropout=0.6,
        )
    ).to(device=device)
    layer.eval()
    x = torch.randn(size=(2, 5, 8), device=device)
    expected = reference_attention(layer=layer, x=x, num_heads=2)

    torch.testing.assert_close(actual=layer(x=x), expected=expected)
    torch.testing.assert_close(actual=layer(x=x), expected=expected)


@pytest.mark.parametrize(
    argnames="location", argvalues=["attention", "output"]
)
def test_training_dropout_location(
    device: torch.device, location: str
) -> None:
    torch.manual_seed(seed=0)
    layer = MultiHeadSelfAttention(
        config=ModelConfig(
            d_model=8,
            num_heads=2,
            attention_dropout=1.0 if location == "attention" else 0.0,
            dropout=1.0 if location == "output" else 0.0,
        )
    ).to(device=device)
    with torch.no_grad():
        layer.proj.bias.fill_(value=0.5)
    layer.train()
    x = torch.randn(size=(2, 5, 8), device=device)
    expected = (
        torch.full_like(input=x, fill_value=0.5)
        if location == "attention"
        else torch.zeros_like(input=x)
    )

    torch.testing.assert_close(actual=layer(x=x), expected=expected)


def test_wrong_rank_raises_jaxtyping_error(device: torch.device) -> None:
    torch.manual_seed(seed=0)
    layer = MultiHeadSelfAttention(
        config=ModelConfig(d_model=8, num_heads=2)
    ).to(device=device)

    with pytest.raises(expected_exception=TypeCheckError, match="x"):
        layer(x=torch.randn(size=(5, 8), device=device))


def test_wrong_embedding_width_raises(device: torch.device) -> None:
    torch.manual_seed(seed=0)
    layer = MultiHeadSelfAttention(
        config=ModelConfig(d_model=8, num_heads=2)
    ).to(device=device)

    with pytest.raises(
        expected_exception=ValueError, match=r"embedding width.*8.*6"
    ):
        layer(x=torch.randn(size=(2, 5, 6), device=device))
