import math

import pytest
import torch
from jaxtyping import TypeCheckError
from torch import Tensor
from torch.nn import functional as F

from moe_experiments.models.ffn import DenseFFN


def reference_ffn(layer: DenseFFN, x: Tensor, dropout: float = 0.0) -> Tensor:
    hidden = x @ layer.fc1.weight.transpose(dim0=0, dim1=1) + layer.fc1.bias
    activated = 0.5 * hidden * (1.0 + torch.erf(input=hidden / math.sqrt(2.0)))
    activated = F.dropout(input=activated, p=dropout, training=True)
    output = (
        activated @ layer.fc2.weight.transpose(dim0=0, dim1=1) + layer.fc2.bias
    )
    return F.dropout(input=output, p=dropout, training=True)


@pytest.mark.parametrize(
    argnames=("batch_size", "num_tokens", "d_model", "ffn_hidden_dim"),
    argvalues=[(1, 1, 4, 7), (2, 5, 8, 16), (3, 2, 6, 3)],
)
def test_output_shape(
    device: torch.device,
    batch_size: int,
    num_tokens: int,
    d_model: int,
    ffn_hidden_dim: int,
) -> None:
    torch.manual_seed(seed=0)
    layer = DenseFFN(
        d_model=d_model, ffn_hidden_dim=ffn_hidden_dim, dropout=0.0
    ).to(device=device)
    x = torch.randn(size=(batch_size, num_tokens, d_model), device=device)

    assert layer(x=x).shape == (batch_size, num_tokens, d_model)


@pytest.mark.parametrize(argnames="seed", argvalues=[0, 1, 2])
@pytest.mark.parametrize(argnames="ffn_hidden_dim", argvalues=[3, 16])
def test_matches_exact_gelu_reference(
    device: torch.device, seed: int, ffn_hidden_dim: int
) -> None:
    torch.manual_seed(seed=seed)
    layer = DenseFFN(d_model=8, ffn_hidden_dim=ffn_hidden_dim, dropout=0.0).to(
        device=device
    )
    x = torch.randn(size=(2, 5, 8), device=device)

    torch.testing.assert_close(
        actual=layer(x=x), expected=reference_ffn(layer=layer, x=x)
    )


@pytest.mark.parametrize(argnames="seed", argvalues=[0, 1, 2])
def test_tokens_are_independent_and_permutation_equivariant(
    device: torch.device, seed: int
) -> None:
    torch.manual_seed(seed=seed)
    layer = DenseFFN(d_model=8, ffn_hidden_dim=16, dropout=0.0).to(
        device=device
    )
    x = torch.randn(size=(2, 5, 8), device=device)
    original = layer(x=x)
    changed = x.clone()
    changed[:, 2, :] += 1.0
    modified = layer(x=changed)

    torch.testing.assert_close(
        actual=modified[:, :2, :], expected=original[:, :2, :]
    )
    torch.testing.assert_close(
        actual=modified[:, 3:, :], expected=original[:, 3:, :]
    )
    assert not torch.allclose(input=modified[:, 2, :], other=original[:, 2, :])

    order = torch.tensor(data=[4, 1, 3, 0, 2], device=device)
    torch.testing.assert_close(
        actual=layer(x=x[:, order, :]), expected=original[:, order, :]
    )


def test_input_and_linear_gradients(device: torch.device) -> None:
    torch.manual_seed(seed=0)
    layer = DenseFFN(d_model=8, ffn_hidden_dim=16, dropout=0.0).to(
        device=device
    )
    x = torch.randn(size=(2, 5, 8), device=device, requires_grad=True)
    target = torch.randn(size=(2, 5, 8), device=device)

    (layer(x=x) - target).square().mean().backward()

    for value in (
        x,
        layer.fc1.weight,
        layer.fc1.bias,
        layer.fc2.weight,
        layer.fc2.bias,
    ):
        assert value.grad is not None
        assert torch.isfinite(input=value.grad).all()
        assert value.grad.abs().sum() > 0


def test_evaluation_disables_dropout(device: torch.device) -> None:
    torch.manual_seed(seed=0)
    layer = DenseFFN(d_model=8, ffn_hidden_dim=16, dropout=0.7).to(
        device=device
    )
    layer.eval()
    x = torch.randn(size=(2, 5, 8), device=device)
    expected = reference_ffn(layer=layer, x=x)

    torch.testing.assert_close(actual=layer(x=x), expected=expected)
    torch.testing.assert_close(actual=layer(x=x), expected=expected)


def test_full_training_dropout_yields_zero(device: torch.device) -> None:
    torch.manual_seed(seed=0)
    layer = DenseFFN(d_model=8, ffn_hidden_dim=16, dropout=1.0).to(
        device=device
    )
    with torch.no_grad():
        layer.fc2.bias.fill_(value=0.5)
    layer.train()
    x = torch.randn(size=(2, 5, 8), device=device)

    torch.testing.assert_close(
        actual=layer(x=x), expected=torch.zeros_like(input=x)
    )


@pytest.mark.parametrize(argnames="seed", argvalues=[0, 1, 2])
def test_training_matches_both_dropout_locations(
    device: torch.device, seed: int
) -> None:
    torch.manual_seed(seed=0)
    layer = DenseFFN(d_model=8, ffn_hidden_dim=16, dropout=0.5).to(
        device=device
    )
    with torch.no_grad():
        layer.fc2.bias.fill_(value=0.5)
    layer.train()
    x = torch.randn(size=(2, 5, 8), device=device)

    torch.manual_seed(seed=seed)
    actual = layer(x=x)
    # Replay the random masks in the independently calculated reference.
    torch.manual_seed(seed=seed)
    expected = reference_ffn(layer=layer, x=x, dropout=0.5)

    torch.testing.assert_close(actual=actual, expected=expected)


def test_wrong_rank_raises_jaxtyping_error(device: torch.device) -> None:
    torch.manual_seed(seed=0)
    layer = DenseFFN(d_model=8, ffn_hidden_dim=16, dropout=0.0).to(
        device=device
    )

    with pytest.raises(expected_exception=TypeCheckError, match="x"):
        layer(x=torch.randn(size=(5, 8), device=device))


def test_wrong_embedding_width_raises(device: torch.device) -> None:
    torch.manual_seed(seed=0)
    layer = DenseFFN(d_model=8, ffn_hidden_dim=16, dropout=0.0).to(
        device=device
    )

    with pytest.raises(
        expected_exception=ValueError, match=r"embedding width.*8.*6"
    ):
        layer(x=torch.randn(size=(2, 5, 6), device=device))
