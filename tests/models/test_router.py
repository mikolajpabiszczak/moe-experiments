import math

import pytest
import torch
from torch import Tensor

from moe_experiments.models import router as router_module
from moe_experiments.models.router import SoftTopKRouter, Top1Router


def soft_router(*, tau: float, coeff: float) -> SoftTopKRouter:
    layer = SoftTopKRouter(
        d_model=4, num_experts=4, tau=tau, hard_threshold_coeff=coeff
    ).to(dtype=torch.float64)
    with torch.no_grad():
        layer.proj.weight.copy_(other=torch.eye(n=4, dtype=torch.float64))
        layer.proj.bias.zero_()
    return layer


def inverse_laplace(*, gates: Tensor) -> Tensor:
    # Independent inverse CDF with root b=0 and alpha=1.
    return torch.where(
        condition=gates <= 0.5,
        input=(2 * gates).log(),
        other=-(2 * (1 - gates)).log(),
    )


@pytest.mark.parametrize(
    argnames=("tau", "expected"),
    argvalues=[
        (
            0.0,
            [
                [0.7, 0.2, 0.0, 0.0],
                [0.4, 0.35, 0.0, 0.0],
                [0.25, 0.25, 0.0, 0.0],
            ],
        ),
        (
            1.2,
            [
                [0.7, 0.0, 0.0, 0.0],
                [0.4, 0.35, 0.0, 0.0],
                [0.25, 0.25, 0.0, 0.0],
            ],
        ),
        (
            100.0,
            [
                [0.7, 0.0, 0.0, 0.0],
                [0.4, 0.0, 0.0, 0.0],
                [0.25, 0.25, 0.0, 0.0],
            ],
        ),
    ],
)
def test_soft_threshold_clamps(
    tau: float, expected: list[list[float]]
) -> None:
    layer = soft_router(tau=tau, coeff=2.0)
    p = torch.tensor(
        data=[
            [
                [0.7, 0.2, 0.08, 0.02],
                [0.4, 0.35, 0.15, 0.1],
                [0.25, 0.25, 0.25, 0.25],
            ]
        ],
        dtype=torch.float64,
    )
    continuous, sparse = layer(
        x=inverse_laplace(gates=p),
        k=torch.tensor(data=1.0, dtype=torch.float64),
        alpha=torch.tensor(data=1.0, dtype=torch.float64),
    )
    assert continuous.shape == sparse.shape == (1, 3, 4)
    torch.testing.assert_close(actual=continuous, expected=p)
    torch.testing.assert_close(
        actual=sparse,
        expected=torch.tensor(data=[expected], dtype=torch.float64),
    )
    assert not torch.allclose(
        input=sparse.sum(dim=-1), other=torch.ones(size=(1, 3), dtype=p.dtype)
    )


@pytest.mark.parametrize(
    argnames=("p", "k", "coeff", "mask"),
    argvalues=[
        ([0.325] * 4, 1.3, 2.0, [True, True, True, False]),
        ([0.325] * 4, 1.3, 10.0, [True] * 4),
        ([0.2, 0.4, 0.2, 0.2], 1.0, 2.0, [True, True, False, False]),
    ],
)
def test_soft_fractional_cap_and_ties(
    p: list[float], k: float, coeff: float, mask: list[bool]
) -> None:
    layer = soft_router(tau=0.0, coeff=coeff)
    expected = torch.tensor(data=[[p]], dtype=torch.float64)
    continuous, sparse = layer(
        x=inverse_laplace(gates=expected),
        k=torch.tensor(data=k, dtype=torch.float64),
        alpha=torch.tensor(data=1.0, dtype=torch.float64),
    )
    assert sparse.shape == (1, 1, 4)
    torch.testing.assert_close(actual=continuous, expected=expected)
    torch.testing.assert_close(
        actual=sparse != 0, expected=torch.tensor(data=[[mask]])
    )
    torch.testing.assert_close(
        actual=sparse, expected=expected * torch.tensor(data=[[mask]])
    )


def test_soft_router_gradcheck_and_projection_gradients() -> None:
    layer = soft_router(tau=1.2, coeff=2.0)
    x = torch.tensor(
        data=[[[1.0, -0.5, -1.5, -2.5]]],
        dtype=torch.float64,
        requires_grad=True,
    )
    k = torch.tensor(data=1.2, dtype=torch.float64, requires_grad=True)
    alpha = torch.tensor(data=0.9, dtype=torch.float64, requires_grad=True)

    def gates(
        tokens: Tensor, budget: Tensor, temperature: Tensor
    ) -> tuple[Tensor, Tensor]:
        return layer(x=tokens, k=budget, alpha=temperature)

    assert torch.autograd.gradcheck(
        func=gates, inputs=(x, k, alpha), eps=1e-6, atol=1e-5, rtol=1e-4
    )
    _, sparse = layer(x=x, k=k, alpha=alpha)
    sparse.sum().backward()
    for value in (x, k, alpha, layer.proj.weight, layer.proj.bias):
        assert value.grad is not None
        assert torch.isfinite(input=value.grad).all()
        assert value.grad.abs().sum() > 0
    # Truncated logits remain coupled through the shared LapSum root.
    assert x.grad is not None
    assert x.grad[sparse == 0].abs().sum() > 0


def test_soft_router_native_forward_backward(device: torch.device) -> None:
    torch.manual_seed(seed=10)
    layer = SoftTopKRouter(
        d_model=3, num_experts=4, tau=1.2, hard_threshold_coeff=2.0
    ).to(device=device)
    x = torch.randn(size=(2, 3, 3), device=device, requires_grad=True)
    k = torch.tensor(data=1.2, device=device, requires_grad=True)
    alpha = torch.tensor(data=0.9, device=device, requires_grad=True)
    continuous, sparse = layer(x=x, k=k, alpha=alpha)
    assert continuous.shape == sparse.shape == (2, 3, 4)
    assert continuous.dtype == sparse.dtype == torch.float32
    assert continuous.device == sparse.device == x.device
    torch.testing.assert_close(
        actual=continuous.sum(dim=-1), expected=k.expand(size=(2, 3))
    )
    counts = (sparse != 0).sum(dim=-1)
    assert ((counts >= 1) & (counts <= 3)).all()
    weights = torch.arange(end=4, device=device, dtype=x.dtype)
    (sparse * weights).sum().backward()
    for value in (x, k, alpha, layer.proj.weight, layer.proj.bias):
        assert value.grad is not None
        assert torch.isfinite(input=value.grad).all()
        assert value.grad.abs().sum() > 0


def test_soft_router_layout_and_modes() -> None:
    layer = soft_router(tau=1.2, coeff=2.0)
    p = torch.tensor(
        data=[
            [[0.7, 0.2, 0.08, 0.02], [0.4, 0.35, 0.15, 0.1]],
            [[0.1, 0.15, 0.35, 0.4], [0.02, 0.08, 0.2, 0.7]],
            [[0.25, 0.25, 0.25, 0.25], [0.2, 0.4, 0.2, 0.2]],
        ],
        dtype=torch.float64,
    ).transpose(dim0=0, dim1=1)
    x = inverse_laplace(gates=p).transpose(dim0=0, dim1=1).contiguous()
    x = x.transpose(dim0=0, dim1=1)
    assert not x.is_contiguous()
    k = torch.tensor(data=1.0, dtype=torch.float64)
    alpha = torch.tensor(data=1.0, dtype=torch.float64)
    continuous, sparse = layer(x=x, k=k, alpha=alpha)
    expected = torch.tensor(
        data=[
            [[0.7, 0.0, 0.0, 0.0], [0.4, 0.35, 0.0, 0.0]],
            [[0.0, 0.0, 0.35, 0.4], [0.0, 0.0, 0.0, 0.7]],
            [[0.25, 0.25, 0.0, 0.0], [0.0, 0.4, 0.0, 0.0]],
        ],
        dtype=torch.float64,
    ).transpose(dim0=0, dim1=1)
    assert continuous.shape == sparse.shape == (2, 3, 4)
    torch.testing.assert_close(actual=continuous, expected=p)
    torch.testing.assert_close(actual=sparse, expected=expected)
    layer.eval()
    eval_continuous, eval_sparse = layer(x=x, k=k, alpha=alpha)
    torch.testing.assert_close(actual=eval_continuous, expected=continuous)
    torch.testing.assert_close(actual=eval_sparse, expected=sparse)
    with pytest.raises(expected_exception=ValueError, match="embedding width"):
        layer(x=x[:, :, :3], k=k, alpha=alpha)


def example_router(device: torch.device) -> Top1Router:
    torch.manual_seed(seed=0)
    layer = Top1Router(d_model=2, num_experts=3).to(device=device)
    with torch.no_grad():
        layer.proj.weight.copy_(
            other=torch.tensor(
                data=[[math.log(4.0), 0.0], [0.0, math.log(3.0)], [0.0, 0.0]],
                device=device,
            )
        )
        layer.proj.bias.copy_(
            other=torch.tensor(data=[0.0, 0.0, math.log(2.0)], device=device)
        )
    return layer


def example_tokens(device: torch.device) -> Tensor:
    return torch.tensor(
        data=[[[1.0, 0.0], [0.0, 1.0], [0.0, 0.0]]], device=device
    )


def example_probabilities(device: torch.device) -> Tensor:
    return torch.tensor(
        data=[
            [
                [4 / 7, 1 / 7, 2 / 7],
                [1 / 6, 3 / 6, 2 / 6],
                [1 / 4, 1 / 4, 2 / 4],
            ]
        ],
        device=device,
    )


@pytest.mark.parametrize(argnames="top_k", argvalues=[1, 2, 3])
def test_topk_router_hand_calculated_selection_and_gradients(
    device: torch.device, top_k: int
) -> None:
    torch.manual_seed(seed=0)
    layer = router_module.TopKRouter(d_model=2, num_experts=3, top_k=top_k).to(
        device=device
    )
    layer.proj.load_state_dict(
        state_dict=example_router(device=device).proj.state_dict()
    )
    x = example_tokens(device=device).requires_grad_()
    probabilities, indices, gates = layer(x=x)
    expected_indices = torch.tensor(
        data=[[[0, 2, 1], [1, 2, 0], [2, 0, 1]]], device=device
    )[:, :, :top_k]
    expected_probabilities = example_probabilities(device=device)
    expected_gates = expected_probabilities.gather(
        dim=-1, index=expected_indices
    )

    assert probabilities.shape == (1, 3, 3)
    assert indices.shape == gates.shape == (1, 3, top_k)
    assert indices.dtype == torch.int64
    assert not indices.requires_grad
    torch.testing.assert_close(
        actual=probabilities, expected=expected_probabilities
    )
    torch.testing.assert_close(actual=indices, expected=expected_indices)
    torch.testing.assert_close(actual=gates, expected=expected_gates)
    # Unequal coefficients avoid a constant objective when K equals E.
    coefficients = torch.arange(
        start=1, end=top_k + 1, dtype=x.dtype, device=device
    )
    (gates * coefficients).sum().backward()
    weights = torch.zeros_like(input=expected_probabilities)
    weights.scatter_(
        dim=-1, index=expected_indices, src=coefficients.expand_as(other=gates)
    )
    logits_gradient = expected_probabilities * (
        weights - (weights * expected_probabilities).sum(dim=-1, keepdim=True)
    )
    assert x.grad is not None
    assert layer.proj.weight.grad is not None
    assert layer.proj.bias.grad is not None
    torch.testing.assert_close(
        actual=x.grad, expected=logits_gradient @ layer.proj.weight.detach()
    )
    torch.testing.assert_close(
        actual=layer.proj.weight.grad,
        expected=logits_gradient.reshape(shape=(-1, 3)).T
        @ x.detach().reshape(shape=(-1, 2)),
    )
    torch.testing.assert_close(
        actual=layer.proj.bias.grad, expected=logits_gradient.sum(dim=(0, 1))
    )


@pytest.mark.parametrize(argnames="top_k", argvalues=[1, 2, 4])
def test_topk_router_ties_and_noncontiguous_inputs(
    device: torch.device, top_k: int
) -> None:
    torch.manual_seed(seed=0)
    layer = router_module.TopKRouter(d_model=3, num_experts=4, top_k=top_k).to(
        device=device
    )
    with torch.no_grad():
        layer.proj.weight.zero_()
        layer.proj.bias.zero_()
    x = torch.randn(size=(2, 3, 3), device=device).transpose(dim0=0, dim1=1)
    assert not x.is_contiguous()
    probabilities, indices, gates = layer(x=x)
    assert probabilities.shape == (3, 2, 4)
    assert gates.shape == indices.shape == (3, 2, top_k)
    torch.testing.assert_close(
        actual=indices,
        expected=torch.arange(end=top_k, device=device).expand(
            size=(3, 2, top_k)
        ),
    )
    torch.testing.assert_close(
        actual=gates, expected=torch.full_like(input=gates, fill_value=0.25)
    )


def test_topk_router_rejects_wrong_width(device: torch.device) -> None:
    layer = router_module.TopKRouter(d_model=3, num_experts=4, top_k=2).to(
        device=device
    )
    with pytest.raises(expected_exception=ValueError, match="embedding width"):
        layer(x=torch.zeros(size=(1, 2, 4), device=device))


def test_matches_hand_calculated_probabilities_and_selection(
    device: torch.device,
) -> None:
    layer = example_router(device=device)
    probabilities, indices, gates = layer(x=example_tokens(device=device))

    assert probabilities.shape == (1, 3, 3)
    assert indices.shape == gates.shape == (1, 3)
    assert indices.dtype == torch.int64
    assert probabilities.requires_grad
    assert gates.requires_grad
    # Exponentiated logits are (4, 1, 2), (1, 3, 2) and (1, 1, 2).
    torch.testing.assert_close(
        actual=probabilities, expected=example_probabilities(device=device)
    )
    torch.testing.assert_close(
        actual=indices,
        expected=torch.tensor(data=[[0, 1, 2]], device=device),
    )
    torch.testing.assert_close(
        actual=gates,
        expected=torch.tensor(data=[[4 / 7, 3 / 6, 2 / 4]], device=device),
    )
    assert not indices.requires_grad


def test_top1_partial_ties_select_lowest_expert_index(
    device: torch.device,
) -> None:
    layer = example_router(device=device)
    with torch.no_grad():
        layer.proj.bias.copy_(
            other=torch.tensor(data=[0.0, 2.0, 2.0], device=device)
        )
    x = torch.zeros(size=(2, 3, 2), device=device)

    _, indices, _ = layer(x=x)

    torch.testing.assert_close(
        actual=indices,
        expected=torch.full(
            size=(2, 3), fill_value=1, dtype=torch.int64, device=device
        ),
    )


def test_large_finite_logits_are_stable(device: torch.device) -> None:
    layer = example_router(device=device)
    with torch.no_grad():
        layer.proj.bias.copy_(
            other=torch.tensor(data=[10000.0, 9999.0, -10000.0], device=device)
        )
    probabilities, indices, gates = layer(
        x=torch.zeros(size=(1, 1, 2), device=device)
    )
    selected_probability = 1.0 / (1.0 + math.exp(-1.0))

    assert torch.isfinite(input=probabilities).all()
    torch.testing.assert_close(
        actual=probabilities,
        expected=torch.tensor(
            data=[[[selected_probability, 1.0 - selected_probability, 0.0]]],
            device=device,
        ),
    )
    torch.testing.assert_close(
        actual=indices, expected=torch.zeros_like(input=indices)
    )
    torch.testing.assert_close(
        actual=gates,
        expected=torch.full_like(input=gates, fill_value=selected_probability),
    )


def test_routing_is_deterministic_in_training_and_evaluation(
    device: torch.device,
) -> None:
    layer = example_router(device=device)
    x = example_tokens(device=device)
    expected = layer(x=x)

    for training in (True, False):
        layer.train(mode=training)
        actual = layer(x=x)
        for result, reference in zip(actual, expected, strict=True):
            torch.testing.assert_close(actual=result, expected=reference)


def test_single_expert_has_unit_gates_and_zero_gate_gradients(
    device: torch.device,
) -> None:
    torch.manual_seed(seed=0)
    layer = Top1Router(d_model=2, num_experts=1).to(device=device)
    x = example_tokens(device=device).requires_grad_()

    probabilities, indices, gates = layer(x=x)
    gates.sum().backward()

    torch.testing.assert_close(
        actual=probabilities, expected=torch.ones_like(input=probabilities)
    )
    torch.testing.assert_close(
        actual=indices, expected=torch.zeros_like(input=indices)
    )
    torch.testing.assert_close(
        actual=gates, expected=torch.ones_like(input=gates)
    )
    for parameter in (x, layer.proj.weight, layer.proj.bias):
        assert parameter.grad is not None
        torch.testing.assert_close(
            actual=parameter.grad,
            expected=torch.zeros_like(input=parameter),
        )
