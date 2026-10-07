import math

import pytest
import torch
from torch import Tensor

from moe_experiments.models import router as router_module
from moe_experiments.models.router import Top1Router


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


@pytest.mark.parametrize(
    argnames=("batch_size", "num_tokens", "d_model", "num_experts"),
    argvalues=[(1, 1, 4, 1), (2, 5, 8, 3), (3, 2, 6, 4)],
)
def test_output_shapes_and_index_dtype(
    device: torch.device,
    batch_size: int,
    num_tokens: int,
    d_model: int,
    num_experts: int,
) -> None:
    torch.manual_seed(seed=0)
    layer = Top1Router(d_model=d_model, num_experts=num_experts).to(
        device=device
    )
    x = torch.randn(size=(batch_size, num_tokens, d_model), device=device)

    probabilities, indices, gates = layer(x=x)

    assert probabilities.shape == (batch_size, num_tokens, num_experts)
    assert indices.shape == (batch_size, num_tokens)
    assert gates.shape == (batch_size, num_tokens)
    assert indices.dtype == torch.int64
    for value in (probabilities, indices, gates):
        assert value.device == x.device


def test_matches_hand_calculated_probabilities_and_selection(
    device: torch.device,
) -> None:
    layer = example_router(device=device)
    probabilities, indices, gates = layer(x=example_tokens(device=device))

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


@pytest.mark.parametrize(argnames="seed", argvalues=[0, 1, 2])
def test_probabilities_are_normalized(device: torch.device, seed: int) -> None:
    torch.manual_seed(seed=seed)
    layer = Top1Router(d_model=4, num_experts=3).to(device=device)
    x = torch.randn(size=(2, 5, 4), device=device)

    probabilities, _, gates = layer(x=x)

    assert torch.isfinite(input=probabilities).all()
    assert (probabilities >= 0.0).all()
    assert (probabilities <= 1.0).all()
    torch.testing.assert_close(
        actual=probabilities.sum(dim=-1),
        expected=torch.ones(size=(2, 5), device=device),
    )
    assert (gates >= 1 / 3).all()
    assert (gates <= 1.0).all()


@pytest.mark.parametrize(
    argnames=("biases", "selected"),
    argvalues=[([0.0, 0.0, 0.0], 0), ([0.0, 2.0, 2.0], 1)],
)
def test_ties_select_lowest_expert_index(
    device: torch.device, biases: list[float], selected: int
) -> None:
    layer = example_router(device=device)
    with torch.no_grad():
        layer.proj.bias.copy_(other=torch.tensor(data=biases, device=device))
    x = torch.zeros(size=(2, 3, 2), device=device)

    _, indices, _ = layer(x=x)

    torch.testing.assert_close(
        actual=indices,
        expected=torch.full(
            size=(2, 3), fill_value=selected, dtype=torch.int64, device=device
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
        for _ in range(2):
            actual = layer(x=x)
            for result, reference in zip(actual, expected, strict=True):
                torch.testing.assert_close(actual=result, expected=reference)


def test_selected_gate_gradients_match_softmax_derivative(
    device: torch.device,
) -> None:
    layer = example_router(device=device)
    x = example_tokens(device=device).requires_grad_()
    _, _, gates = layer(x=x)
    gates.sum().backward()

    probabilities = example_probabilities(device=device)
    selected = torch.eye(n=3, device=device).unsqueeze(dim=0)
    selected_probabilities = torch.tensor(
        data=[[[4 / 7], [3 / 6], [2 / 4]]], device=device
    )
    # dp_e/dz_j = p_e * (delta_ej - p_j), then apply the linear chain rule.
    logits_gradient = selected_probabilities * (selected - probabilities)
    expected_weight_gradient = logits_gradient.squeeze(dim=0).transpose(
        dim0=0, dim1=1
    ) @ x.detach().squeeze(dim=0)

    for parameter in (x, layer.proj.weight, layer.proj.bias):
        assert parameter.grad is not None
        assert torch.isfinite(input=parameter.grad).all()
        assert parameter.grad.abs().sum() > 0.0
    torch.testing.assert_close(
        actual=x.grad, expected=logits_gradient @ layer.proj.weight.detach()
    )
    torch.testing.assert_close(
        actual=layer.proj.weight.grad, expected=expected_weight_gradient
    )
    torch.testing.assert_close(
        actual=layer.proj.bias.grad,
        expected=logits_gradient.sum(dim=(0, 1)),
    )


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


def test_incompatible_embedding_width_raises(device: torch.device) -> None:
    layer = example_router(device=device)
    x = torch.zeros(size=(1, 3, 4), device=device)

    with pytest.raises(
        expected_exception=ValueError,
        match="Expected embedding width 2, got 4",
    ):
        layer(x=x)
