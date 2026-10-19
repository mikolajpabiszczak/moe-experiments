import math
import subprocess
import sys
from collections.abc import Callable
from copy import deepcopy

import pytest
import torch
from torch import Tensor
from torch.nn import functional as F

from moe_experiments.models.ffn import DenseFFN
from moe_experiments.models.moe.ffn import MoEFFN
from moe_experiments.models.moe.router import SoftTopKRouter
from moe_experiments.models.transformer_block import TransformerBlock


def test_soft_metrics_continuous_entropy_and_capacity(
    device: torch.device,
) -> None:
    torch.manual_seed(seed=17)
    router = SoftTopKRouter(
        d_model=4, num_experts=3, tau=0.5, hard_threshold_coeff=1.0
    )
    layer = MoEFFN(
        d_model=4,
        num_experts=3,
        expert_hidden_dim=7,
        dropout=0.0,
        capacity_factor=0.5,
        soft_router=router,
    ).to(device=device)
    # Controlled real projection produces continuous gates summing to k=1.
    continuous = torch.tensor(
        data=[
            [
                [0.6, 0.3, 0.1],
                [0.2, 0.7, 0.1],
                [0.4, 0.35, 0.25],
                [0.4, 0.35, 0.25],
            ]
        ],
        device=device,
    )
    with torch.no_grad():
        router.proj.bias.zero_()
        router.proj.weight.copy_(
            other=torch.where(
                condition=continuous[0] > 0.5,
                input=-(2 * (1 - continuous[0])).log(),
                other=(continuous[0] * 2).log(),
            ).transpose(dim0=0, dim1=1)
        )
    x = torch.eye(n=4, device=device).unsqueeze(dim=0).requires_grad_()
    k = torch.tensor(data=1.0, device=device, requires_grad=True)
    alpha = torch.tensor(data=1.0, device=device, requires_grad=True)
    sparse = torch.zeros_like(input=continuous)
    sparse[0, 0, 0], sparse[0, 1, 1] = 0.6, 0.7
    sparse[0, 2:, 0] = 0.4
    expected = sparse_reference(layer=layer, x=x, gates=sparse, capacity=1)
    output, metrics = layer.forward_with_soft_metrics(x=x, k=k, alpha=alpha)
    assert output.shape == x.shape
    torch.testing.assert_close(actual=output, expected=expected)
    # Regression: sparse/retained gates erase entropy carried by other experts.
    torch.testing.assert_close(
        actual=metrics.router_entropy,
        expected=-(continuous * continuous.log()).sum(dim=-1).mean(),
    )
    assert metrics.capacity == 1
    assert metrics.token_count == 4
    assert metrics.tokens_dropped.item() == 2
    assert metrics.capacity_overflow.tolist() == [2, 0, 0]
    assert metrics.mean_active_experts.item() == 1.0
    assert metrics.k.item() == 1.0
    for value in (
        metrics.mean_active_experts,
        metrics.k,
        metrics.router_entropy,
        metrics.tokens_dropped,
        metrics.capacity_overflow,
    ):
        assert not value.requires_grad
        assert value.device == x.device
    assert metrics.tokens_dropped.dtype == torch.int64
    assert metrics.capacity_overflow.dtype == torch.int64
    # Entropy uses normalized full gates even when their mass is not one.
    with torch.no_grad():
        k.fill_(value=1.5)
    full, sparse_gates = router(x=x[:, :2], k=k, alpha=alpha)
    _, current = layer.forward_with_soft_metrics(x=x[:, :2], k=k, alpha=alpha)
    probabilities = full / full.sum(dim=-1, keepdim=True)
    torch.testing.assert_close(
        actual=current.router_entropy,
        expected=-(probabilities * probabilities.log()).sum(dim=-1).mean(),
    )
    torch.testing.assert_close(
        actual=current.mean_active_experts,
        expected=(sparse_gates > 0).float().sum(dim=-1).mean(),
    )
    assert current.token_count == 2
    assert current.k.item() == 1.5
    assert metrics.token_count == 4
    assert metrics.k.item() == 1.0


def test_soft_metrics_preserve_dropout_and_task_gradients(
    device: torch.device,
) -> None:
    torch.manual_seed(seed=7)
    layer = MoEFFN(
        d_model=4,
        num_experts=3,
        expert_hidden_dim=7,
        dropout=0.5,
        capacity_factor=0.7,
        soft_router=SoftTopKRouter(
            d_model=4, num_experts=3, tau=0.0, hard_threshold_coeff=2.0
        ),
    ).to(device=device)
    reference = deepcopy(x=layer)
    x = torch.randn(size=(1, 4, 4), device=device, requires_grad=True)
    k = torch.tensor(data=1.2, device=device, requires_grad=True)
    alpha = torch.tensor(data=0.9, device=device, requires_grad=True)
    rx, rk, ra = [
        value.detach().clone().requires_grad_() for value in (x, k, alpha)
    ]
    calls: list[None] = []
    handle = layer.router.register_forward_hook(
        hook=lambda *_: calls.append(None)
    )
    torch.manual_seed(seed=24)
    actual, _ = layer.forward_with_soft_metrics(x=x, k=k, alpha=alpha)
    handle.remove()
    assert len(calls) == 1
    actual_next = torch.rand(size=(4,), device=device)
    torch.manual_seed(seed=24)
    expected = reference.forward_with_soft_routing(x=rx, k=rk, alpha=ra)
    expected_next = torch.rand(size=(4,), device=device)
    assert actual.shape == x.shape
    torch.testing.assert_close(actual=actual, expected=expected)
    torch.testing.assert_close(actual=actual_next, expected=expected_next)
    actual.square().sum().backward()
    expected.square().sum().backward()
    for value, other in zip(
        (x, k, alpha, *layer.parameters()),
        (rx, rk, ra, *reference.parameters()),
        strict=True,
    ):
        if other.grad is None:
            assert value.grad is None
        else:
            assert value.grad is not None
            torch.testing.assert_close(actual=value.grad, expected=other.grad)


def sparse_reference(
    *, layer: MoEFFN, x: Tensor, gates: Tensor, capacity: int
) -> Tensor:
    flat = x.reshape(shape=(-1, x.shape[-1]))
    weights = gates.reshape(shape=(-1, len(layer.experts)))
    retained: set[tuple[int, int]] = set()
    for expert in range(len(layer.experts)):
        requests = [
            token
            for token in range(len(flat))
            if weights[token, expert].detach().item() > 0
        ]
        requests.sort(
            key=lambda token: -weights[token, expert].detach().item()
        )
        retained.update((token, expert) for token in requests[:capacity])
    outputs = []
    for token in range(len(flat)):
        output = flat[token] * 0.0 + weights[token].sum() * 0.0
        for expert in range(len(layer.experts)):
            if (token, expert) in retained:
                output = (
                    output
                    + weights[token, expert]
                    * layer.experts[expert](
                        x=flat[token].reshape(shape=(1, 1, -1))
                    )[0, 0]
                )
        outputs.append(output)
    return torch.stack(tensors=outputs).reshape(shape=x.shape)


def test_variable_dispatch_capacity_and_gradients(
    device: torch.device,
) -> None:
    torch.manual_seed(seed=12)
    layer = make_layer(device=device)
    layer.capacity_factor = 0.6
    reference = deepcopy(x=layer)
    x = (
        torch.randn(size=(3, 2, 4), device=device)
        .transpose(dim0=0, dim1=1)
        .requires_grad_()
    )
    gates = torch.tensor(
        data=[
            [[0.8, 0.2, 0.0], [0.1, 0.7, 0.2], [0.8, 0.0, 0.0]],
            [[0.9, 0.0, 0.0], [0.0, 0.6, 0.0], [0.0, 0.0, 0.0]],
        ],
        device=device,
        requires_grad=True,
    )
    reference_x = x.detach().clone().requires_grad_()
    reference_gates = gates.detach().clone().requires_grad_()
    # Fractional k gives C=2, not the legacy fixed-top-1 capacity C=1.
    expected = sparse_reference(
        layer=reference, x=reference_x, gates=reference_gates, capacity=2
    )
    actual = layer.forward_with_gates(
        x=x, gates=gates, k=torch.tensor(data=1.5, device=device)
    )
    assert actual.shape == x.shape
    torch.testing.assert_close(actual=actual, expected=expected)
    actual.square().sum().backward()
    expected.square().sum().backward()
    for value, expected_value in zip(
        (x, gates, *layer.experts.parameters()),
        (reference_x, reference_gates, *reference.experts.parameters()),
        strict=True,
    ):
        assert value.grad is not None
        assert expected_value.grad is not None
        torch.testing.assert_close(
            actual=value.grad, expected=expected_value.grad
        )


def test_variable_identical_experts_and_zero_requests(
    device: torch.device,
) -> None:
    torch.manual_seed(seed=2)
    layer = make_layer(device=device)
    for index in range(1, len(layer.experts)):
        expert = layer.experts[index]
        expert.load_state_dict(state_dict=layer.experts[0].state_dict())
    x = torch.randn(size=(1, 3, 4), device=device, requires_grad=True)
    gates = torch.tensor(
        data=[[[0.7, 0.0, 0.0], [0.4, 0.3, 0.2], [0.0, 0.0, 0.0]]],
        device=device,
    )
    actual = layer.forward_with_gates(
        x=x, gates=gates, k=torch.tensor(data=1.5, device=device)
    )
    assert actual.shape == x.shape
    torch.testing.assert_close(
        actual=actual,
        expected=gates.sum(dim=-1, keepdim=True) * layer.experts[0](x=x),
    )
    zero = torch.zeros_like(input=gates, requires_grad=True)
    output = layer.forward_with_gates(
        x=x, gates=zero, k=torch.tensor(data=1.5, device=device)
    )
    output.sum().backward()
    torch.testing.assert_close(
        actual=output, expected=torch.zeros_like(input=x)
    )
    assert x.grad is not None
    assert zero.grad is not None
    assert torch.count_nonzero(input=x.grad) == 0
    assert torch.count_nonzero(input=zero.grad) == 0


def test_variable_real_router_gradients(device: torch.device) -> None:
    torch.manual_seed(seed=3)
    layer = make_layer(device=device)
    router = SoftTopKRouter(
        d_model=4, num_experts=3, tau=0.0, hard_threshold_coeff=2.0
    ).to(device=device)
    reference_layer, reference_router = deepcopy(x=layer), deepcopy(x=router)
    x = torch.randn(size=(1, 4, 4), device=device, requires_grad=True)
    k = torch.tensor(data=1.2, device=device, requires_grad=True)
    alpha = torch.tensor(data=0.9, device=device, requires_grad=True)
    rx, rk, ra = [
        value.detach().clone().requires_grad_() for value in (x, k, alpha)
    ]
    _, gates = router(x=x, k=k, alpha=alpha)
    _, reference_gates = reference_router(x=rx, k=rk, alpha=ra)
    actual = layer.forward_with_gates(x=x, gates=gates, k=k)
    expected = sparse_reference(
        layer=reference_layer, x=rx, gates=reference_gates, capacity=5
    )
    assert actual.shape == x.shape
    torch.testing.assert_close(actual=actual, expected=expected)
    actual.square().sum().backward()
    expected.square().sum().backward()
    for value, reference_value in zip(
        (x, k, alpha, *router.parameters()),
        (rx, rk, ra, *reference_router.parameters()),
        strict=True,
    ):
        assert value.grad is not None
        assert reference_value.grad is not None
        torch.testing.assert_close(
            actual=value.grad, expected=reference_value.grad
        )


@pytest.mark.parametrize(argnames="supplied_gates", argvalues=[False, True])
def test_dispatch_outputs_and_graphs_survive_later_forward(
    device: torch.device, supplied_gates: bool
) -> None:
    torch.manual_seed(seed=27)
    layer = MoEFFN(
        d_model=4,
        num_experts=3,
        expert_hidden_dim=7,
        dropout=0.0,
        capacity_factor=0.6,
        top_k=2,
    ).to(device=device)
    reference = deepcopy(x=layer)
    inputs = [
        torch.randn(size=(2, 3, 4), device=device).requires_grad_()
        for _ in range(2)
    ]
    reference_inputs = [
        value.detach().clone().requires_grad_() for value in inputs
    ]
    gates = (
        [
            torch.tensor(
                data=[
                    [[0.8, 0.2, 0.0], [0.1, 0.7, 0.2], [0.8, 0.0, 0.0]],
                    [[0.9, 0.0, 0.0], [0.0, 0.6, 0.4], [0.0, 0.0, 0.0]],
                ],
                device=device,
                requires_grad=True,
            )
            for _ in range(2)
        ]
        if supplied_gates
        else []
    )
    reference_gates = [
        value.detach().clone().requires_grad_() for value in gates
    ]
    originals = [value.detach().clone() for value in (*inputs, *gates)]
    outputs: list[Tensor] = []
    expected_outputs: list[Tensor] = []
    snapshots: list[Tensor] = []
    for index, x in enumerate(inputs):
        if supplied_gates:
            output = layer.forward_with_gates(
                x=x,
                gates=gates[index],
                k=torch.tensor(data=1.5, device=device),
            )
            expected = sparse_reference(
                layer=reference,
                x=reference_inputs[index],
                gates=reference_gates[index],
                capacity=2,
            )
        else:
            output = layer(x=x)
            expected = reference_topk_moe(
                layer=reference, x=reference_inputs[index], top_k=2
            )[0]
        assert output.shape == x.shape
        torch.testing.assert_close(
            actual=output, expected=expected, rtol=1e-5, atol=1e-6
        )
        outputs.append(output)
        expected_outputs.append(expected)
        snapshots.append(output.detach().clone())
        for retained, snapshot in zip(outputs, snapshots, strict=True):
            torch.testing.assert_close(
                actual=retained, expected=snapshot, rtol=0.0, atol=0.0
            )

    torch.stack(
        tensors=[output.square().sum() for output in outputs]
    ).sum().backward()
    torch.stack(
        tensors=[output.square().sum() for output in expected_outputs]
    ).sum().backward()
    for value, other in zip(
        (*inputs, *gates, *layer.parameters()),
        (*reference_inputs, *reference_gates, *reference.parameters()),
        strict=True,
    ):
        if other.grad is None:
            assert value.grad is None
        else:
            assert value.grad is not None
            torch.testing.assert_close(
                actual=value.grad, expected=other.grad, rtol=1e-5, atol=1e-6
            )
    for value, original in zip((*inputs, *gates), originals, strict=True):
        torch.testing.assert_close(
            actual=value, expected=original, rtol=0.0, atol=0.0
        )
    for output, snapshot in zip(outputs, snapshots, strict=True):
        torch.testing.assert_close(
            actual=output, expected=snapshot, rtol=0.0, atol=0.0
        )


def test_variable_rejected_and_unused_gradients(device: torch.device) -> None:
    torch.manual_seed(seed=4)
    layer = make_layer(device=device)
    layer.capacity_factor = 0.5
    x = torch.randn(size=(1, 3, 4), device=device, requires_grad=True)
    gates = torch.tensor(
        data=[[[0.2, 0.0, 0.0], [0.9, 0.0, 0.0], [0.3, 0.0, 0.0]]],
        device=device,
        requires_grad=True,
    )
    output = layer.forward_with_gates(
        x=x, gates=gates, k=torch.tensor(data=1.5, device=device)
    )
    assert output.shape == x.shape
    expected = torch.zeros_like(input=x)
    expected[:, 1:2] = 0.9 * layer.experts[0](x=x[:, 1:2])
    torch.testing.assert_close(actual=output, expected=expected)
    output.sum().backward()
    assert x.grad is not None
    assert gates.grad is not None
    for position in (0, 2):
        assert torch.count_nonzero(input=x.grad[:, position]) == 0
        assert torch.count_nonzero(input=gates.grad[:, position]) == 0
    for index in (1, 2):
        assert all(
            parameter.grad is None
            for parameter in layer.experts[index].parameters()
        )


def test_saturated_fixed_k_requests_remain_selected(
    device: torch.device,
) -> None:
    torch.manual_seed(seed=3)
    layer = MoEFFN(
        d_model=4,
        num_experts=4,
        expert_hidden_dim=7,
        dropout=0.0,
        capacity_factor=0.35,
        top_k=4,
    ).to(device=device)
    with torch.no_grad():
        layer.router.proj.weight.zero_()
        layer.router.proj.bias.copy_(
            other=torch.tensor(
                data=[1000.0, -1000.0, -1000.0, -1000.0], device=device
            )
        )
    x = torch.randn(size=(1, 4, 4), device=device)
    expected, auxiliary, fractions, overflow, dropped = reference_topk_moe(
        layer=layer, x=x, top_k=4
    )
    actual, loss, metrics = layer.forward_with_metrics(x=x)
    torch.testing.assert_close(actual=actual, expected=expected)
    torch.testing.assert_close(actual=loss, expected=auxiliary)
    torch.testing.assert_close(
        actual=metrics.expert_fraction, expected=fractions
    )
    torch.testing.assert_close(
        actual=metrics.capacity_overflow, expected=overflow
    )
    torch.testing.assert_close(actual=metrics.tokens_dropped, expected=dropped)
    actual_gradients = torch.autograd.grad(
        outputs=actual.sum(),
        inputs=tuple(layer.parameters()),
        retain_graph=True,
        allow_unused=True,
    )
    expected_gradients = torch.autograd.grad(
        outputs=expected.sum(),
        inputs=tuple(layer.parameters()),
        allow_unused=True,
    )
    for gradient, expected_gradient in zip(
        actual_gradients, expected_gradients, strict=True
    ):
        if expected_gradient is None:
            assert gradient is None
        else:
            assert gradient is not None
            torch.testing.assert_close(
                actual=gradient, expected=expected_gradient
            )


@pytest.mark.parametrize(
    argnames="invalid",
    argvalues=[
        "negative",
        "nan",
        "budget",
        "budget_nan",
        "budget_inf",
        "dtype",
        "budget_dtype",
        "shape",
        "width",
    ],
)
def test_supplied_gate_values_rejected(invalid: str) -> None:
    layer = make_layer(device=torch.device(device="cpu"))
    x = torch.ones(size=(1, 2, 4))
    gates = torch.ones(size=(1, 2, 3))
    k = torch.tensor(data=1.5)
    if invalid == "negative":
        gates[0, 0, 0] = -1.0
    elif invalid == "nan":
        gates[0, 0, 0] = float("nan")
    elif invalid == "budget":
        k.fill_(value=3.0)
    elif invalid == "budget_nan":
        k.fill_(value=float("nan"))
    elif invalid == "budget_inf":
        k.fill_(value=float("inf"))
    elif invalid == "dtype":
        gates = gates.to(dtype=torch.float64)
    elif invalid == "budget_dtype":
        k = k.to(dtype=torch.float64)
    elif invalid == "shape":
        gates = gates[:, :, :2]
    else:
        x = x[:, :, :3]
    with pytest.raises(
        expected_exception=ValueError,
        match=r"invalid values|dtype/device|shape",
    ):
        layer.forward_with_gates(x=x, gates=gates, k=k)


def make_layer(
    device: torch.device, num_experts: int = 3, dropout: float = 0.0
) -> MoEFFN:
    return MoEFFN(
        d_model=4,
        num_experts=num_experts,
        expert_hidden_dim=7,
        dropout=dropout,
        capacity_factor=float(num_experts),
    ).to(device=device)


def reference_moe(layer: MoEFFN, x: Tensor) -> Tensor:
    return reference_topk_moe(layer=layer, x=x, top_k=1)[0]


def reference_topk_moe(
    *, layer: MoEFFN, x: Tensor, top_k: int
) -> tuple[Tensor, Tensor, Tensor, Tensor, Tensor]:
    flat = x.reshape(shape=(-1, x.shape[-1]))
    num_tokens = flat.shape[0]
    num_experts = len(layer.experts)
    probabilities = F.linear(
        input=flat,
        weight=layer.router.proj.weight,
        bias=layer.router.proj.bias,
    ).softmax(dim=-1)
    choices = [
        sorted(
            range(num_experts),
            key=lambda expert: (
                -float(probabilities[token, expert].detach().item())
            ),
        )[:top_k]
        for token in range(num_tokens)
    ]
    capacity = math.ceil(
        top_k * num_tokens / num_experts * layer.capacity_factor
    )
    retained: set[tuple[int, int]] = set()
    requested = [0] * num_experts
    rejected = [0] * num_experts
    for expert in range(num_experts):
        positions = [
            token for token in range(num_tokens) if expert in choices[token]
        ]
        requested[expert] = len(positions)
        positions.sort(
            key=lambda token: (
                -float(probabilities[token, expert].detach().item())
            )
        )
        retained.update((token, expert) for token in positions[:capacity])
        rejected[expert] = max(0, len(positions) - capacity)
    outputs: list[Tensor] = []
    for token in range(num_tokens):
        output = torch.zeros_like(input=flat[token])
        for expert in choices[token]:
            if (token, expert) in retained:
                transformed = layer.experts[expert](
                    x=flat[token].reshape(shape=(1, 1, -1))
                )
                output = (
                    output + probabilities[token, expert] * transformed[0, 0]
                )
        outputs.append(output)
    fractions = torch.tensor(
        data=requested, dtype=x.dtype, device=x.device
    ) / (top_k * num_tokens)
    auxiliary = num_experts * (fractions * probabilities.mean(dim=0)).sum()
    overflow = torch.tensor(data=rejected, device=x.device)
    dropped = torch.tensor(
        data=sum(
            not any((token, expert) in retained for expert in choices[token])
            for token in range(num_tokens)
        ),
        device=x.device,
    )
    return (
        torch.stack(tensors=outputs).reshape(shape=x.shape),
        auxiliary,
        fractions,
        overflow,
        dropped,
    )


@pytest.mark.parametrize(argnames="top_k", argvalues=[2, 4])
@pytest.mark.parametrize(argnames="capacity_factor", argvalues=[0.35, 4.0])
def test_topk_output_metrics_and_separate_backward_match_reference(
    device: torch.device, top_k: int, capacity_factor: float
) -> None:
    torch.manual_seed(seed=0)
    layer = MoEFFN(
        d_model=4,
        num_experts=4,
        expert_hidden_dim=7,
        dropout=0.0,
        capacity_factor=capacity_factor,
        top_k=top_k,
    ).to(device=device)
    reference = deepcopy(x=layer)
    x = (
        torch.randn(size=(2, 3, 4), device=device)
        .transpose(dim0=0, dim1=1)
        .requires_grad_()
    )
    reference_x = x.detach().clone().requires_grad_()
    expected, loss, fractions, overflow, dropped = reference_topk_moe(
        layer=reference, x=reference_x, top_k=top_k
    )
    actual, auxiliary, metrics = layer.forward_with_metrics(x=x)
    assert actual.shape == x.shape
    assert auxiliary.shape == ()
    assert (
        metrics.expert_fraction.shape
        == metrics.capacity_overflow.shape
        == (4,)
    )
    assert metrics.tokens_dropped.shape == ()
    assert metrics.token_count == 6
    assert metrics.capacity == math.ceil(top_k * 6 / 4 * capacity_factor)
    torch.testing.assert_close(actual=actual, expected=expected)
    torch.testing.assert_close(actual=auxiliary, expected=loss)
    torch.testing.assert_close(
        actual=metrics.expert_fraction, expected=fractions
    )
    torch.testing.assert_close(
        actual=metrics.capacity_overflow, expected=overflow
    )
    torch.testing.assert_close(actual=metrics.tokens_dropped, expected=dropped)
    for value in (
        metrics.expert_fraction,
        metrics.mean_router_prob,
        metrics.router_entropy,
        metrics.tokens_dropped,
        metrics.capacity_overflow,
        metrics.aux_loss,
    ):
        assert not value.requires_grad
        assert value.grad_fn is None
        assert value.device == x.device
    for objective, expected_objective in (
        (actual.square().sum(), expected.square().sum()),
        (auxiliary, loss),
    ):
        gradients = torch.autograd.grad(
            outputs=objective,
            inputs=(x, *layer.parameters()),
            retain_graph=True,
            allow_unused=True,
        )
        expected_gradients = torch.autograd.grad(
            outputs=expected_objective,
            inputs=(reference_x, *reference.parameters()),
            retain_graph=True,
            allow_unused=True,
        )
        for gradient, expected_gradient in zip(
            gradients, expected_gradients, strict=True
        ):
            if expected_gradient is None:
                assert gradient is None
            else:
                assert gradient is not None
                torch.testing.assert_close(
                    actual=gradient, expected=expected_gradient
                )


def test_top2_pooled_capacity_partial_and_fully_dropped_tokens(
    device: torch.device,
) -> None:
    torch.manual_seed(seed=0)
    layer = MoEFFN(
        d_model=4,
        num_experts=3,
        expert_hidden_dim=7,
        dropout=0.0,
        capacity_factor=0.375,
        top_k=2,
    ).to(device=device)
    probabilities = torch.tensor(
        data=[
            [0.6, 0.3, 0.1],
            [0.5, 0.1, 0.4],
            [0.1, 0.7, 0.2],
            [0.2, 0.5, 0.3],
        ],
        device=device,
    )
    with torch.no_grad():
        layer.router.proj.weight.copy_(other=probabilities.log().T)
        layer.router.proj.bias.zero_()
    x = torch.eye(n=4, device=device).unsqueeze(dim=0).requires_grad_()
    expected = torch.stack(
        tensors=[
            0.6 * layer.experts[0](x=x[:, 0:1])[0, 0],
            0.4 * layer.experts[2](x=x[:, 1:2])[0, 0],
            0.7 * layer.experts[1](x=x[:, 2:3])[0, 0],
            torch.zeros(size=(4,), device=device),
        ]
    ).unsqueeze(dim=0)
    output, auxiliary, metrics = layer.forward_with_metrics(x=x)
    assert output.shape == (1, 4, 4)
    assert metrics.capacity == 1
    torch.testing.assert_close(actual=output, expected=expected)
    torch.testing.assert_close(
        actual=metrics.expert_fraction,
        expected=torch.tensor(data=[2 / 8, 3 / 8, 3 / 8], device=device),
    )
    torch.testing.assert_close(
        actual=metrics.mean_router_prob,
        expected=torch.tensor(data=[0.35, 0.4, 0.25], device=device),
    )
    entropy = (
        -sum(
            float(probability) * math.log(float(probability))
            for row in (
                (0.6, 0.3, 0.1),
                (0.5, 0.1, 0.4),
                (0.1, 0.7, 0.2),
                (0.2, 0.5, 0.3),
            )
            for probability in row
        )
        / 4
    )
    torch.testing.assert_close(
        actual=metrics.router_entropy,
        expected=torch.tensor(data=entropy, device=device),
    )
    torch.testing.assert_close(
        actual=auxiliary, expected=torch.tensor(data=0.99375, device=device)
    )
    torch.testing.assert_close(
        actual=metrics.capacity_overflow,
        expected=torch.tensor(data=[1, 2, 2], device=device),
    )
    assert metrics.tokens_dropped.item() == 1
    task_gradient = torch.autograd.grad(
        outputs=output.square().sum(), inputs=x, retain_graph=True
    )[0]
    torch.testing.assert_close(
        actual=task_gradient[:, 3],
        expected=torch.zeros(size=(1, 4), device=device),
    )
    auxiliary_gradient = torch.autograd.grad(outputs=auxiliary, inputs=x)[0]
    assert auxiliary_gradient[:, 3].abs().sum() > 0


@pytest.mark.parametrize(argnames="top_k", argvalues=[2, 4])
def test_topk_identical_experts_follow_raw_gate_formula(
    device: torch.device, top_k: int
) -> None:
    torch.manual_seed(seed=0)
    layer = MoEFFN(
        d_model=4,
        num_experts=4,
        expert_hidden_dim=7,
        dropout=0.0,
        capacity_factor=4.0,
        top_k=top_k,
    ).to(device=device)
    for index in range(1, len(layer.experts)):
        layer.experts[index].load_state_dict(
            state_dict=layer.experts[0].state_dict()
        )
    x = torch.randn(size=(2, 3, 4), device=device)
    probabilities = F.linear(
        input=x, weight=layer.router.proj.weight, bias=layer.router.proj.bias
    ).softmax(dim=-1)
    weights = (
        probabilities.sort(dim=-1, descending=True)
        .values[:, :, :top_k]
        .sum(dim=-1, keepdim=True)
    )
    actual = layer(x=x)
    assert actual.shape == x.shape
    torch.testing.assert_close(
        actual=actual, expected=weights * layer.experts[0](x=x)
    )
    if top_k == 4:
        torch.testing.assert_close(
            actual=actual, expected=layer.experts[0](x=x)
        )


def test_top2_tie_capacity_and_selective_expert_gradients(
    device: torch.device,
) -> None:
    torch.manual_seed(seed=0)
    layer = MoEFFN(
        d_model=4,
        num_experts=4,
        expert_hidden_dim=7,
        dropout=0.0,
        capacity_factor=0.5,
        top_k=2,
    ).to(device=device)
    with torch.no_grad():
        layer.router.proj.weight.zero_()
        layer.router.proj.bias.copy_(
            other=torch.tensor(data=[0.4, 0.3, 0.2, 0.1], device=device).log()
        )
    x = torch.randn(size=(1, 4, 4), device=device, requires_grad=True)
    output, _, metrics = layer.forward_with_metrics(x=x)
    expected_first = 0.4 * layer.experts[0](x=x[:, :1]) + 0.3 * layer.experts[
        1
    ](x=x[:, :1])
    torch.testing.assert_close(actual=output[:, :1], expected=expected_first)
    torch.testing.assert_close(
        actual=output[:, 1:], expected=torch.zeros_like(input=x[:, 1:])
    )
    assert metrics.capacity == 1
    assert metrics.tokens_dropped.item() == 3
    torch.testing.assert_close(
        actual=metrics.capacity_overflow,
        expected=torch.tensor(data=[3, 3, 0, 0], device=device),
    )
    output.square().sum().backward()
    for index in range(2):
        expert = layer.experts[index]
        assert all(
            parameter.grad is not None and parameter.grad.abs().sum() > 0
            for parameter in expert.parameters()
        )
    for index in range(2, len(layer.experts)):
        expert = layer.experts[index]
        assert all(parameter.grad is None for parameter in expert.parameters())
    assert layer.router.proj.bias.grad is not None
    assert layer.router.proj.bias.grad.abs().sum() > 0


@pytest.mark.parametrize(argnames="top_k", argvalues=[2, 3])
def test_topk_forward_paths_preserve_dropout_and_current_metrics(
    device: torch.device, top_k: int
) -> None:
    torch.manual_seed(seed=0)
    layer = MoEFFN(
        d_model=4,
        num_experts=3,
        expert_hidden_dim=7,
        dropout=0.5,
        capacity_factor=0.5,
        top_k=top_k,
    ).to(device=device)
    for count in (4, 7):
        x = torch.randn(size=(1, count, 4), device=device)
        torch.manual_seed(seed=8)
        ordinary = layer(x=x)
        torch.manual_seed(seed=8)
        auxiliary_output, auxiliary = layer.forward_with_aux_loss(x=x)
        torch.manual_seed(seed=8)
        output, metrics_auxiliary, metrics = layer.forward_with_metrics(x=x)
        torch.testing.assert_close(actual=ordinary, expected=output)
        torch.testing.assert_close(actual=auxiliary_output, expected=output)
        torch.testing.assert_close(
            actual=auxiliary, expected=metrics_auxiliary
        )
        torch.testing.assert_close(
            actual=metrics.aux_loss, expected=auxiliary.detach()
        )
        assert metrics.token_count == count
        assert metrics.capacity == math.ceil(top_k * count / 3 * 0.5)
        _, expected_loss, fractions, overflow, dropped = reference_topk_moe(
            layer=layer, x=x, top_k=top_k
        )
        torch.testing.assert_close(
            actual=metrics_auxiliary, expected=expected_loss
        )
        torch.testing.assert_close(
            actual=metrics.expert_fraction, expected=fractions
        )
        torch.testing.assert_close(
            actual=metrics.capacity_overflow, expected=overflow
        )
        torch.testing.assert_close(
            actual=metrics.tokens_dropped, expected=dropped
        )


def test_auxiliary_forward_includes_overflow_and_analytical_gradients(
    device: torch.device,
) -> None:
    torch.manual_seed(seed=0)
    layer = make_layer(device=device)
    layer.capacity_factor = 0.5
    set_interleaved_routing(layer=layer, device=device)
    x = interleaved_tokens(device=device).requires_grad_()
    exponentials = torch.stack(
        tensors=(
            x[:, :, 0].exp(),
            (-x[:, :, 0]).exp(),
            torch.full(size=(2, 3), fill_value=-2.0, device=device).exp(),
        ),
        dim=-1,
    )
    probabilities = exponentials / exponentials.sum(dim=-1, keepdim=True)
    fractions = torch.tensor(data=[0.5, 0.5, 0.0], device=device)
    expected_loss = 3.0 * (probabilities.mean(dim=(0, 1)) * fractions).sum()
    logits_gradient = (
        0.5
        * probabilities.detach()
        * (
            fractions
            - (probabilities.detach() * fractions).sum(dim=-1, keepdim=True)
        )
    )

    output, auxiliary = layer.forward_with_aux_loss(x=x)

    assert output.shape == x.shape
    assert auxiliary.shape == ()
    torch.testing.assert_close(
        actual=output, expected=reference_moe(layer=layer, x=x)
    )
    torch.testing.assert_close(actual=auxiliary, expected=expected_loss)
    auxiliary.backward()
    assert x.grad is not None
    # C=1 retains positions 4 and 5; overflow still has auxiliary gradients.
    assert (x.grad.reshape(shape=(-1, 4))[:4].abs().sum(dim=-1) > 0).all()
    assert layer.router.proj.weight.grad is not None
    assert layer.router.proj.bias.grad is not None
    torch.testing.assert_close(
        actual=x.grad,
        expected=logits_gradient @ layer.router.proj.weight.detach(),
    )
    torch.testing.assert_close(
        actual=layer.router.proj.weight.grad,
        expected=logits_gradient.reshape(shape=(-1, 3)).T
        @ x.detach().reshape(shape=(-1, 4)),
    )
    torch.testing.assert_close(
        actual=layer.router.proj.bias.grad,
        expected=logits_gradient.sum(dim=(0, 1)),
    )
    assert all(
        parameter.grad is None for parameter in layer.experts.parameters()
    )


def set_interleaved_routing(layer: MoEFFN, device: torch.device) -> None:
    with torch.no_grad():
        layer.router.proj.weight.copy_(
            other=torch.tensor(
                data=[
                    [1.0, 0.0, 0.0, 0.0],
                    [-1.0, 0.0, 0.0, 0.0],
                    [0.0, 0.0, 0.0, 0.0],
                ],
                device=device,
            )
        )
        layer.router.proj.bias.copy_(
            other=torch.tensor(data=[0.0, 0.0, -2.0], device=device)
        )


def interleaved_tokens(device: torch.device) -> Tensor:
    x = torch.randn(size=(2, 3, 4), device=device)
    x[:, :, 0] = torch.tensor(
        data=[[2.0, -1.0, 1.0], [-2.0, 3.0, -3.0]], device=device
    )
    return x


@pytest.mark.parametrize(
    argnames=("capacity_factor", "capacity", "overflow", "retained"),
    argvalues=[
        (0.5, 1, [2, 1, 0], [0, 2, 4]),
        (1.0, 2, [1, 0, 0], [0, 1, 2, 3, 4]),
        (3.0, 6, [0, 0, 0], [0, 1, 2, 3, 4, 5]),
    ],
)
def test_metrics_match_hand_calculated_dispatch(
    device: torch.device,
    capacity_factor: float,
    capacity: int,
    overflow: list[int],
    retained: list[int],
) -> None:
    torch.manual_seed(seed=0)
    layer = make_layer(device=device)
    layer.capacity_factor = capacity_factor
    rows = [
        [0.6, 0.3, 0.1],
        [0.6, 0.3, 0.1],
        [0.2, 0.7, 0.1],
        [0.2, 0.7, 0.1],
        [0.2, 0.3, 0.5],
        [0.4, 0.4, 0.2],
    ]
    probabilities = torch.tensor(data=rows, device=device)
    with torch.no_grad():
        layer.router.proj.weight.zero_()
        layer.router.proj.weight[:, :3].copy_(
            other=torch.eye(n=3, device=device)
        )
        layer.router.proj.bias.zero_()
    flat = torch.cat(
        tensors=(
            probabilities.log(),
            torch.zeros(size=(6, 1), device=device),
        ),
        dim=-1,
    )
    x = flat.reshape(shape=(2, 3, 4)).requires_grad_()
    expected = torch.zeros_like(input=flat)
    assignments = [0, 0, 1, 1, 2, 0]
    for position in retained:
        expert = assignments[position]
        expected[position] = (
            probabilities[position, expert]
            * layer.experts[expert](
                x=flat[position : position + 1].unsqueeze(dim=0)
            )[0, 0]
        )
    fractions = torch.tensor(data=[0.5, 1 / 3, 1 / 6], device=device)
    means = torch.tensor(data=[11 / 30, 9 / 20, 11 / 60], device=device)
    entropy = (
        -sum(
            probability * math.log(probability)
            for row in rows
            for probability in row
        )
        / 6
    )
    auxiliary_value = 3 * (0.5 * 11 / 30 + 1 / 3 * 9 / 20 + 1 / 6 * 11 / 60)

    output, auxiliary, metrics = layer.forward_with_metrics(x=x)

    assert output.shape == (2, 3, 4)
    torch.testing.assert_close(
        actual=output, expected=expected.reshape(shape=x.shape)
    )
    assert metrics.token_count == 6
    assert metrics.capacity == capacity
    assert auxiliary.shape == ()
    assert auxiliary.requires_grad
    torch.testing.assert_close(
        actual=auxiliary,
        expected=torch.tensor(data=auxiliary_value, device=device),
    )
    for actual, expected_metric in (
        (metrics.expert_fraction, fractions),
        (metrics.mean_router_prob, means),
        (
            metrics.router_entropy,
            torch.tensor(data=entropy, device=device),
        ),
        (
            metrics.tokens_dropped,
            torch.tensor(data=sum(overflow), device=device),
        ),
        (
            metrics.capacity_overflow,
            torch.tensor(data=overflow, device=device),
        ),
        (
            metrics.aux_loss,
            torch.tensor(data=auxiliary_value, device=device),
        ),
    ):
        assert actual.shape == expected_metric.shape
        assert actual.device == x.device
        assert actual.dtype == expected_metric.dtype
        assert not actual.requires_grad
        assert actual.grad_fn is None
        torch.testing.assert_close(actual=actual, expected=expected_metric)


@pytest.mark.parametrize(argnames="saturated", argvalues=[False, True])
def test_metrics_unused_experts_ties_and_zero_probability_entropy(
    device: torch.device, saturated: bool
) -> None:
    torch.manual_seed(seed=0)
    layer = make_layer(device=device)
    layer.capacity_factor = 0.5
    with torch.no_grad():
        layer.router.proj.weight.zero_()
        layer.router.proj.bias.copy_(
            other=torch.tensor(
                data=[0.0, -1000.0, -1000.0] if saturated else [0.0] * 3,
                device=device,
            )
        )
    x = torch.randn(size=(1, 4, 4), device=device)
    probability = 1.0 if saturated else 1 / 3
    expected = torch.zeros_like(input=x)
    expected[:, :1] = probability * layer.experts[0](x=x[:, :1])

    output, auxiliary, metrics = layer.forward_with_metrics(x=x)

    assert output.shape == x.shape
    torch.testing.assert_close(actual=output, expected=expected)
    torch.testing.assert_close(
        actual=metrics.expert_fraction,
        expected=torch.tensor(data=[1.0, 0.0, 0.0], device=device),
    )
    torch.testing.assert_close(
        actual=metrics.mean_router_prob,
        expected=torch.tensor(
            data=[1.0, 0.0, 0.0] if saturated else [1 / 3] * 3,
            device=device,
        ),
    )
    torch.testing.assert_close(
        actual=metrics.router_entropy,
        expected=torch.tensor(
            data=0.0 if saturated else math.log(3), device=device
        ),
    )
    torch.testing.assert_close(
        actual=metrics.capacity_overflow,
        expected=torch.tensor(data=[3, 0, 0], device=device),
    )
    assert metrics.tokens_dropped.item() == 3
    torch.testing.assert_close(
        actual=auxiliary,
        expected=torch.tensor(data=3.0 if saturated else 1.0, device=device),
    )
    torch.testing.assert_close(actual=metrics.aux_loss, expected=auxiliary)


def test_metrics_repeated_forward_has_no_stale_values(
    device: torch.device,
) -> None:
    torch.manual_seed(seed=0)
    layer = make_layer(device=device)
    layer.capacity_factor = 0.5
    with torch.no_grad():
        layer.router.proj.weight.zero_()
        layer.router.proj.bias.copy_(
            other=torch.tensor(data=[0.6, 0.3, 0.1], device=device).log()
        )
    first_x = torch.randn(size=(1, 6, 4), device=device)
    _, first_auxiliary, first = layer.forward_with_metrics(x=first_x)
    with torch.no_grad():
        layer.router.proj.bias.copy_(
            other=torch.tensor(data=[0.2, 0.3, 0.5], device=device).log()
        )
    second_x = torch.randn(size=(1, 2, 4), device=device)
    layer(x=second_x)
    layer.forward_with_aux_loss(x=second_x)

    _, second_auxiliary, second = layer.forward_with_metrics(x=second_x)

    assert first is not second
    assert (first.token_count, first.capacity) == (6, 1)
    assert (second.token_count, second.capacity) == (2, 1)
    assert first.tokens_dropped.item() == 5
    assert second.tokens_dropped.item() == 1
    for actual, values in (
        (first.expert_fraction, [1.0, 0.0, 0.0]),
        (second.expert_fraction, [0.0, 0.0, 1.0]),
        (first.mean_router_prob, [0.6, 0.3, 0.1]),
        (second.mean_router_prob, [0.2, 0.3, 0.5]),
    ):
        torch.testing.assert_close(
            actual=actual, expected=torch.tensor(data=values, device=device)
        )
    torch.testing.assert_close(
        actual=first.aux_loss,
        expected=torch.tensor(data=1.8, device=device),
    )
    torch.testing.assert_close(
        actual=second.aux_loss,
        expected=torch.tensor(data=1.5, device=device),
    )
    torch.testing.assert_close(
        actual=first_auxiliary.detach(), expected=first.aux_loss
    )
    torch.testing.assert_close(
        actual=second_auxiliary.detach(), expected=second.aux_loss
    )


def test_metrics_preserve_dropout_execution_and_auxiliary_backward(
    device: torch.device,
) -> None:
    torch.manual_seed(seed=0)
    layer = make_layer(device=device, dropout=0.5)
    layer.capacity_factor = 0.5
    reference = deepcopy(x=layer)
    x = torch.randn(size=(2, 5, 4), device=device, requires_grad=True)
    reference_x = x.detach().clone().requires_grad_()
    calls: list[int] = []

    def observe(
        module: torch.nn.Module, inputs: tuple[object, ...], output: object
    ) -> None:
        calls.append(id(module))

    handles = [
        module.register_forward_hook(hook=observe)
        for module in (layer.router, *layer.experts)
    ]
    try:
        torch.manual_seed(seed=5)
        layer(x=x)
        expected_calls = calls.copy()
        calls.clear()
        torch.manual_seed(seed=5)
        auxiliary_output, auxiliary_loss = layer.forward_with_aux_loss(x=x)
        assert calls == expected_calls
        assert calls.count(id(layer.router)) == 1
        calls.clear()
        torch.manual_seed(seed=5)
        output, auxiliary, metrics = layer.forward_with_metrics(x=x)
    finally:
        for handle in handles:
            handle.remove()
    torch.manual_seed(seed=5)
    expected_output, expected_auxiliary = reference.forward_with_aux_loss(
        x=reference_x
    )

    assert calls == expected_calls
    assert calls.count(id(layer.router)) == 1
    assert auxiliary_loss.shape == ()
    torch.testing.assert_close(
        actual=auxiliary_output, expected=output, rtol=0.0, atol=0.0
    )
    torch.testing.assert_close(actual=auxiliary_loss, expected=auxiliary)
    torch.testing.assert_close(
        actual=output, expected=expected_output, rtol=0.0, atol=0.0
    )
    torch.testing.assert_close(actual=auxiliary, expected=expected_auxiliary)
    torch.testing.assert_close(
        actual=metrics.aux_loss, expected=expected_auxiliary.detach()
    )
    (output.square().sum() + 0.01 * auxiliary).backward()
    (expected_output.square().sum() + 0.01 * expected_auxiliary).backward()
    assert x.grad is not None
    assert reference_x.grad is not None
    torch.testing.assert_close(actual=x.grad, expected=reference_x.grad)
    for actual, expected_parameter in zip(
        layer.parameters(), reference.parameters(), strict=True
    ):
        if expected_parameter.grad is None:
            assert actual.grad is None
        else:
            assert actual.grad is not None
            torch.testing.assert_close(
                actual=actual.grad, expected=expected_parameter.grad
            )


def test_metrics_reject_empty_input(device: torch.device) -> None:
    torch.manual_seed(seed=0)
    layer = make_layer(device=device)
    x = torch.empty(size=(1, 0, 4), device=device)

    with pytest.raises(expected_exception=ValueError, match="nonempty"):
        layer.forward_with_metrics(x=x)


@pytest.mark.parametrize(
    argnames=("num_experts", "noncontiguous"),
    argvalues=[(1, False), (3, True)],
)
def test_output_and_backward_match_per_token_reference(
    device: torch.device, num_experts: int, noncontiguous: bool
) -> None:
    torch.manual_seed(seed=0)
    layer = make_layer(device=device, num_experts=num_experts)
    reference_layer = deepcopy(x=layer)
    x = torch.randn(size=(2, 5, 4), device=device)
    if noncontiguous:
        x = x.transpose(dim0=0, dim1=1)
        assert not x.is_contiguous()
    x.requires_grad_()
    reference_x = x.detach().clone().requires_grad_()
    target = torch.randn(size=x.shape, device=device)

    actual = layer(x=x)
    expected = reference_moe(layer=reference_layer, x=reference_x)
    assert actual.shape == x.shape
    assert actual.dtype == x.dtype
    assert actual.device == x.device
    torch.testing.assert_close(actual=actual, expected=expected)
    (actual - target).square().mean().backward()
    (expected - target).square().mean().backward()

    assert x.grad is not None
    assert reference_x.grad is not None
    torch.testing.assert_close(actual=x.grad, expected=reference_x.grad)
    for (name, parameter), (reference_name, reference_parameter) in zip(
        layer.named_parameters(),
        reference_layer.named_parameters(),
        strict=True,
    ):
        assert name == reference_name
        if reference_parameter.grad is None:
            assert parameter.grad is None
        else:
            assert parameter.grad is not None
            torch.testing.assert_close(
                actual=parameter.grad, expected=reference_parameter.grad
            )


def test_identical_experts_follow_raw_gate_formula(
    device: torch.device,
) -> None:
    torch.manual_seed(seed=0)
    layer = make_layer(device=device)
    dense = DenseFFN(d_model=4, ffn_hidden_dim=7, dropout=0.0).to(
        device=device
    )
    for expert in layer.experts:
        expert.load_state_dict(state_dict=dense.state_dict())
    x = torch.randn(size=(2, 5, 4), device=device)
    probabilities = F.linear(
        input=x,
        weight=layer.router.proj.weight,
        bias=layer.router.proj.bias,
    ).softmax(dim=-1)
    selected_probabilities = probabilities.amax(dim=-1, keepdim=True)
    dense_output = dense(x=x)

    output = layer(x=x)

    torch.testing.assert_close(
        actual=output, expected=selected_probabilities * dense_output
    )
    assert not torch.allclose(input=output, other=dense_output)


def test_only_selected_experts_receive_task_loss_gradients(
    device: torch.device,
) -> None:
    torch.manual_seed(seed=0)
    layer = make_layer(device=device)
    set_interleaved_routing(layer=layer, device=device)
    x = interleaved_tokens(device=device).requires_grad_()
    target = torch.randn(size=x.shape, device=device)

    (layer(x=x) - target).square().mean().backward()

    assert x.grad is not None
    assert torch.isfinite(input=x.grad).all()
    assert x.grad.abs().sum() > 0.0
    for index, expert in enumerate(layer.experts):
        for parameter in expert.parameters():
            if index == 2:
                assert parameter.grad is None
            else:
                assert parameter.grad is not None
                assert torch.isfinite(input=parameter.grad).all()
                assert parameter.grad.abs().sum() > 0.0


def test_router_task_loss_gradients_match_analytical_formula(
    device: torch.device,
) -> None:
    torch.manual_seed(seed=0)
    layer = make_layer(device=device)
    set_interleaved_routing(layer=layer, device=device)
    x = interleaved_tokens(device=device)

    layer(x=x).sum().backward()

    selected = torch.tensor(data=[[0, 1, 0], [1, 0, 1]], device=device)
    first_coordinate = x[:, :, 0]
    exponentials = torch.stack(
        tensors=(
            first_coordinate.exp(),
            (-first_coordinate).exp(),
            torch.full_like(input=first_coordinate, fill_value=math.exp(-2.0)),
        ),
        dim=-1,
    )
    probabilities = exponentials / exponentials.sum(dim=-1, keepdim=True)
    # The derivative needs numeric 0/1 indicators: PyTorch rejects bool
    # subtraction, even when the other operand is floating-point.
    selection = (
        torch.arange(end=3, device=device) == selected.unsqueeze(dim=-1)
    ).to(dtype=probabilities.dtype)
    selected_probabilities = (probabilities * selection).sum(
        dim=-1, keepdim=True
    )
    expert_sums = torch.empty(size=(2, 3, 1), device=device)
    with torch.no_grad():
        for batch in range(2):
            for position in range(3):
                index = int(selected[batch, position].item())
                token = x[batch : batch + 1, position : position + 1, :]
                expert_sums[batch, position, 0] = layer.experts[index](
                    x=token
                ).sum()
    # For loss=sum(output), dL/dz_j = sum(expert(x)) * dp_e/dz_j.
    logits_gradient = (
        expert_sums * selected_probabilities * (selection - probabilities)
    )
    expected_weight_gradient = logits_gradient.reshape(shape=(-1, 3)).T @ (
        x.reshape(shape=(-1, 4))
    )

    assert layer.router.proj.weight.grad is not None
    assert layer.router.proj.bias.grad is not None
    assert layer.router.proj.weight.grad.abs().sum() > 0.0
    assert layer.router.proj.bias.grad.abs().sum() > 0.0
    torch.testing.assert_close(
        actual=layer.router.proj.weight.grad, expected=expected_weight_gradient
    )
    torch.testing.assert_close(
        actual=layer.router.proj.bias.grad,
        expected=logits_gradient.sum(dim=(0, 1)),
    )


def test_interleaved_outputs_preserve_token_order(
    device: torch.device,
) -> None:
    torch.manual_seed(seed=0)
    layer = make_layer(device=device)
    set_interleaved_routing(layer=layer, device=device)
    with torch.no_grad():
        for index, expert in enumerate(layer.experts):
            assert isinstance(expert, DenseFFN)
            expert.fc2.weight.zero_()
            expert.fc2.bias.fill_(value=float(index + 1))
    x = interleaved_tokens(device=device)
    coordinate = x[:, :, 0]
    gate = coordinate.abs().exp() / (
        coordinate.exp() + (-coordinate).exp() + math.exp(-2.0)
    )
    expert_values = torch.tensor(
        data=[[1.0, 2.0, 1.0], [2.0, 1.0, 2.0]], device=device
    )
    expected = (gate * expert_values).unsqueeze(dim=-1).expand_as(other=x)

    torch.testing.assert_close(actual=layer(x=x), expected=expected)


def test_token_permutation_equivariance(
    device: torch.device,
) -> None:
    torch.manual_seed(seed=0)
    layer = make_layer(device=device)
    x = torch.randn(size=(2, 5, 4), device=device)
    order = torch.tensor(data=[4, 1, 3, 0, 2], device=device)

    torch.testing.assert_close(
        actual=layer(x=x[:, order, :]), expected=layer(x=x)[:, order, :]
    )


def test_all_tokens_can_use_one_expert_without_dropping(
    device: torch.device,
) -> None:
    torch.manual_seed(seed=0)
    layer = make_layer(device=device, num_experts=4)
    with torch.no_grad():
        layer.router.proj.weight.zero_()
        layer.router.proj.bias.copy_(
            other=torch.tensor(data=[1.0, 0.0, 0.0, 0.0], device=device)
        )
    x = torch.randn(size=(2, 7, 4), device=device)
    gate = math.e / (math.e + 3.0)

    torch.testing.assert_close(
        actual=layer(x=x), expected=gate * layer.experts[0](x=x)
    )


def test_expert_dropout_is_disabled_in_evaluation(
    device: torch.device,
) -> None:
    torch.manual_seed(seed=0)
    layer = make_layer(device=device, dropout=1.0)
    x = torch.randn(size=(2, 5, 4), device=device)

    torch.testing.assert_close(
        actual=layer(x=x), expected=torch.zeros_like(input=x)
    )
    layer.eval()
    expected = reference_moe(layer=layer, x=x)
    assert expected.abs().sum() > 0.0
    torch.testing.assert_close(actual=layer(x=x), expected=expected)


def test_incompatible_embedding_width_raises(device: torch.device) -> None:
    torch.manual_seed(seed=0)
    layer = make_layer(device=device)
    x = torch.zeros(size=(1, 3, 5), device=device)

    with pytest.raises(
        expected_exception=ValueError,
        match="Expected embedding width 4, got 5",
    ):
        layer(x=x)


def set_constant_expert_outputs(layer: MoEFFN) -> None:
    with torch.no_grad():
        for index, expert in enumerate(layer.experts):
            assert isinstance(expert, DenseFFN)
            expert.fc2.weight.zero_()
            expert.fc2.bias.fill_(value=float(index + 1))


@pytest.mark.parametrize(
    argnames=("batch_size", "num_tokens", "factor", "expected_retained"),
    argvalues=[
        (2, 6, 0.5, 2),
        (2, 6, 1.0, 4),
        (2, 6, 1.25, 5),
        (2, 6, 3.0, 12),
        (1, 7, 1.25, 3),
    ],
)
def test_capacity_matches_hand_calculated_counts(
    device: torch.device,
    batch_size: int,
    num_tokens: int,
    factor: float,
    expected_retained: int,
) -> None:
    torch.manual_seed(seed=0)
    layer = MoEFFN(
        d_model=4,
        num_experts=3,
        expert_hidden_dim=7,
        dropout=0.0,
        capacity_factor=factor,
    ).to(device=device)
    set_constant_expert_outputs(layer=layer)
    with torch.no_grad():
        layer.router.proj.weight.zero_()
        layer.router.proj.bias.copy_(
            other=torch.tensor(data=[1.0, 0.0, 0.0], device=device)
        )
    x = torch.randn(size=(batch_size, num_tokens, 4), device=device)
    expected = torch.zeros_like(input=x).reshape(shape=(-1, 4))
    expected[:expected_retained, :] = math.e / (math.e + 2.0)

    output = layer(x=x)

    assert output.shape == x.shape
    torch.testing.assert_close(
        actual=output, expected=expected.reshape(shape=x.shape)
    )
    assert int((output.abs().sum(dim=-1) > 0.0).sum().item()) == (
        expected_retained
    )


@pytest.mark.parametrize(argnames="training", argvalues=[True, False])
def test_capacity_keeps_highest_gates_in_original_positions(
    device: torch.device,
    training: bool,
) -> None:
    torch.manual_seed(seed=0)
    layer = MoEFFN(
        d_model=4,
        num_experts=3,
        expert_hidden_dim=7,
        dropout=0.0,
        capacity_factor=1.0,
    ).to(device=device)
    layer.train(mode=training)
    set_constant_expert_outputs(layer=layer)
    with torch.no_grad():
        layer.router.proj.weight.zero_()
        layer.router.proj.weight[0, 0] = 1.0
        layer.router.proj.bias.zero_()
    x = torch.randn(size=(2, 3, 4), device=device)
    x[:, :, 0] = torch.tensor(
        data=[[0.2, 3.0, 0.5], [2.0, 1.0, 4.0]], device=device
    )
    # C=2: the later gates at positions 5 and 1 beat earlier assignments.
    retained = torch.tensor(
        data=[[False, True, False], [False, False, True]], device=device
    )
    exponentials = x[:, :, 0].exp()
    expected = (
        (retained * exponentials / (exponentials + 2.0))
        .unsqueeze(dim=-1)
        .expand_as(other=x)
    )

    torch.testing.assert_close(actual=layer(x=x), expected=expected)


def test_capacity_ties_use_flattened_order_across_images(
    device: torch.device,
) -> None:
    torch.manual_seed(seed=0)
    layer = MoEFFN(
        d_model=4,
        num_experts=3,
        expert_hidden_dim=7,
        dropout=0.0,
        capacity_factor=1.25,
    ).to(device=device)
    set_constant_expert_outputs(layer=layer)
    with torch.no_grad():
        layer.router.proj.weight.zero_()
        layer.router.proj.bias.copy_(
            other=torch.tensor(data=[1.0, 0.0, 0.0], device=device)
        )
    x = torch.randn(size=(2, 3, 4), device=device)
    # C=ceil(6/3*1.25)=3: ties keep all three tokens of the first image.
    expected = torch.zeros_like(input=x)
    expected[0, :, :] = math.e / (math.e + 2.0)

    torch.testing.assert_close(actual=layer(x=x), expected=expected)


def test_exactly_full_experts_do_not_drop_tokens(device: torch.device) -> None:
    torch.manual_seed(seed=0)
    layer = MoEFFN(
        d_model=4,
        num_experts=3,
        expert_hidden_dim=7,
        dropout=0.0,
        capacity_factor=1.5,
    ).to(device=device)
    set_interleaved_routing(layer=layer, device=device)
    x = interleaved_tokens(device=device)
    # C=3; experts 0 and 1 each have exactly three assigned tokens.
    expected: list[Tensor] = []
    for batch in range(2):
        for position in range(3):
            token = x[batch : batch + 1, position : position + 1, :]
            probabilities = F.linear(
                input=token,
                weight=layer.router.proj.weight,
                bias=layer.router.proj.bias,
            ).softmax(dim=-1)
            selected = 0 if float(token[0, 0, 0].item()) > 0.0 else 1
            expected.append(
                probabilities[0, 0, selected]
                * layer.experts[selected](x=token)
            )

    torch.testing.assert_close(
        actual=layer(x=x),
        expected=torch.cat(tensors=expected, dim=1).reshape(shape=x.shape),
    )


@pytest.mark.parametrize(argnames="noncontiguous", argvalues=[False, True])
def test_capped_output_and_backward_match_per_token_reference(
    device: torch.device,
    noncontiguous: bool,
) -> None:
    torch.manual_seed(seed=0)
    layer = MoEFFN(
        d_model=4,
        num_experts=3,
        expert_hidden_dim=7,
        dropout=0.0,
        capacity_factor=0.5,
    ).to(device=device)
    set_interleaved_routing(layer=layer, device=device)
    reference_layer = deepcopy(x=layer)
    x = interleaved_tokens(device=device)
    if noncontiguous:
        x = x.transpose(dim0=0, dim1=1)
        assert not x.is_contiguous()
    x.requires_grad_()
    reference_x = x.detach().clone().requires_grad_()
    target = torch.randn(size=x.shape, device=device)

    actual = layer(x=x)
    expected = reference_moe(layer=reference_layer, x=reference_x)
    assert actual.shape == x.shape
    torch.testing.assert_close(actual=actual, expected=expected)
    (actual - target).square().mean().backward()
    (expected - target).square().mean().backward()

    assert x.grad is not None
    assert reference_x.grad is not None
    torch.testing.assert_close(actual=x.grad, expected=reference_x.grad)
    for (name, parameter), (reference_name, reference_parameter) in zip(
        layer.named_parameters(),
        reference_layer.named_parameters(),
        strict=True,
    ):
        assert name == reference_name
        if reference_parameter.grad is None:
            assert parameter.grad is None
        else:
            assert parameter.grad is not None
            torch.testing.assert_close(
                actual=parameter.grad, expected=reference_parameter.grad
            )


def test_dropped_tokens_have_zero_ffn_path_input_gradients(
    device: torch.device,
) -> None:
    torch.manual_seed(seed=0)
    layer = MoEFFN(
        d_model=4,
        num_experts=3,
        expert_hidden_dim=7,
        dropout=0.0,
        capacity_factor=0.5,
    ).to(device=device)
    set_interleaved_routing(layer=layer, device=device)
    x = interleaved_tokens(device=device).requires_grad_()

    layer(x=x).sum().backward()

    # C=1 keeps expert 0's position 4 and expert 1's position 5.
    assert x.grad is not None
    flat_gradient = x.grad.reshape(shape=(-1, 4))
    torch.testing.assert_close(
        actual=flat_gradient[:4],
        expected=torch.zeros_like(input=flat_gradient[:4]),
    )
    assert (flat_gradient[4:].abs().sum(dim=-1) > 0.0).all()
    assert layer.router.proj.weight.grad is not None
    assert layer.router.proj.weight.grad.abs().sum() > 0.0


def test_loss_on_dropped_outputs_has_no_task_gradient(
    device: torch.device,
) -> None:
    torch.manual_seed(seed=0)
    layer = MoEFFN(
        d_model=4,
        num_experts=3,
        expert_hidden_dim=7,
        dropout=0.0,
        capacity_factor=0.5,
    ).to(device=device)
    set_interleaved_routing(layer=layer, device=device)
    x = interleaved_tokens(device=device).requires_grad_()

    output = layer(x=x).reshape(shape=(-1, 4))
    torch.testing.assert_close(
        actual=output[:4], expected=torch.zeros_like(input=output[:4])
    )
    output[:4].sum().backward()

    assert x.grad is not None
    torch.testing.assert_close(
        actual=x.grad, expected=torch.zeros_like(input=x)
    )
    for parameter in layer.parameters():
        if parameter.grad is not None:
            torch.testing.assert_close(
                actual=parameter.grad,
                expected=torch.zeros_like(input=parameter),
            )
    for parameter in layer.experts[2].parameters():
        assert parameter.grad is None


def test_dropped_ffn_tokens_preserve_transformer_residual(
    device: torch.device,
) -> None:
    torch.manual_seed(seed=0)
    ffn = MoEFFN(
        d_model=4,
        num_experts=3,
        expert_hidden_dim=7,
        dropout=0.0,
        capacity_factor=0.5,
    ).to(device=device)
    set_constant_expert_outputs(layer=ffn)
    with torch.no_grad():
        ffn.router.proj.weight.zero_()
        ffn.router.proj.bias.copy_(
            other=torch.tensor(data=[1.0, 0.0, 0.0], device=device)
        )
    block = TransformerBlock(
        d_model=4,
        num_heads=1,
        dropout=0.0,
        attention_dropout=0.0,
        ffn=ffn,
    ).to(device=device)
    x = torch.randn(size=(2, 3, 4), device=device)
    after_attention = x + block.attention(x=block.norm1(input=x))
    expected_ffn = torch.zeros_like(input=x)
    # C=1 and equal gates: only the very first token receives an FFN update.
    expected_ffn[0, 0, :] = math.e / (math.e + 2.0)

    torch.testing.assert_close(
        actual=block(x=x), expected=after_attention + expected_ffn
    )


def test_metrics_forward_shares_balancing_statistics_reductions() -> None:
    torch.manual_seed(seed=0)
    layer = MoEFFN(
        d_model=4,
        num_experts=4,
        expert_hidden_dim=7,
        dropout=0.0,
        capacity_factor=1.25,
        top_k=2,
    )
    x = torch.randn(size=(2, 3, 4))
    with torch.inference_mode():
        with torch.profiler.profile(
            activities=[torch.profiler.ProfilerActivity.CPU]
        ) as aux_profiler:
            layer.forward_with_aux_loss(x=x)
        with torch.profiler.profile(
            activities=[torch.profiler.ProfilerActivity.CPU]
        ) as metrics_profiler:
            layer.forward_with_metrics(x=x)
    aux_counts = {
        event.key: event.count for event in aux_profiler.key_averages()
    }
    metrics_counts = {
        event.key: event.count for event in metrics_profiler.key_averages()
    }
    # Regression: forward_with_metrics recomputed E equality scans and mean
    # probabilities instead of reusing load_balancing_stats reductions.
    assert metrics_counts.get("aten::eq", 0) == aux_counts.get("aten::eq", 0)
    assert (
        metrics_counts.get("aten::mean", 0)
        == aux_counts.get("aten::mean", 0) + 1
    )


@pytest.mark.parametrize(argnames="with_metrics", argvalues=[False, True])
def test_soft_routing_rejects_nonfinite_computed_gates(
    with_metrics: bool,
) -> None:
    torch.manual_seed(seed=0)
    router = SoftTopKRouter(
        d_model=2, num_experts=3, tau=0.5, hard_threshold_coeff=1.25
    )
    layer = MoEFFN(
        d_model=2,
        num_experts=3,
        expert_hidden_dim=4,
        dropout=0.0,
        capacity_factor=1.25,
        soft_router=router,
    )
    with torch.no_grad():
        router.proj.weight.copy_(
            other=torch.tensor(
                data=[[0.0, 0.0], [1.0, 0.0], [2.0, 0.0]],
                dtype=torch.float32,
            )
        )
        assert router.proj.bias is not None
        router.proj.bias.zero_()
    x = torch.tensor(data=[[[1.0, 0.0]]], dtype=torch.float32)
    k = torch.tensor(data=1.25, dtype=torch.float32)
    # Regression: finite logits and positive alpha can overflow the solver;
    # NaN gates must be rejected rather than dispatched to expert outputs.
    alpha = torch.tensor(data=1e-45, dtype=torch.float32)
    forward = (
        layer.forward_with_soft_metrics
        if with_metrics
        else layer.forward_with_soft_routing
    )
    with pytest.raises(
        expected_exception=ValueError, match=r"Gates.*invalid values"
    ):
        forward(x=x, k=k, alpha=alpha)


def test_soft_routing_reuses_detached_budget_and_skips_redundant_checks() -> (
    None
):
    torch.manual_seed(seed=0)
    router = SoftTopKRouter(
        d_model=4, num_experts=4, tau=0.5, hard_threshold_coeff=1.25
    )
    layer = MoEFFN(
        d_model=4,
        num_experts=4,
        expert_hidden_dim=7,
        dropout=0.0,
        capacity_factor=1.25,
        soft_router=router,
    )
    x = torch.randn(size=(2, 3, 4))
    k = torch.tensor(data=1.25)
    alpha = torch.tensor(data=0.9)
    _, gates = router(x=x, k=k, alpha=alpha)

    def item_count(*, fn: Callable[[], object]) -> int:
        with (
            torch.inference_mode(),
            torch.profiler.profile(
                activities=[torch.profiler.ProfilerActivity.CPU]
            ) as profiler,
        ):
            fn()
        return {
            event.key: event.count for event in profiler.key_averages()
        }.get("aten::item", 0)

    router_items = item_count(fn=lambda: router(x=x, k=k, alpha=alpha))
    gates_items = item_count(
        fn=lambda: layer.forward_with_gates(x=x, gates=gates, k=k)
    )
    soft_items = item_count(
        fn=lambda: layer.forward_with_soft_routing(x=x, k=k, alpha=alpha)
    )
    metrics_items = item_count(
        fn=lambda: layer.forward_with_soft_metrics(x=x, k=k, alpha=alpha)
    )
    # Reuse validated inputs, but retain one output gate-validity check:
    # finite router inputs can still produce nonfinite gates.
    assert (router_items, gates_items, soft_items, metrics_items) == (
        2,
        2,
        4,
        4,
    )
    # A subprocess avoids pytest's annotation hook intercepting rank-2 tokens.
    code = """
import torch
from moe_experiments.models.moe.ffn import MoEFFN
from moe_experiments.models.moe.router import SoftTopKRouter
router = SoftTopKRouter(
    d_model=4, num_experts=4, tau=0.5, hard_threshold_coeff=1.25
)
layer = MoEFFN(
    d_model=4,
    num_experts=4,
    expert_hidden_dim=7,
    dropout=0.0,
    capacity_factor=1.25,
    soft_router=router,
)
x = torch.zeros(size=(6, 4))
k = torch.tensor(data=1.25)
alpha = torch.tensor(data=0.9)
for forward in (
    layer.forward_with_soft_routing,
    layer.forward_with_soft_metrics,
):
    try:
        forward(x=x, k=k, alpha=alpha)
    except ValueError as error:
        assert "shape" in str(error)
        continue
    raise AssertionError("rank-2 soft tokens accepted")
"""
    result = subprocess.run(
        args=[sys.executable, "-c", code],
        capture_output=True,
        text=True,
        check=False,
    )
    assert result.returncode == 0, result.stderr
