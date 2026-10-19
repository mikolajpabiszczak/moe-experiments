import math
import subprocess
import sys

import pytest
import torch
from torch import Tensor

from moe_experiments.models.moe.soft_top_k import soft_top_k


def laplace_cdf(x: Tensor) -> Tensor:
    tail = 0.5 * torch.exp(input=-x.abs())
    return torch.where(condition=x > 0, input=1 - tail, other=tail)


def reference(logits: Tensor, k: float, alpha: float) -> Tensor:
    lower = logits.min(dim=-1, keepdim=True).values - 100 * alpha
    upper = logits.max(dim=-1, keepdim=True).values + 100 * alpha
    for _ in range(100):
        midpoint = (lower + upper) / 2
        mass = laplace_cdf(x=(logits - midpoint) / alpha).sum(
            dim=-1, keepdim=True
        )
        lower = torch.where(condition=mass > k, input=midpoint, other=lower)
        upper = torch.where(condition=mass > k, input=upper, other=midpoint)
    return laplace_cdf(x=(logits - (lower + upper) / 2) / alpha)


@pytest.mark.parametrize(argnames="k", argvalues=[0.01, 1.3, 2.0, 3.99])
def test_forward_matches_independent_reference(k: float) -> None:
    logits = torch.tensor(
        data=[[-3.0, 0.0, 0.0, 2.0], [10.0, -10.0, 1.0, -1.0]],
        dtype=torch.float64,
    )
    result = soft_top_k(
        logits=logits,
        k=torch.tensor(data=k, dtype=logits.dtype),
        alpha=torch.tensor(data=0.7, dtype=logits.dtype),
    )
    assert result.shape == logits.shape
    torch.testing.assert_close(
        actual=result,
        expected=reference(logits=logits, k=k, alpha=0.7),
        atol=1e-10,
        rtol=1e-10,
    )


@pytest.mark.parametrize(argnames="ties", argvalues=[False, True])
def test_gradcheck_and_mass_derivatives(ties: bool) -> None:
    logits = torch.tensor(
        data=[[0.2, 0.2 if ties else -1.0, 1.4], [-0.4, 0.3, 1.0]],
        dtype=torch.float64,
        requires_grad=True,
    )
    k = torch.tensor(data=1.3, dtype=logits.dtype, requires_grad=True)
    alpha = torch.tensor(data=0.7, dtype=logits.dtype, requires_grad=True)

    def evaluate(r: Tensor, budget: Tensor, temperature: Tensor) -> Tensor:
        return soft_top_k(logits=r, k=budget, alpha=temperature)

    assert torch.autograd.gradcheck(
        func=evaluate,
        inputs=(logits, k, alpha),
        eps=1e-6,
        atol=1e-5,
        rtol=1e-3,
    )
    gradients = torch.autograd.grad(
        outputs=evaluate(r=logits, budget=k, temperature=alpha).sum(),
        inputs=(logits, k, alpha),
    )
    for actual, expected in zip(
        gradients,
        (
            torch.zeros_like(input=logits),
            k.new_tensor(data=2.0),
            alpha.new_tensor(data=0.0),
        ),
        strict=True,
    ):
        torch.testing.assert_close(
            actual=actual, expected=expected, atol=1e-10, rtol=1e-10
        )


def test_backward_preserves_inputs_and_retained_graph() -> None:
    # Reference backward corrupts inputs/saved tensors on its first traversal.
    logits = torch.tensor(
        data=[[-1.0, 0.2, 1.4]], dtype=torch.float64, requires_grad=True
    )
    k = logits.new_tensor(data=1.3, requires_grad=True)
    alpha = logits.new_tensor(data=0.7, requires_grad=True)
    inputs = (logits, k, alpha)
    snapshots = tuple(value.detach().clone() for value in inputs)
    result = soft_top_k(logits=logits, k=k, alpha=alpha)
    objective = (result * logits.new_tensor(data=[1.0, -2.0, 3.0])).sum()
    first = torch.autograd.grad(
        outputs=objective, inputs=inputs, retain_graph=True
    )
    second = torch.autograd.grad(outputs=objective, inputs=inputs)
    for actual, expected in zip(inputs, snapshots, strict=True):
        torch.testing.assert_close(actual=actual, expected=expected)
    for actual, expected in zip(second, first, strict=True):
        torch.testing.assert_close(actual=actual, expected=expected)


@pytest.mark.parametrize(argnames="k", argvalues=[0.01, 1.3, 2.0, 3.99])
def test_backend_forward_invariants(device: torch.device, k: float) -> None:
    logits = (
        torch.tensor(
            data=[
                [-2.0, -0.5, 0.5, 2.0],
                [0.0, 0.0, 0.0, 0.0],
                [-1000.0, -10.0, 10.0, 1000.0],
            ],
            device=device,
        )
        .T.contiguous()
        .T
    )
    assert not logits.is_contiguous()
    budget = logits.new_tensor(data=k)
    alpha = logits.new_tensor(data=0.7)
    result = soft_top_k(logits=logits, k=budget, alpha=alpha)
    assert result.shape == logits.shape
    assert result.device == logits.device
    assert result.dtype == logits.dtype
    assert torch.isfinite(input=result).all()
    assert ((result >= 0) & (result <= 1)).all()
    torch.testing.assert_close(
        actual=result.sum(dim=-1),
        expected=logits.new_full(size=(3,), fill_value=k),
        atol=1e-5,
        rtol=1e-5,
    )
    torch.testing.assert_close(
        actual=result,
        expected=reference(logits=logits.cpu().double(), k=k, alpha=0.7).to(
            device=device, dtype=logits.dtype
        ),
        atol=1e-5,
        rtol=1e-5,
    )
    torch.testing.assert_close(
        actual=result[1], expected=logits.new_full(size=(4,), fill_value=k / 4)
    )
    permutation = torch.tensor(data=[2, 0, 3, 1], device=device)
    torch.testing.assert_close(
        actual=soft_top_k(
            logits=logits[:, permutation] + 10000.0, k=budget, alpha=alpha
        ),
        expected=result[:, permutation],
        atol=1e-5,
        rtol=1e-5,
    )
    symmetric = soft_top_k(
        logits=logits.new_tensor(data=[[-1.0, 1.0]]),
        k=logits.new_tensor(data=1.0),
        alpha=logits.new_tensor(data=1.0),
    )
    torch.testing.assert_close(
        actual=symmetric,
        expected=logits.new_tensor(
            data=[[0.5 * math.exp(-1), 1 - 0.5 * math.exp(-1)]]
        ),
        atol=1e-5,
        rtol=1e-5,
    )


def test_backend_gradients(device: torch.device) -> None:
    logits = torch.tensor(
        data=[[-1.0, 0.2, 1.4], [-0.4, 0.3, 1.0]],
        device=device,
        requires_grad=True,
    )
    k = logits.new_tensor(data=1.3, requires_grad=True)
    alpha = logits.new_tensor(data=0.7, requires_grad=True)
    coefficients = logits.new_tensor(data=[[1.0, -2.0, 3.0], [2.0, 1.0, -1.0]])
    inputs = (logits, k, alpha)
    directions = (
        logits.new_tensor(data=[[0.3, -0.7, 0.2], [-0.4, 0.6, 1.0]]),
        torch.ones_like(input=k),
        torch.ones_like(input=alpha),
    )

    def objective(values: tuple[Tensor, ...]) -> Tensor:
        r, budget, temperature = values
        return (
            soft_top_k(logits=r, k=budget, alpha=temperature) * coefficients
        ).sum()

    gradients = torch.autograd.grad(
        outputs=objective(values=inputs), inputs=inputs
    )
    cpu_inputs = tuple(
        value.detach().cpu().double().requires_grad_() for value in inputs
    )
    cpu_output = soft_top_k(
        logits=cpu_inputs[0], k=cpu_inputs[1], alpha=cpu_inputs[2]
    )
    expected = torch.autograd.grad(
        outputs=(cpu_output * coefficients.cpu().double()).sum(),
        inputs=cpu_inputs,
    )
    for index, (gradient, cpu_gradient) in enumerate(
        zip(gradients, expected, strict=True)
    ):
        assert torch.isfinite(input=gradient).all()
        torch.testing.assert_close(
            actual=gradient,
            expected=cpu_gradient.to(device=device, dtype=gradient.dtype),
            atol=1e-5,
            rtol=1e-5,
        )
        plus = tuple(
            value.detach() + (1e-3 * directions[i] if i == index else 0)
            for i, value in enumerate(inputs)
        )
        minus = tuple(
            value.detach() - (1e-3 * directions[i] if i == index else 0)
            for i, value in enumerate(inputs)
        )
        finite_difference = (
            objective(values=plus) - objective(values=minus)
        ) / 2e-3
        torch.testing.assert_close(
            actual=(gradient * directions[index]).sum(),
            expected=finite_difference,
            atol=2e-3,
            rtol=2e-2,
        )


def test_soft_top_k_combines_validation_scalar_read() -> None:
    logits = torch.zeros(size=(4, 3))
    k = torch.tensor(data=1.3)
    alpha = torch.tensor(data=0.7)
    with (
        torch.inference_mode(),
        torch.profiler.profile(
            activities=[torch.profiler.ProfilerActivity.CPU]
        ) as profiler,
    ):
        soft_top_k(logits=logits, k=k, alpha=alpha)
    counts = {event.key: event.count for event in profiler.key_averages()}
    # Regression: separate finiteness and range checks read five scalars.
    assert counts.get("aten::item", 0) == 1


def test_runtime_validation_without_import_hook() -> None:
    code = """
import torch
from moe_experiments.models.moe.soft_top_k import soft_top_k
base = torch.zeros(size=(2, 3))
k = torch.tensor(data=1.3)
alpha = torch.tensor(data=0.7)
cases = [
    (base, torch.tensor(data=0.0), alpha),
    (base, torch.tensor(data=3.0), alpha),
    (base, torch.tensor(data=float('nan')), alpha),
    (base, torch.tensor(data=float('inf')), alpha),
    (base, torch.tensor(data=-float('inf')), alpha),
    (base, k, torch.tensor(data=0.0)),
    (base, k, torch.tensor(data=float('nan'))),
    (base, k, torch.tensor(data=float('inf'))),
    (base * float('inf'), k, alpha),
    (base, k.expand(size=(2,)), alpha),
    (base.reshape(shape=(6,)), k, alpha),
    (base[:0], k, alpha),
    (base.to(dtype=torch.int64), k, alpha),
    (base, k.double(), alpha),
    (base, k, alpha.double()),
    (base, k.to(device='meta'), alpha),
]
for logits, budget, temperature in cases:
    try:
        soft_top_k(logits=logits, k=budget, alpha=temperature)
    except ValueError:
        continue
    raise AssertionError('invalid input accepted')
"""
    result = subprocess.run(
        args=[sys.executable, "-c", code],
        capture_output=True,
        text=True,
        check=False,
    )
    assert result.returncode == 0, result.stderr
