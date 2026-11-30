import math
import subprocess
import sys
from textwrap import dedent

import pytest
import torch
from torch import Tensor

from moe_experiments.models.moe.ffn import MoEFFN
from moe_experiments.models.moe.load_balancing import (
    load_balancing_stats,
)
from moe_experiments.models.moe.router import TopKRouter


def set_router_weights(router: TopKRouter, device: torch.device) -> None:
    with torch.no_grad():
        router.proj.weight.copy_(
            other=torch.tensor(
                data=[[1.0, 0.0], [-1.0, 0.0], [0.0, 0.0]], device=device
            )
        )
        router.proj.bias.copy_(
            other=torch.tensor(data=[0.0, 0.0, -2.0], device=device)
        )


def imbalanced_tokens(device: torch.device) -> Tensor:
    x = torch.randn(size=(2, 3, 2), device=device)
    x[:, :, 0] = torch.tensor(
        data=[[1.0, 2.0, 3.0], [-1.0, -2.0, 4.0]], device=device
    )
    return x


@pytest.mark.parametrize(
    argnames=("probabilities", "indices", "expected"),
    argvalues=[
        (
            [[0.6, 0.3, 0.1], [0.1, 0.6, 0.3], [0.3, 0.1, 0.6]],
            [0, 1, 2],
            1.0,
        ),
        ([[0.8, 0.2], [0.7, 0.3], [0.6, 0.4], [0.3, 0.7]], [0, 0, 0, 1], 1.1),
        ([[0.8, 0.1, 0.1], [0.8, 0.1, 0.1]], [0, 0], 2.4),
        ([[1.0], [1.0]], [0, 0], 1.0),
        ([[1 / 3, 1 / 3, 1 / 3]], [0], 1.0),
    ],
    ids=["balanced", "imbalanced", "concentrated", "single", "uniform"],
)
def test_matches_hand_calculated_loss(
    device: torch.device,
    probabilities: list[list[float]],
    indices: list[int],
    expected: float,
) -> None:
    probability_tensor = torch.tensor(data=[probabilities], device=device)
    loss, _, _ = load_balancing_stats(
        router_probabilities=probability_tensor,
        expert_indices=torch.tensor(data=[indices], device=device).unsqueeze(
            dim=-1
        ),
    )

    assert loss.shape == ()
    assert loss.dtype == probability_tensor.dtype
    assert loss.device == probability_tensor.device
    torch.testing.assert_close(
        actual=loss, expected=torch.tensor(data=expected, device=device)
    )


def test_token_duplication_and_permutation_preserve_loss(
    device: torch.device,
) -> None:
    torch.manual_seed(seed=0)
    router = TopKRouter(d_model=2, num_experts=3, top_k=1).to(device=device)
    probabilities, indices, _ = router(x=imbalanced_tokens(device=device))
    expected, _, _ = load_balancing_stats(
        router_probabilities=probabilities, expert_indices=indices
    )
    order = torch.tensor(data=[2, 0, 1], device=device)

    permuted_loss, _, _ = load_balancing_stats(
        router_probabilities=probabilities[:, order, :],
        expert_indices=indices[:, order],
    )
    doubled_probabilities = torch.cat(
        tensors=(probabilities, probabilities), dim=0
    )  # (2B, L, E)
    doubled_indices = torch.cat(
        tensors=(indices, indices), dim=0
    )  # (2B, L, K)
    duplicated_loss, _, _ = load_balancing_stats(
        router_probabilities=doubled_probabilities,
        expert_indices=doubled_indices,
    )
    torch.testing.assert_close(actual=permuted_loss, expected=expected)
    torch.testing.assert_close(actual=duplicated_loss, expected=expected)


def test_router_gradients_match_analytical_derivative(
    device: torch.device,
) -> None:
    torch.manual_seed(seed=0)
    router = TopKRouter(d_model=2, num_experts=3, top_k=1).to(device=device)
    set_router_weights(router=router, device=device)
    x = imbalanced_tokens(device=device).requires_grad_()
    probabilities, indices, _ = router(x=x)

    loss, _, _ = load_balancing_stats(
        router_probabilities=probabilities, expert_indices=indices
    )
    loss.backward()

    coordinate = x.detach()[:, :, 0]
    exponentials = torch.stack(
        tensors=(
            coordinate.exp(),
            (-coordinate).exp(),
            torch.full_like(input=coordinate, fill_value=math.exp(-2.0)),
        ),
        dim=-1,
    )
    reference_probabilities = exponentials / exponentials.sum(
        dim=-1, keepdim=True
    )
    fractions = torch.tensor(data=[2 / 3, 1 / 3, 0.0], device=device)
    # E/T=3/6; assignment counts are constant in the softmax derivative.
    logits_gradient = (
        0.5
        * reference_probabilities
        * (
            fractions
            - (reference_probabilities * fractions).sum(dim=-1, keepdim=True)
        )
    )

    for value in (x, router.proj.weight, router.proj.bias):
        assert value.grad is not None
        assert torch.isfinite(input=value.grad).all()
        assert value.grad.abs().sum() > 0.0
    torch.testing.assert_close(
        actual=x.grad, expected=logits_gradient @ router.proj.weight.detach()
    )
    torch.testing.assert_close(
        actual=router.proj.weight.grad,
        expected=logits_gradient.reshape(shape=(-1, 3)).T
        @ (x.detach().reshape(shape=(-1, 2))),
    )
    torch.testing.assert_close(
        actual=router.proj.bias.grad,
        expected=logits_gradient.sum(dim=(0, 1)),
    )


def test_overflow_tokens_contribute_auxiliary_router_gradients(
    device: torch.device,
) -> None:
    torch.manual_seed(seed=0)
    layer = MoEFFN(
        d_model=2,
        num_experts=3,
        expert_hidden_dim=4,
        dropout=0.0,
        capacity_factor=0.5,
    ).to(device=device)
    assert isinstance(layer.router, TopKRouter)
    set_router_weights(router=layer.router, device=device)
    x = imbalanced_tokens(device=device).requires_grad_()
    output = layer(x=x)
    # C=1 retains positions 4 and 5; positions 0..3 have zero FFN outputs.
    torch.testing.assert_close(
        actual=output.reshape(shape=(-1, 2))[:4],
        expected=torch.zeros(size=(4, 2), device=device),
    )
    probabilities, indices, _ = layer.router(x=x)
    loss, _, _ = load_balancing_stats(
        router_probabilities=probabilities, expert_indices=indices
    )
    mean_probabilities = probabilities.detach().mean(dim=(0, 1))

    torch.testing.assert_close(
        actual=loss,
        expected=3.0
        * ((2 / 3) * mean_probabilities[0] + (1 / 3) * mean_probabilities[1]),
    )
    loss.backward()

    assert x.grad is not None
    assert (x.grad.reshape(shape=(-1, 2))[:4].abs().sum(dim=-1) > 0.0).all()
    assert layer.router.proj.weight.grad is not None
    assert layer.router.proj.weight.grad.abs().sum() > 0.0
    for parameter in layer.experts.parameters():
        assert parameter.grad is None


def test_balanced_assignments_have_zero_router_gradient(
    device: torch.device,
) -> None:
    torch.manual_seed(seed=0)
    router = TopKRouter(d_model=3, num_experts=3, top_k=1).to(device=device)
    with torch.no_grad():
        router.proj.weight.copy_(other=torch.eye(n=3, device=device))
        router.proj.bias.zero_()
    x = torch.eye(n=3, device=device).unsqueeze(dim=0).requires_grad_()
    probabilities, indices, _ = router(x=x)

    loss, _, _ = load_balancing_stats(
        router_probabilities=probabilities, expert_indices=indices
    )
    loss.backward()

    torch.testing.assert_close(
        actual=loss, expected=torch.tensor(data=1.0, device=device)
    )
    for value in (x, router.proj.weight, router.proj.bias):
        assert value.grad is not None
        torch.testing.assert_close(
            actual=value.grad, expected=torch.zeros_like(input=value)
        )


def test_single_expert_has_zero_router_gradient(device: torch.device) -> None:
    torch.manual_seed(seed=0)
    router = TopKRouter(d_model=2, num_experts=1, top_k=1).to(device=device)
    x = imbalanced_tokens(device=device).requires_grad_()
    probabilities, indices, _ = router(x=x)

    loss, _, _ = load_balancing_stats(
        router_probabilities=probabilities, expert_indices=indices
    )
    loss.backward()

    torch.testing.assert_close(
        actual=loss, expected=torch.tensor(data=1.0, device=device)
    )
    for value in (x, router.proj.weight, router.proj.bias):
        assert value.grad is not None
        torch.testing.assert_close(
            actual=value.grad, expected=torch.zeros_like(input=value)
        )


@pytest.mark.parametrize(
    argnames="shape", argvalues=[(0, 2, 3), (1, 0, 3), (1, 2, 0)]
)
def test_empty_inputs_raise(
    device: torch.device, shape: tuple[int, int, int]
) -> None:
    probabilities = torch.empty(size=shape, device=device)
    indices = torch.zeros(
        size=(*shape[:2], 1), dtype=torch.int64, device=device
    )

    with pytest.raises(expected_exception=ValueError, match="nonempty"):
        load_balancing_stats(
            router_probabilities=probabilities, expert_indices=indices
        )


def test_production_rejects_unsupported_ranks_and_token_shapes(
    device: torch.device,
) -> None:
    # Prefix-only validation accepted extra axes and returned plausible losses.
    # The unified fixed-K contract also rejects rank-2 top-1 indices.
    # A subprocess avoids pytest's annotation hook masking the production bug.
    result = subprocess.run(
        args=[
            sys.executable,
            "-c",
            dedent(
                """\
                import json
                import sys

                import pytest
                import torch

                from moe_experiments.models.moe.load_balancing import (
                    load_balancing_stats,
                )

                device = torch.device(device=sys.argv[1])
                cases = [
                    ((1, 2, 3), (), "rank"),
                    ((1, 2, 3), (1,), "rank"),
                    ((1, 2, 3), (1, 2), "rank"),
                    ((1, 2, 3), (1, 2, 2, 2), "rank"),
                    ((), (1, 2, 1), "rank"),
                    ((1, 2), (1, 2, 1), "rank"),
                    ((1, 2, 2, 3), (1, 2, 1), "rank"),
                    ((1, 2, 3), (1, 1, 1), "matching token shapes"),
                ]
                for probability_shape, index_shape, message in cases:
                    probabilities = torch.full(
                        size=probability_shape, fill_value=1 / 3, device=device
                    )
                    indices = torch.zeros(
                        size=index_shape, dtype=torch.int64, device=device
                    )
                    with pytest.raises(
                        expected_exception=ValueError, match=message
                    ):
                        load_balancing_stats(
                            router_probabilities=probabilities,
                            expert_indices=indices,
                        )
                """
            ),
            str(device),
        ],
        capture_output=True,
        text=True,
        check=False,
    )
    assert result.returncode == 0, result.stdout + result.stderr


@pytest.mark.parametrize(argnames="index", argvalues=[-1, 3])
def test_invalid_expert_indices_raise(
    device: torch.device, index: int
) -> None:
    probabilities = torch.full(size=(1, 1, 3), fill_value=1 / 3, device=device)
    indices = torch.full(
        size=(1, 1, 1), fill_value=index, dtype=torch.int64, device=device
    )

    with pytest.raises(expected_exception=RuntimeError):
        load_balancing_stats(
            router_probabilities=probabilities, expert_indices=indices
        )


@pytest.mark.parametrize(argnames="top_k", argvalues=[2, 3])
def test_topk_balancing_hand_values_and_analytical_gradients(
    device: torch.device, top_k: int
) -> None:
    logits = torch.tensor(
        data=[
            [
                [math.log(0.6), math.log(0.3), math.log(0.1)],
                [math.log(0.2), math.log(0.3), math.log(0.5)],
            ]
        ],
        device=device,
        requires_grad=True,
    )
    probabilities = logits.softmax(dim=-1)
    indices = torch.tensor(data=[[[0, 1, 2], [2, 1, 0]]], device=device)[
        :, :, :top_k
    ]
    fractions = torch.tensor(
        data=[0.25, 0.5, 0.25] if top_k == 2 else [1 / 3] * 3,
        device=device,
    )
    expected_probabilities = torch.tensor(
        data=[[[0.6, 0.3, 0.1], [0.2, 0.3, 0.5]]], device=device
    )
    loss, _, _ = load_balancing_stats(
        router_probabilities=probabilities, expert_indices=indices
    )
    assert loss.shape == ()
    torch.testing.assert_close(
        actual=loss,
        expected=torch.tensor(
            data=0.975 if top_k == 2 else 1.0, device=device
        ),
    )
    loss.backward()
    assert logits.grad is not None
    expected_gradient = (
        1.5
        * expected_probabilities
        * (
            fractions
            - (expected_probabilities * fractions).sum(dim=-1, keepdim=True)
        )
    )
    torch.testing.assert_close(actual=logits.grad, expected=expected_gradient)
    if top_k == 3:
        torch.testing.assert_close(
            actual=logits.grad, expected=torch.zeros_like(input=logits)
        )


def test_topk_balancing_rejects_empty_assignments(
    device: torch.device,
) -> None:
    with pytest.raises(expected_exception=ValueError, match="nonempty"):
        load_balancing_stats(
            router_probabilities=torch.full(
                size=(1, 2, 3), fill_value=1 / 3, device=device
            ),
            expert_indices=torch.empty(
                size=(1, 2, 0), dtype=torch.int64, device=device
            ),
        )


def test_load_balancing_stats_returns_loss_and_detached_statistics(
    device: torch.device,
) -> None:
    logits = torch.tensor(
        data=[
            [
                [math.log(0.6), math.log(0.3), math.log(0.1)],
                [math.log(0.2), math.log(0.3), math.log(0.5)],
            ]
        ],
        device=device,
        requires_grad=True,
    )
    probabilities = logits.softmax(dim=-1)
    indices = torch.tensor(data=[[[0, 1], [2, 1]]], device=device)

    loss, fractions, mean_probabilities = load_balancing_stats(
        router_probabilities=probabilities, expert_indices=indices
    )

    assert loss.shape == ()
    assert fractions.shape == mean_probabilities.shape == (3,)
    assert fractions.dtype == mean_probabilities.dtype == probabilities.dtype
    assert (
        fractions.device == mean_probabilities.device == probabilities.device
    )
    assert not fractions.requires_grad
    assert not mean_probabilities.requires_grad
    assert fractions.grad_fn is None
    assert mean_probabilities.grad_fn is None
    torch.testing.assert_close(
        actual=loss, expected=torch.tensor(data=0.975, device=device)
    )
    torch.testing.assert_close(
        actual=fractions,
        expected=torch.tensor(data=[0.25, 0.5, 0.25], device=device),
    )
    torch.testing.assert_close(
        actual=mean_probabilities,
        expected=torch.tensor(data=[0.4, 0.3, 0.3], device=device),
    )
    loss.backward()
    assert logits.grad is not None
    assert logits.grad.abs().sum() > 0.0
