import math
from itertools import pairwise

import pytest
import torch
from torch import nn
from torch.optim import AdamW

from moe_experiments.training.schedule import (
    build_lr_scheduler,
    cosine_temperature,
)


@pytest.mark.parametrize(
    argnames=("start", "end", "steps", "expected"),
    argvalues=[
        (
            5.0,
            1.0,
            5,
            [5.0, 3.0 + math.sqrt(2.0), 3.0, 3.0 - math.sqrt(2.0), 1.0, 1.0],
        ),
        (2.0, 2.0, 3, [2.0] * 4),
        (5.0, 1.0, 1, [1.0, 1.0]),
    ],
)
def test_cosine_temperature_values(
    start: float, end: float, steps: int, expected: list[float]
) -> None:
    actual = [
        cosine_temperature(
            alpha_start=start, alpha_end=end, step=step, total_steps=steps
        )
        for step in range(len(expected))
    ]
    assert actual == pytest.approx(expected=expected)


@pytest.mark.parametrize(
    argnames=("step", "total_steps"), argvalues=[(-1, 5), (0, 0), (0, -1)]
)
def test_cosine_temperature_invalid_steps(step: int, total_steps: int) -> None:
    with pytest.raises(expected_exception=ValueError, match="step"):
        cosine_temperature(
            alpha_start=5.0, alpha_end=1.0, step=step, total_steps=total_steps
        )


def make_optimizer(*, device: torch.device, lr: float = 1.0) -> AdamW:
    parameter = nn.Parameter(data=torch.tensor(data=[1.0], device=device))
    return AdamW(
        params=[parameter],
        lr=lr,
        weight_decay=0.0,
        betas=(0.0, 0.0),
        eps=1.0,
    )


@pytest.mark.parametrize(
    argnames=("total_steps", "warmup_steps", "min_lr", "expected"),
    argvalues=[
        (
            6,
            2,
            0.1,
            [
                0.5,
                1.0,
                0.1 + 0.9 * (2.0 + math.sqrt(2.0)) / 4.0,
                0.55,
                0.1 + 0.9 * (2.0 - math.sqrt(2.0)) / 4.0,
                0.1,
            ],
        ),
        (
            5,
            0,
            0.1,
            [
                1.0,
                0.1 + 0.9 * (2.0 + math.sqrt(2.0)) / 4.0,
                0.55,
                0.1 + 0.9 * (2.0 - math.sqrt(2.0)) / 4.0,
                0.1,
            ],
        ),
        (4, 1, 0.1, [1.0, 0.775, 0.325, 0.1]),
        (3, 2, 0.1, [0.5, 1.0, 0.1]),
        (1, 0, 0.1, [0.1]),
        (3, 0, 0.0, [1.0, 0.5, 0.0]),
        (4, 2, 1.0, [0.5, 1.0, 1.0, 1.0]),
    ],
)
def test_actual_update_rates_match_independent_sequences(
    device: torch.device,
    total_steps: int,
    warmup_steps: int,
    min_lr: float,
    expected: list[float],
) -> None:
    optimizer = make_optimizer(device=device)
    scheduler = build_lr_scheduler(
        optimizer=optimizer,
        total_steps=total_steps,
        warmup_steps=warmup_steps,
        min_lr=min_lr,
    )
    actual: list[float] = []
    for _ in range(total_steps):
        actual.append(optimizer.param_groups[0]["lr"])
        optimizer.step()
        scheduler.step()

    torch.testing.assert_close(
        actual=torch.tensor(data=actual, device=device),
        expected=torch.tensor(data=expected, device=device),
    )
    assert actual[-1] == min_lr


def test_warmup_peak_and_monotonic_phases(device: torch.device) -> None:
    optimizer = make_optimizer(device=device)
    scheduler = build_lr_scheduler(
        optimizer=optimizer,
        total_steps=12,
        warmup_steps=4,
        min_lr=0.1,
    )
    rates: list[float] = []
    for _ in range(12):
        rates.append(optimizer.param_groups[0]["lr"])
        optimizer.step()
        scheduler.step()

    assert rates[0] == 0.25
    assert rates[3] == 1.0
    assert all(left < right for left, right in pairwise(rates[:4]))
    assert all(left > right for left, right in pairwise(rates[3:]))
    assert rates[-1] == 0.1


def test_parameter_update_uses_prepared_rate(device: torch.device) -> None:
    optimizer = make_optimizer(device=device)
    parameter = optimizer.param_groups[0]["params"][0]
    scheduler = build_lr_scheduler(
        optimizer=optimizer,
        total_steps=4,
        warmup_steps=2,
        min_lr=0.1,
    )
    # With betas=0, gradient=1 and eps=1, AdamW subtracts lr / 2.
    expected_values = [0.75, 0.25, -0.025, -0.075]
    for expected in expected_values:
        parameter.grad = torch.ones_like(input=parameter)
        optimizer.step()
        scheduler.step()
        torch.testing.assert_close(
            actual=parameter.detach(),
            expected=torch.tensor(data=[expected], device=device),
        )


@pytest.mark.parametrize(argnames="completed", argvalues=[1, 2, 4, 5])
def test_resumption_preserves_remaining_rates(
    device: torch.device, completed: int
) -> None:
    optimizer = make_optimizer(device=device)
    scheduler = build_lr_scheduler(
        optimizer=optimizer,
        total_steps=6,
        warmup_steps=2,
        min_lr=0.1,
    )
    for _ in range(completed):
        optimizer.step()
        scheduler.step()

    restored_optimizer = make_optimizer(device=device)
    restored_scheduler = build_lr_scheduler(
        optimizer=restored_optimizer,
        total_steps=6,
        warmup_steps=2,
        min_lr=0.1,
    )
    restored_optimizer.load_state_dict(state_dict=optimizer.state_dict())
    restored_scheduler.load_state_dict(state_dict=scheduler.state_dict())
    for _ in range(6 - completed):
        assert (
            restored_optimizer.param_groups[0]["lr"]
            == (optimizer.param_groups[0]["lr"])
        )
        optimizer.step()
        scheduler.step()
        restored_optimizer.step()
        restored_scheduler.step()

    assert restored_optimizer.param_groups[0]["lr"] == 0.1


def test_completed_schedule_holds_minimum(device: torch.device) -> None:
    optimizer = make_optimizer(device=device)
    scheduler = build_lr_scheduler(
        optimizer=optimizer,
        total_steps=3,
        warmup_steps=1,
        min_lr=0.1,
    )
    for _ in range(3):
        optimizer.step()
        scheduler.step()
    for _ in range(5):
        assert optimizer.param_groups[0]["lr"] == 0.1
        optimizer.step()
        scheduler.step()


@pytest.mark.parametrize(
    argnames=("total_steps", "warmup_steps"),
    argvalues=[(0, 0), (-1, 0), (3, -1), (3, 3), (3, 4)],
)
def test_invalid_update_counts_fail(
    device: torch.device, total_steps: int, warmup_steps: int
) -> None:
    optimizer = make_optimizer(device=device)

    with pytest.raises(expected_exception=ValueError, match="steps"):
        build_lr_scheduler(
            optimizer=optimizer,
            total_steps=total_steps,
            warmup_steps=warmup_steps,
            min_lr=0.1,
        )
