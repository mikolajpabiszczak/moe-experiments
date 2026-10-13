import math
from functools import partial

from torch.optim import Optimizer
from torch.optim.lr_scheduler import LambdaLR, LRScheduler


def cosine_temperature(
    *, alpha_start: float, alpha_end: float, step: int, total_steps: int
) -> float:
    """Return a stateless cosine temperature for an optimizer update.

    Args:
        alpha_start: Validated finite positive initial temperature.
        alpha_end: Validated finite positive final temperature.
        step: Nonnegative zero-based optimizer update index.
        total_steps: Positive number of optimizer updates.

    Returns:
        Temperature with explicit first/last update endpoints; one-update
        and completed schedules use alpha_end.

    Raises:
        ValueError: If step is negative or total_steps is nonpositive.
    """
    if step < 0 or total_steps <= 0:
        raise ValueError("Require nonnegative step and positive total_steps")
    if step >= total_steps - 1:
        return alpha_end
    progress = step / (total_steps - 1)
    return (
        alpha_end
        + (alpha_start - alpha_end)
        * (1.0 + math.cos(math.pi * progress))
        / 2.0
    )


def build_lr_scheduler(
    *,
    optimizer: Optimizer,
    total_steps: int,
    warmup_steps: int,
    min_lr: float,
) -> LRScheduler:
    """Prepare linear warmup and cosine decay for optimizer updates.

    Args:
        optimizer: Optimizer with positive base learning rates. Construct it
            with the original rates before building a scheduler for resumption.
        total_steps: Positive total number of optimizer updates.
        warmup_steps: Number of warmup updates in [0, total_steps).
        min_lr: Validated finite nonnegative absolute minimum, no greater
            than any optimizer parameter group's base learning rate.

    Returns:
        A scheduler preparing the first update's rate immediately. Call its
        step method after each optimizer update. The final update uses min_lr,
        including a one-update schedule, and subsequent rates remain there.
        Restore optimizer and scheduler state after constructing both with
        their original settings.

    Raises:
        ValueError: If the total or warmup update count is invalid.
    """
    if total_steps <= 0:
        raise ValueError("total_steps must be positive")
    if not 0 <= warmup_steps < total_steps:
        raise ValueError("warmup_steps must be in [0, total_steps)")

    def lr_factor(step: int, *, base_lr: float) -> float:
        minimum_factor = min_lr / base_lr
        if step >= total_steps - 1:
            return minimum_factor
        if step < warmup_steps:
            return (step + 1) / warmup_steps
        if warmup_steps > 0:
            progress = (step - warmup_steps + 1) / (total_steps - warmup_steps)
        else:
            progress = step / (total_steps - 1)
        return (
            minimum_factor
            + (1.0 - minimum_factor)
            * (1.0 + math.cos(math.pi * progress))
            / 2.0
        )

    return LambdaLR(
        optimizer=optimizer,
        lr_lambda=[
            partial(lr_factor, base_lr=group["lr"])
            for group in optimizer.param_groups
        ],
    )
