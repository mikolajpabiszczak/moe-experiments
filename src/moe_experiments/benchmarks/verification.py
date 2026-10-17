"""Synthetic objective execution and pre-timing numerical verification."""

from dataclasses import fields

import torch
from jaxtyping import Float
from torch import Tensor

from moe_experiments.benchmarks.workload import Workload, WorkloadResult


def clear_gradients(*, workload: Workload) -> None:
    """Reset module parameter and leaf tensor gradients to ``None``.

    Args:
        workload: Prepared benchmark workload whose gradients are cleared.
    """
    if workload.model is not None:
        workload.model.zero_grad(set_to_none=True)
    for leaf in workload.leaves:
        leaf.grad = None


def objective(
    *, workload: Workload, result: WorkloadResult, aux_loss_weight: float
) -> Float[Tensor, ""]:
    """Compute the nonuniform weighted squared synthetic benchmark objective.

    Args:
        workload: Prepared workload providing the nonuniform output weights.
        result: Forward output tuple ``(output, auxiliary, metrics)``.
        aux_loss_weight: Scalar multiplier for the optional auxiliary loss.

    Returns:
        Scalar differentiable loss tensor shaped ``()``.
    """
    output, auxiliary, _ = result
    loss = (output.square() * workload.weights).mean()
    if auxiliary is not None:
        loss = loss + aux_loss_weight * auxiliary
    return loss


def execute_workload(
    *, workload: Workload, backward: bool, aux_loss_weight: float
) -> WorkloadResult:
    """Run one forward pass and optional backward pass for a workload.

    Args:
        workload: Prepared benchmark workload.
        backward: Whether to construct the objective and backpropagate.
        aux_loss_weight: Scalar multiplier for the optional auxiliary loss.

    Returns:
        Forward output tuple ``(output, auxiliary, metrics)``.
    """
    result = workload.forward()
    if backward:
        objective(
            workload=workload, result=result, aux_loss_weight=aux_loss_weight
        ).backward()
    return result


def verify_workload(
    *, workload: Workload, backward: bool, aux_loss_weight: float
) -> None:
    """Verify output shape, finiteness and expected gradient connectivity.

    Args:
        workload: Prepared benchmark workload to validate before timing.
        backward: Whether to verify objective finiteness and gradient groups.
        aux_loss_weight: Scalar multiplier for the optional auxiliary loss.

    Raises:
        RuntimeError: If outputs, objective or gradients are invalid.
    """
    clear_gradients(workload=workload)
    result = workload.forward()
    outputs = [value for value in result[:2] if value is not None]
    metrics = result[2]
    if metrics is not None:
        outputs.extend(
            value
            for field in fields(class_or_instance=metrics)
            if isinstance(value := getattr(metrics, field.name), Tensor)
        )
    if result[0].shape != workload.weights.shape or not all(
        torch.isfinite(input=value).all().item() for value in outputs
    ):
        raise RuntimeError("Benchmark output has an invalid shape or value")
    if backward:
        loss = objective(
            workload=workload, result=result, aux_loss_weight=aux_loss_weight
        )
        if not torch.isfinite(input=loss).item():
            raise RuntimeError("Benchmark objective is not finite")
        loss.backward()
        parameters = (
            tuple(workload.model.parameters())
            if workload.model is not None
            else ()
        )
        for value in (*parameters, *workload.leaves):
            if (
                value.grad is not None
                and not torch.isfinite(input=value.grad).all().item()
            ):
                raise RuntimeError("Benchmark gradient is not finite")
        for name, values in workload.gradient_groups.items():
            gradients = tuple(
                value.grad for value in values if value.grad is not None
            )
            if not gradients:
                raise RuntimeError(f"Benchmark has no {name} gradient")
            # Constant maps still need a connected, finite gradient; unused
            # experts need not all receive one.
            if name not in workload.zero_gradient_groups and not any(
                (gradient != 0).any().item() for gradient in gradients
            ):
                raise RuntimeError(f"Benchmark has no nonzero {name} gradient")
    clear_gradients(workload=workload)
