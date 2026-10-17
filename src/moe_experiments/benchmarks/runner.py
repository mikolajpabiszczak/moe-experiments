"""Timing, memory snapshots, operator profiling and per-case result rows."""

import math
import statistics
from pathlib import Path
from time import perf_counter

import torch

from moe_experiments.benchmarks.verification import (
    clear_gradients,
    execute_workload,
    objective,
    verify_workload,
)
from moe_experiments.benchmarks.workload import (
    JsonValue,
    Workload,
    prepare_workload,
)
from moe_experiments.config.benchmark import BenchmarkCase, BenchmarkConfig
from moe_experiments.config.experiment import ExperimentConfig


def synchronize(*, device: str) -> None:
    """Synchronize asynchronous device execution when running on MPS.

    Args:
        device: Target PyTorch device name.
    """
    if device == "mps":
        torch.mps.synchronize()


def _memory_snapshot() -> dict[str, JsonValue]:
    torch.mps.synchronize()
    return {
        "current_allocated_memory": torch.mps.current_allocated_memory(),
        "driver_allocated_memory": torch.mps.driver_allocated_memory(),
    }


def measure_memory(
    *,
    workload: Workload,
    device: str,
    backward: bool,
    aux_loss_weight: float,
) -> dict[str, JsonValue]:
    """Capture synchronized retained-memory snapshots around a workload pass.

    Args:
        workload: Prepared benchmark workload.
        device: Target PyTorch device name.
        backward: Whether to record post-backward retained state.
        aux_loss_weight: Scalar multiplier for the optional auxiliary loss.

    Returns:
        JSON-serializable memory observation mapping.
    """
    if device == "cpu":
        return {
            "supported": False,
            "reason": "PyTorch has no equivalent CPU allocator snapshot API.",
            "before": None,
            "after_forward": None,
            "after_backward": None,
        }
    clear_gradients(workload=workload)
    before = _memory_snapshot()
    result = workload.forward()
    after_forward = _memory_snapshot()
    after_backward = None
    if backward:
        loss = objective(
            workload=workload, result=result, aux_loss_weight=aux_loss_weight
        )
        loss.backward()
        after_backward = _memory_snapshot()
    return {
        "supported": True,
        "kind": "Synchronized retained-state snapshots, not peaks.",
        "unit": "bytes",
        "before": before,
        "after_forward": after_forward,
        "after_backward": after_backward,
    }


def _case_settings(
    *,
    case: BenchmarkCase,
    recipe: ExperimentConfig,
    tokens_per_image: int,
) -> dict[str, JsonValue]:
    moe = recipe.model.moe
    settings: dict[str, JsonValue] = {
        "batch_size": recipe.data.batch_size,
        "tokens_per_image": tokens_per_image,
        "d_model": recipe.model.d_model,
        "dtype": "float32",
        "dropout": recipe.model.dropout,
        "diagnostics": case.diagnostics,
        "scenario": case.scenario,
        "temperature": case.temperature,
    }
    if moe is None:
        settings["ffn_hidden_dim"] = recipe.model.ffn_hidden_dim
    else:
        settings.update(
            num_experts=moe.num_experts,
            expert_hidden_dim=moe.expert_hidden_dim,
            capacity_factor=moe.capacity_factor,
            top_k=moe.top_k,
            k_target=moe.k_target,
            aux_loss_weight=moe.aux_loss_weight,
        )
    if case.component == "budgets":
        settings["num_layers"] = recipe.model.num_layers
        assert moe is not None
        settings["learn_k"] = moe.learn_k
    if moe is not None and moe.routing_mode == "soft_moe":
        settings["alpha"] = (
            moe.alpha_end if case.temperature == "end" else moe.alpha_start
        )
    return settings


def run_case(
    *,
    case: BenchmarkCase,
    recipe: ExperimentConfig,
    recipe_path: Path,
    benchmark: BenchmarkConfig,
    mode: str,
) -> dict[str, JsonValue]:
    """Execute verification, warmup, timing, memory and profiling for one mode.

    Args:
        case: Benchmark case definition.
        recipe: Resolved experiment configuration for the case.
        recipe_path: Resolved filesystem path to the recipe YAML file.
        benchmark: Suite-level benchmark configuration.
        mode: Execution mode (``"forward"`` or ``"forward_backward"``).

    Returns:
        JSON-serializable benchmark result row for the case and mode.

    Raises:
        RuntimeError: If verification fails or a timing sample is invalid.
    """
    torch.manual_seed(seed=benchmark.seed)
    backward = mode == "forward_backward"
    workload = prepare_workload(
        case=case, recipe=recipe, device=benchmark.device, backward=backward
    )
    moe = recipe.model.moe
    aux_loss_weight = moe.aux_loss_weight if moe is not None else 0.0
    samples: list[float] = []
    context = torch.enable_grad if backward else torch.inference_mode
    with context():
        verify_workload(
            workload=workload,
            backward=backward,
            aux_loss_weight=aux_loss_weight,
        )
        for _ in range(benchmark.warmup):
            clear_gradients(workload=workload)
            result = execute_workload(
                workload=workload,
                backward=backward,
                aux_loss_weight=aux_loss_weight,
            )
            del result
        for _ in range(benchmark.repetitions):
            clear_gradients(workload=workload)
            synchronize(device=benchmark.device)
            start = perf_counter()
            result = execute_workload(
                workload=workload,
                backward=backward,
                aux_loss_weight=aux_loss_weight,
            )
            synchronize(device=benchmark.device)
            elapsed = (perf_counter() - start) * 1000
            del result
            if not math.isfinite(elapsed) or elapsed <= 0:
                raise RuntimeError(
                    "Benchmark latency must be finite and positive"
                )
            samples.append(elapsed)
        clear_gradients(workload=workload)
        memory = measure_memory(
            workload=workload,
            device=benchmark.device,
            backward=backward,
            aux_loss_weight=aux_loss_weight,
        )
        clear_gradients(workload=workload)
        synchronize(device=benchmark.device)
        # CPU-visible dispatch counts are not MPS kernel timings. Setup,
        # clearing gradients and device synchronization stay outside profiling.
        with torch.profiler.profile(
            activities=[torch.profiler.ProfilerActivity.CPU]
        ) as profiler:
            result = execute_workload(
                workload=workload,
                backward=backward,
                aux_loss_weight=aux_loss_weight,
            )
        synchronize(device=benchmark.device)
        del result
    counts: dict[str, JsonValue] = {
        event.key: event.count for event in profiler.key_averages()
    }
    clear_gradients(workload=workload)
    tokens_per_image = (
        recipe.model.image_size // recipe.model.patch_size
    ) ** 2 + 1
    median = statistics.median(data=samples)
    settings = _case_settings(
        case=case, recipe=recipe, tokens_per_image=tokens_per_image
    )
    latency: dict[str, JsonValue] = {
        "samples": list[JsonValue](samples),
        "median": median,
        "min": min(samples),
        "max": max(samples),
        "stdev": statistics.stdev(data=samples),
    }
    row: dict[str, JsonValue] = {
        "name": case.name,
        "component": case.component,
        "mode": mode,
        "recipe_path": str(recipe_path),
        "recipe": recipe.model_dump(mode="json"),
        "settings": settings,
        "latency_ms": latency,
        "tokens_per_second": (
            None
            if case.component == "budgets"
            else recipe.data.batch_size * tokens_per_image / (median / 1000)
        ),
        "memory": memory,
        "operator_counts": counts,
    }
    if workload.dispatch is not None:
        row["dispatch"] = workload.dispatch
    return row
