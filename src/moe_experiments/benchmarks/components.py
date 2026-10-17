"""Synthetic component workloads with separate timing and instrumentation."""

import json
import math
import os
import platform
import statistics
import subprocess
from collections.abc import Callable
from dataclasses import dataclass, fields
from importlib.metadata import version
from pathlib import Path
from time import perf_counter
from typing import Annotated

import torch
import typer
from jaxtyping import Float
from torch import Tensor, nn

from moe_experiments.config.benchmark import (
    BenchmarkCase,
    BenchmarkConfig,
    load_benchmark_config,
)
from moe_experiments.config.experiment import ExperimentConfig
from moe_experiments.config.loader import load_config
from moe_experiments.metrics.routing import RoutingMetrics, SoftRoutingMetrics
from moe_experiments.models.ffn import DenseFFN
from moe_experiments.models.moe import MoEFFN
from moe_experiments.models.router import SoftTopKRouter, TopKRouter
from moe_experiments.models.soft_top_k import soft_top_k
from moe_experiments.models.vit import ViT

type JsonValue = (
    str | int | float | bool | list[JsonValue] | dict[str, JsonValue] | None
)
type _Result = tuple[
    Float[Tensor, "*output"],
    Float[Tensor, ""] | None,
    RoutingMetrics | SoftRoutingMetrics | None,
]


@dataclass
class _Workload:
    forward: Callable[[], _Result]
    model: nn.Module | None
    leaves: tuple[Tensor, ...]
    gradient_groups: dict[str, tuple[Tensor, ...]]
    zero_gradient_groups: frozenset[str]
    weights: Float[Tensor, "*output"]
    dispatch: dict[str, JsonValue] | None


def _validate_recipe(*, case: BenchmarkCase, recipe: ExperimentConfig) -> None:
    moe = recipe.model.moe
    soft = moe is not None and moe.routing_mode == "soft_moe"
    if case.component == "dense_ffn":
        if moe is not None:
            raise ValueError(f"{case.name}: dense_ffn requires a dense recipe")
    elif moe is None:
        raise ValueError(f"{case.name}: component requires a MoE recipe")
    if case.component in ("soft_top_k", "budgets") and not soft:
        raise ValueError(f"{case.name}: component requires a soft recipe")
    if case.temperature == "end" and not soft:
        raise ValueError(f"{case.name}: end temperature requires soft routing")
    if soft and case.diagnostics == "aux":
        raise ValueError(f"{case.name}: soft FFNs have no auxiliary loss")
    if (
        case.component == "budgets"
        and moe is not None
        and not moe.learn_k
        and "forward_backward" in case.modes
    ):
        raise ValueError(f"{case.name}: fixed allocation has no backward")
    if (
        case.component == "dispatch"
        and moe is not None
        and not soft
        and moe.top_k == moe.num_experts
    ):
        raise ValueError(
            f"{case.name}: supplied-gate dispatch requires a budget below E"
        )


def _git_output(*, repository: Path, arguments: list[str]) -> str:
    return subprocess.run(
        args=["git", "--no-pager", "-C", str(repository), *arguments],
        check=True,
        capture_output=True,
        text=True,
    ).stdout.strip()


def _synchronize(*, device: str) -> None:
    if device == "mps":
        torch.mps.synchronize()


def _controlled_gates(
    *,
    batch_size: int,
    tokens_per_image: int,
    num_experts: int,
    budget: float,
    capacity_factor: float,
    scenario: str,
    device: str,
    backward: bool,
) -> tuple[Float[Tensor, "B L E"], dict[str, JsonValue]]:
    tokens = batch_size * tokens_per_image
    choices = math.ceil(budget)
    if scenario == "overloaded":
        indices = torch.arange(end=choices).expand(
            size=(tokens, choices)
        )  # (T, K), the same distinct experts for every token
    else:
        # Cycling assignments distributes requests evenly, without duplicates
        # within a token; equal gates exercise stable capacity tie handling.
        indices = (
            torch.arange(end=tokens * choices).reshape(shape=(tokens, choices))
            % num_experts
        )  # (T, K)
    gates = torch.zeros(size=(tokens, num_experts), dtype=torch.float32)
    gates.scatter_(dim=1, index=indices, value=1.0 / choices)
    requests = torch.bincount(
        input=indices.reshape(shape=(-1,)), minlength=num_experts
    )  # (E,)
    capacity = math.ceil(budget * tokens / num_experts * capacity_factor)
    requested = tokens * choices
    retained = int(requests.clamp(max=capacity).sum().item())
    gates = gates.reshape(
        shape=(batch_size, tokens_per_image, num_experts)
    ).to(device=device)  # (B, L, E)
    gates.requires_grad = backward
    return (
        gates,
        {
            "requested": requested,
            "retained": retained,
            "overflow": requested - retained,
        },
    )


def _prepare_workload(
    *,
    case: BenchmarkCase,
    recipe: ExperimentConfig,
    device: str,
    backward: bool,
) -> _Workload:
    model = recipe.model
    moe = model.moe
    tokens_per_image = (model.image_size // model.patch_size) ** 2 + 1
    shape = (recipe.data.batch_size, tokens_per_image, model.d_model)
    module: nn.Module | None = None
    leaves: tuple[Tensor, ...] = ()
    groups: dict[str, tuple[Tensor, ...]] = {}
    zero_groups: set[str] = set()
    dispatch: dict[str, JsonValue] | None = None
    if case.component == "budgets":
        assert moe is not None
        vit = ViT(
            image_size=model.image_size,
            patch_size=model.patch_size,
            in_channels=model.in_channels,
            num_classes=model.num_classes,
            d_model=model.d_model,
            num_layers=model.num_layers,
            num_heads=model.num_heads,
            ffn_hidden_dim=model.ffn_hidden_dim,
            dropout=model.dropout,
            attention_dropout=model.attention_dropout,
            cls_init_std=model.cls_init_std,
            num_experts=moe.num_experts,
            expert_hidden_dim=moe.expert_hidden_dim,
            capacity_factor=moe.capacity_factor,
            top_k=moe.top_k,
            k_target=moe.k_target,
            learn_k=moe.learn_k,
            tau=moe.tau,
            hard_threshold_coeff=moe.hard_threshold_coeff,
        )
        module = vit
        if moe.learn_k:
            groups["eta"] = tuple(
                router.eta
                for router in vit.modules()
                if isinstance(router, SoftTopKRouter)
                and router.eta is not None
            )
            if moe.k_target == 1.0 or model.num_layers == 1:
                zero_groups.add("eta")

        def forward() -> _Result:
            return vit.layer_expert_budgets(), None, None

        output_shape = (model.num_layers,)
    else:
        input_shape = (
            (shape[0] * shape[1], moe.num_experts)
            if case.component == "soft_top_k" and moe is not None
            else shape
        )
        x = torch.randn(size=input_shape, dtype=torch.float32).to(
            device=device
        )
        x.requires_grad = backward
        leaves = (x,)
        groups["input"] = (x,)
        output_shape = shape
        if case.component == "dense_ffn":
            dense = DenseFFN(
                d_model=model.d_model,
                ffn_hidden_dim=model.ffn_hidden_dim,
                dropout=model.dropout,
            )
            module = dense

            def forward() -> _Result:
                return dense(x=x), None, None
        else:
            assert moe is not None
            soft = moe.routing_mode == "soft_moe"
            budget = moe.k_target if soft else float(moe.top_k)
            assert budget is not None
            k = torch.tensor(data=budget, dtype=torch.float32, device=device)
            alpha_value = (
                moe.alpha_end if case.temperature == "end" else moe.alpha_start
            )
            soft_router: SoftTopKRouter | None = None
            if soft and case.component != "dispatch":
                assert alpha_value is not None
                k.requires_grad = backward
                alpha = torch.tensor(
                    data=alpha_value,
                    dtype=torch.float32,
                    device=device,
                    requires_grad=backward,
                )
                leaves += (k, alpha)
                groups["budget"] = (k,)
                groups["temperature"] = (alpha,)
                if moe.num_experts == 1:
                    zero_groups.add("temperature")
                if case.component != "soft_top_k":
                    assert moe.tau is not None
                    assert moe.hard_threshold_coeff is not None
                    soft_router = SoftTopKRouter(
                        d_model=model.d_model,
                        num_experts=moe.num_experts,
                        tau=moe.tau,
                        hard_threshold_coeff=moe.hard_threshold_coeff,
                    )
            if case.component == "soft_top_k":
                if moe.num_experts == 1:
                    zero_groups.add("input")

                def forward() -> _Result:
                    return soft_top_k(logits=x, k=k, alpha=alpha), None, None

                output_shape = input_shape
            elif case.component == "router":
                if moe.num_experts == 1:
                    # A single gate equals 1 or k, constant in logits.
                    zero_groups.update(("input", "parameters"))
                if soft_router is not None:
                    module = soft_router

                    def forward() -> _Result:
                        assert soft_router is not None
                        return (
                            soft_router(x=x, k=k, alpha=alpha)[1],
                            None,
                            None,
                        )

                    output_shape = (*shape[:2], moe.num_experts)
                else:
                    router = TopKRouter(
                        d_model=model.d_model,
                        num_experts=moe.num_experts,
                        top_k=moe.top_k,
                    )
                    module = router

                    def forward() -> _Result:
                        return router(x=x)[2], None, None

                    output_shape = (*shape[:2], moe.top_k)
            else:
                ffn = MoEFFN(
                    d_model=model.d_model,
                    num_experts=moe.num_experts,
                    expert_hidden_dim=moe.expert_hidden_dim,
                    dropout=model.dropout,
                    capacity_factor=moe.capacity_factor,
                    top_k=moe.top_k,
                    soft_router=soft_router,
                )
                module = ffn
                groups["experts"] = tuple(ffn.experts.parameters())
                if case.component == "dispatch":
                    gates, dispatch = _controlled_gates(
                        batch_size=shape[0],
                        tokens_per_image=shape[1],
                        num_experts=moe.num_experts,
                        budget=k.item(),
                        capacity_factor=moe.capacity_factor,
                        scenario=case.scenario,
                        device=device,
                        backward=backward,
                    )
                    leaves += (gates,)
                    groups["supplied gates"] = (gates,)

                    def forward() -> _Result:
                        return (
                            ffn.forward_with_gates(x=x, gates=gates, k=k),
                            None,
                            None,
                        )

                elif soft:
                    if case.diagnostics == "metrics":

                        def forward() -> _Result:
                            output, metrics = ffn.forward_with_soft_metrics(
                                x=x, k=k, alpha=alpha
                            )
                            return output, None, metrics

                    else:

                        def forward() -> _Result:
                            return (
                                ffn.forward_with_soft_routing(
                                    x=x, k=k, alpha=alpha
                                ),
                                None,
                                None,
                            )

                elif case.diagnostics == "metrics":

                    def forward() -> _Result:
                        return ffn.forward_with_metrics(x=x)

                elif case.diagnostics == "aux":

                    def forward() -> _Result:
                        output, auxiliary = ffn.forward_with_aux_loss(x=x)
                        return output, auxiliary, None

                else:

                    def forward() -> _Result:
                        return ffn(x=x), None, None

                if case.component != "dispatch":
                    groups["router"] = tuple(ffn.router.proj.parameters())
                    if moe.num_experts == 1:
                        zero_groups.add("router")
    if module is not None:
        module.to(device=device, dtype=torch.float32)
        module.train(mode=backward)
        if case.component in ("dense_ffn", "router"):
            groups["parameters"] = tuple(module.parameters())
    # A nonuniform squared objective does not collapse to conserved gate or
    # allocation mass. Preparing weights here keeps setup outside timing.
    weights = torch.linspace(
        start=1.0,
        end=2.0,
        steps=math.prod(output_shape),
        dtype=torch.float32,
        device=device,
    ).reshape(shape=output_shape)
    return _Workload(
        forward=forward,
        model=module,
        leaves=leaves,
        gradient_groups=groups,
        zero_gradient_groups=frozenset(zero_groups),
        weights=weights,
        dispatch=dispatch,
    )


def _clear_gradients(*, workload: _Workload) -> None:
    if workload.model is not None:
        workload.model.zero_grad(set_to_none=True)
    for leaf in workload.leaves:
        leaf.grad = None


def _objective(
    *, workload: _Workload, result: _Result, aux_loss_weight: float
) -> Float[Tensor, ""]:
    output, auxiliary, _ = result
    loss = (output.square() * workload.weights).mean()
    if auxiliary is not None:
        loss = loss + aux_loss_weight * auxiliary
    return loss


def _execute(
    *, workload: _Workload, backward: bool, aux_loss_weight: float
) -> _Result:
    result = workload.forward()
    if backward:
        _objective(
            workload=workload, result=result, aux_loss_weight=aux_loss_weight
        ).backward()
    return result


def _verify(
    *, workload: _Workload, backward: bool, aux_loss_weight: float
) -> None:
    _clear_gradients(workload=workload)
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
        loss = _objective(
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
    _clear_gradients(workload=workload)


def _memory_snapshot() -> dict[str, JsonValue]:
    torch.mps.synchronize()
    return {
        "current_allocated_memory": torch.mps.current_allocated_memory(),
        "driver_allocated_memory": torch.mps.driver_allocated_memory(),
    }


def _memory(
    *,
    workload: _Workload,
    device: str,
    backward: bool,
    aux_loss_weight: float,
) -> dict[str, JsonValue]:
    if device == "cpu":
        return {
            "supported": False,
            "reason": "PyTorch has no equivalent CPU allocator snapshot API.",
            "before": None,
            "after_forward": None,
            "after_backward": None,
        }
    _clear_gradients(workload=workload)
    before = _memory_snapshot()
    result = workload.forward()
    after_forward = _memory_snapshot()
    after_backward = None
    if backward:
        loss = _objective(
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


def _run_case(
    *,
    case: BenchmarkCase,
    recipe: ExperimentConfig,
    recipe_path: Path,
    benchmark: BenchmarkConfig,
    mode: str,
) -> dict[str, JsonValue]:
    torch.manual_seed(seed=benchmark.seed)
    backward = mode == "forward_backward"
    workload = _prepare_workload(
        case=case, recipe=recipe, device=benchmark.device, backward=backward
    )
    moe = recipe.model.moe
    aux_loss_weight = moe.aux_loss_weight if moe is not None else 0.0
    samples: list[float] = []
    context = torch.enable_grad if backward else torch.inference_mode
    with context():
        _verify(
            workload=workload,
            backward=backward,
            aux_loss_weight=aux_loss_weight,
        )
        for _ in range(benchmark.warmup):
            _clear_gradients(workload=workload)
            result = _execute(
                workload=workload,
                backward=backward,
                aux_loss_weight=aux_loss_weight,
            )
            del result
        for _ in range(benchmark.repetitions):
            _clear_gradients(workload=workload)
            _synchronize(device=benchmark.device)
            start = perf_counter()
            result = _execute(
                workload=workload,
                backward=backward,
                aux_loss_weight=aux_loss_weight,
            )
            _synchronize(device=benchmark.device)
            elapsed = (perf_counter() - start) * 1000
            del result
            if not math.isfinite(elapsed) or elapsed <= 0:
                raise RuntimeError(
                    "Benchmark latency must be finite and positive"
                )
            samples.append(elapsed)
        _clear_gradients(workload=workload)
        memory = _memory(
            workload=workload,
            device=benchmark.device,
            backward=backward,
            aux_loss_weight=aux_loss_weight,
        )
        _clear_gradients(workload=workload)
        _synchronize(device=benchmark.device)
        # CPU-visible dispatch counts are not MPS kernel timings. Setup,
        # clearing gradients and device synchronization stay outside profiling.
        with torch.profiler.profile(
            activities=[torch.profiler.ProfilerActivity.CPU]
        ) as profiler:
            result = _execute(
                workload=workload,
                backward=backward,
                aux_loss_weight=aux_loss_weight,
            )
        _synchronize(device=benchmark.device)
        del result
    counts: dict[str, JsonValue] = {
        event.key: event.count for event in profiler.key_averages()
    }
    _clear_gradients(workload=workload)
    tokens_per_image = (
        recipe.model.image_size // recipe.model.patch_size
    ) ** 2 + 1
    median = statistics.median(data=samples)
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


def benchmark_components(
    *,
    config: Annotated[
        Path, typer.Option(help="Component benchmark YAML configuration.")
    ],
    output: Annotated[
        Path, typer.Option(help="New JSON benchmark report path.")
    ],
    repository: Annotated[
        Path, typer.Option(help="Git provenance repository.")
    ],
) -> None:
    """Benchmark real synthetic components and write a new JSON report.

    Args:
        config: Benchmark YAML path, relative to the caller when not absolute.
        output: New report path, relative to the caller when not absolute.
        repository: Directory used for read-only Git provenance.

    Raises:
        FileExistsError: If output already exists, including dangling symlinks.
        PermissionError: If the output directory is not writable.
        OSError: If input, Git execution or output storage fails.
        ValueError: If YAML, settings, recipe compatibility or JSON is invalid.
        RuntimeError: If the backend is unavailable or numerical checks fail.
        subprocess.CalledProcessError: If read-only Git provenance fails.
    """
    # Check the caller's path before resolve() can hide a dangling symlink.
    if output.is_symlink() or output.exists():
        raise FileExistsError(f"Benchmark output already exists: {output}")
    output = output.resolve()
    config = config.resolve()
    benchmark = load_benchmark_config(path=config)
    recipes: list[tuple[BenchmarkCase, Path, ExperimentConfig]] = []
    for case in benchmark.cases:
        recipe_path = (config.parent / case.recipe).resolve()
        recipe = load_config(path=recipe_path)
        _validate_recipe(case=case, recipe=recipe)
        recipes.append((case, recipe_path, recipe))
    if benchmark.device == "mps" and not torch.backends.mps.is_available():
        raise RuntimeError("Requested MPS backend is unavailable")
    provenance: dict[str, JsonValue] = {
        "commit": _git_output(
            repository=repository, arguments=["rev-parse", "HEAD"]
        ),
        "dirty": bool(
            _git_output(
                repository=repository,
                arguments=[
                    "status",
                    "--porcelain=v1",
                    "--untracked-files=all",
                ],
            )
        ),
    }
    output.parent.mkdir(parents=True, exist_ok=True)
    if not os.access(path=output.parent, mode=os.W_OK):
        raise PermissionError(
            f"Output directory is not writable: {output.parent}"
        )
    environment: dict[str, JsonValue] = {
        "device": benchmark.device,
        "python_version": platform.python_version(),
        "torch_version": str(torch.__version__),
        "platform": platform.platform(),
        "torch_num_threads": torch.get_num_threads(),
        "operator_counts": "CPU-visible dispatch, not device kernel durations",
        "versions": {
            name: version(distribution_name=name)
            for name in ("moe-experiments", "pydantic", "PyYAML", "jaxtyping")
        },
    }
    deterministic = torch.are_deterministic_algorithms_enabled()
    warn_only = torch.is_deterministic_algorithms_warn_only_enabled()
    torch.use_deterministic_algorithms(mode=True, warn_only=True)
    try:
        results: list[JsonValue] = [
            _run_case(
                case=case,
                recipe=recipe,
                recipe_path=recipe_path,
                benchmark=benchmark,
                mode=mode,
            )
            for case, recipe_path, recipe in recipes
            for mode in case.modes
        ]
    finally:
        torch.use_deterministic_algorithms(
            mode=deterministic, warn_only=warn_only
        )
    report: dict[str, JsonValue] = {
        "schema_version": 1,
        "config": benchmark.model_dump(mode="json"),
        "environment": environment,
        "provenance": provenance,
        "results": results,
    }
    payload = json.dumps(obj=report, allow_nan=False, indent=2) + "\n"
    # Exclusive creation also rejects a path created while workloads ran.
    created = False
    try:
        with output.open(mode="x", encoding="utf-8") as stream:
            created = True
            stream.write(payload)
    except OSError:
        if created:
            output.unlink()
        raise
