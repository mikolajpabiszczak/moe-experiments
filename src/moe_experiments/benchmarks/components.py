"""Synthetic component workloads with separate timing and instrumentation."""

import json
import os
import platform
import subprocess
from importlib.metadata import version
from pathlib import Path
from typing import Annotated

import torch
import typer

from moe_experiments.benchmarks.runner import run_case
from moe_experiments.benchmarks.verification import verify_workload
from moe_experiments.benchmarks.workload import (
    JsonValue,
    prepare_workload,
    validate_recipe,
)
from moe_experiments.config.benchmark import (
    BenchmarkCase,
    load_benchmark_config,
)
from moe_experiments.config.experiment import ExperimentConfig
from moe_experiments.config.loader import load_config

_prepare_workload = prepare_workload
_verify = verify_workload


def _git_output(*, repository: Path, arguments: list[str]) -> str:
    return subprocess.run(
        args=["git", "--no-pager", "-C", str(repository), *arguments],
        check=True,
        capture_output=True,
        text=True,
    ).stdout.strip()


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
        validate_recipe(case=case, recipe=recipe)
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
            run_case(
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
