"""Configuration interfaces for synthetic component benchmarks."""

from pathlib import Path
from typing import Literal

from pydantic import BaseModel, Field


class BenchmarkCase(BaseModel):
    """Describe one component benchmark case.

    Field descriptions are available in the generated JSON Schema returned
    by `model_json_schema()`.
    """

    name: str = Field(description="Unique benchmark case name.")
    recipe: str = Field(
        description="Experiment recipe path relative to the benchmark YAML."
    )
    component: Literal[
        "dense_ffn", "router", "soft_top_k", "moe_ffn", "dispatch", "budgets"
    ] = Field(description="Component workload to benchmark.")
    modes: list[Literal["forward", "forward_backward"]] = Field(
        description="Unique nonempty list of execution modes to benchmark."
    )
    diagnostics: Literal["none", "aux", "metrics"] = Field(
        default="none",
        description="Diagnostics workload for compatible MoE FFNs.",
    )
    scenario: Literal["balanced", "overloaded"] = Field(
        default="balanced",
        description="Assignment scenario; overloaded is dispatch-only.",
    )
    temperature: Literal["start", "end"] = Field(
        default="start",
        description="Recipe temperature endpoint; end requires soft routing.",
    )


class BenchmarkConfig(BaseModel):
    """Describe a synthetic component benchmark run.

    Field descriptions are available in the generated JSON Schema returned
    by `model_json_schema()`.
    """

    device: Literal["cpu", "mps"] = Field(
        description="Explicit execution device, with no fallback."
    )
    seed: int = Field(
        description="Benchmark seed in the inclusive range [0, 4294967295]."
    )
    warmup: int = Field(
        description="Positive number of unmeasured warmup iterations."
    )
    repetitions: int = Field(
        description="Number of measured repetitions, at least two."
    )
    cases: list[BenchmarkCase] = Field(
        description="Nonempty list of explicitly named component cases."
    )


def load_benchmark_config(*, path: Path) -> BenchmarkConfig:
    """Expose the scaffold for loading benchmark YAML.

    Args:
        path: Benchmark YAML configuration path.

    Returns:
        The benchmark configuration once loading is implemented.

    Raises:
        NotImplementedError: Until benchmark configuration loading is
            implemented.
    """
    raise NotImplementedError(
        "S11.1 interface scaffold: benchmark configuration loading "
        "is not implemented."
    )
