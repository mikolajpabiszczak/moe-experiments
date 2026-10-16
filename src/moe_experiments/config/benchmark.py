"""Configuration interfaces for synthetic component benchmarks."""

from __future__ import annotations

from pathlib import Path
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, model_validator

from moe_experiments.config.loader import load_yaml_mapping


class BenchmarkCase(BaseModel):
    """Describe one component benchmark case.

    Field descriptions are available in the generated JSON Schema returned
    by `model_json_schema()`.
    """

    model_config = ConfigDict(
        strict=True,
        extra="forbid",
        allow_inf_nan=False,
        validate_default=True,
    )

    name: str = Field(
        min_length=1, pattern=r"\S", description="Unique benchmark case name."
    )
    recipe: str = Field(
        min_length=1,
        pattern=r"\S",
        description="Experiment recipe path relative to the benchmark YAML.",
    )
    component: Literal[
        "dense_ffn", "router", "soft_top_k", "moe_ffn", "dispatch", "budgets"
    ] = Field(description="Component workload to benchmark.")
    modes: list[Literal["forward", "forward_backward"]] = Field(
        min_length=1,
        description="Unique nonempty list of execution modes to benchmark.",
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

    @model_validator(mode="after")
    def validate_case(self) -> BenchmarkCase:
        """Require unique modes and component-specific options.

        Returns:
            This validated case.

        Raises:
            ValueError: If modes repeat or an option is incompatible.
        """
        if len(set(self.modes)) != len(self.modes):
            raise ValueError("Case modes must be unique")
        if self.diagnostics != "none" and self.component != "moe_ffn":
            raise ValueError("Only moe_ffn accepts diagnostics")
        if self.scenario != "balanced" and self.component != "dispatch":
            raise ValueError("Only dispatch accepts an overloaded scenario")
        return self


class BenchmarkConfig(BaseModel):
    """Describe a synthetic component benchmark run.

    Field descriptions are available in the generated JSON Schema returned
    by `model_json_schema()`.
    """

    model_config = ConfigDict(
        strict=True,
        extra="forbid",
        allow_inf_nan=False,
        validate_default=True,
    )

    device: Literal["cpu", "mps"] = Field(
        description="Explicit execution device, with no fallback."
    )
    seed: int = Field(
        ge=0,
        le=4294967295,
        description="Benchmark seed in the inclusive range [0, 4294967295].",
    )
    warmup: int = Field(
        gt=0, description="Positive number of unmeasured warmup iterations."
    )
    repetitions: int = Field(
        ge=2, description="Number of measured repetitions, at least two."
    )
    cases: list[BenchmarkCase] = Field(
        min_length=1,
        description="Nonempty list of explicitly named component cases.",
    )

    @model_validator(mode="after")
    def validate_names(self) -> BenchmarkConfig:
        """Require distinct case names.

        Returns:
            This validated configuration.

        Raises:
            ValueError: If case names repeat.
        """
        names = [case.name for case in self.cases]
        if len(set(names)) != len(names):
            raise ValueError("Case names must be unique")
        return self


def load_benchmark_config(*, path: Path) -> BenchmarkConfig:
    """Read strict standalone YAML and validate benchmark settings.

    Args:
        path: Benchmark YAML configuration path.

    Returns:
        The validated benchmark configuration, without executing workloads.

    Raises:
        OSError: If the configuration cannot be read.
        UnicodeDecodeError: If the file is not valid UTF-8.
        yaml.YAMLError: If YAML parsing or strict key handling fails.
        ValueError: If the document is not a mapping.
        pydantic.ValidationError: If benchmark settings are invalid.
    """
    return BenchmarkConfig.model_validate(obj=load_yaml_mapping(path=path))
