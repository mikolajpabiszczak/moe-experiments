from pathlib import Path

import pytest
from pydantic import ValidationError
from yaml.constructor import ConstructorError

from moe_experiments.config.benchmark import (
    BenchmarkCase,
    BenchmarkConfig,
    load_benchmark_config,
)


@pytest.fixture
def case_values() -> dict[str, object]:
    return {
        "name": "dense",
        "recipe": "dense.yaml",
        "component": "dense_ffn",
        "modes": ["forward", "forward_backward"],
    }


@pytest.fixture
def benchmark_values(case_values: dict[str, object]) -> dict[str, object]:
    return {
        "device": "cpu",
        "seed": 67,
        "warmup": 1,
        "repetitions": 2,
        "cases": [case_values],
    }


@pytest.mark.parametrize(argnames="seed", argvalues=[0, 4294967295])
def test_benchmark_accepts_boundaries_and_case_defaults(
    benchmark_values: dict[str, object], seed: int
) -> None:
    benchmark_values["seed"] = seed

    config = BenchmarkConfig.model_validate(obj=benchmark_values)

    assert config.seed == seed
    assert config.cases[0].diagnostics == "none"
    assert config.cases[0].scenario == "balanced"
    assert config.cases[0].temperature == "start"


@pytest.mark.parametrize(
    argnames=("field", "value"),
    argvalues=[
        ("warmup", 0),
        ("repetitions", 1),
        ("warmup", True),
        ("seed", -1),
        ("seed", 4294967296),
        ("seed", "67"),
        ("unknown", 1),
        ("cases", []),
        ("cases", "duplicate"),
    ],
)
def test_benchmark_rejects_invalid_run_settings(
    benchmark_values: dict[str, object], field: str, value: object
) -> None:
    if value == "duplicate":
        cases = benchmark_values["cases"]
        assert isinstance(cases, list)
        value = cases * 2
    benchmark_values[field] = value

    # The scaffold silently accepts invalid settings instead of failing early.
    with pytest.raises(expected_exception=ValidationError):
        BenchmarkConfig.model_validate(obj=benchmark_values)


@pytest.mark.parametrize(
    argnames=("field", "value"),
    argvalues=[
        ("name", " "),
        ("modes", []),
        ("modes", ["forward", "forward"]),
        ("diagnostics", "aux"),
        ("scenario", "overloaded"),
        ("unknown", 1),
    ],
)
def test_benchmark_rejects_invalid_case_settings(
    case_values: dict[str, object], field: str, value: object
) -> None:
    case_values[field] = value

    with pytest.raises(expected_exception=ValidationError):
        BenchmarkCase.model_validate(obj=case_values)


@pytest.mark.parametrize(
    argnames="contents",
    argvalues=["seed: 1\nseed: 2\n", "<<: {seed: 67}\n"],
    ids=["duplicate-key", "merge-inheritance"],
)
def test_benchmark_loader_uses_strict_yaml(
    tmp_path: Path, contents: str
) -> None:
    path = tmp_path / "benchmark.yaml"
    path.write_text(data=contents, encoding="utf-8")

    with pytest.raises(expected_exception=ConstructorError):
        load_benchmark_config(path=path)


def test_benchmark_loader_rejects_non_mapping_root(tmp_path: Path) -> None:
    path = tmp_path / "benchmark.yaml"
    path.write_text(data="[]\n", encoding="utf-8")

    with pytest.raises(expected_exception=ValueError, match="mapping"):
        load_benchmark_config(path=path)
