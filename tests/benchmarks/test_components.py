import json
import math
import statistics
import subprocess
from pathlib import Path

import pytest
import torch
import yaml

from moe_experiments.benchmarks import components
from moe_experiments.config.experiment import ExperimentConfig
from moe_experiments.config.loader import load_config


@pytest.fixture
def suite(tmp_path: Path) -> Path:
    directory = tmp_path / "suite"
    directory.mkdir()
    for name in ("dense", "top1", "top2", "soft", "learned"):
        moe: dict[str, object] | None = None
        if name != "dense":
            moe = {
                "num_experts": 4,
                "expert_hidden_dim": 12,
                "top_k": 2 if name == "top2" else 1,
                "capacity_factor": 1.25,
                "aux_loss_weight": 0.02,
            }
            if name in ("soft", "learned"):
                moe.update(
                    routing_mode="soft_moe",
                    k_target=1.25,
                    tau=1.0,
                    hard_threshold_coeff=1.25,
                    alpha_start=1.0,
                    alpha_end=0.1,
                    aux_loss_weight=0.0,
                    learn_k=name == "learned",
                )
        recipe = ExperimentConfig.model_validate(
            obj={
                "name": name,
                "seed": 3,
                "model": {
                    "image_size": 4,
                    "patch_size": 2,
                    "d_model": 8,
                    "num_layers": 2,
                    "num_heads": 2,
                    "ffn_hidden_dim": 16,
                    "moe": moe,
                },
                "data": {"batch_size": 2},
            }
        )
        (directory / f"{name}.yaml").write_text(
            data=yaml.safe_dump(data=recipe.model_dump(mode="json")),
            encoding="utf-8",
        )
    return directory / "benchmark.yaml"


def _case(
    name: str, component: str, recipe: str, **settings: object
) -> dict[str, object]:
    return {
        "name": name,
        "component": component,
        "recipe": f"{recipe}.yaml",
        "modes": ["forward"],
        **settings,
    }


def _write_config(
    *, path: Path, cases: list[dict[str, object]], device: str = "cpu"
) -> None:
    path.write_text(
        data=yaml.safe_dump(
            data={
                "device": device,
                "seed": 67,
                "warmup": 1,
                "repetitions": 2,
                "cases": cases,
            }
        ),
        encoding="utf-8",
    )


def test_cpu_report_runs_real_components_outside_instrumentation(
    suite: Path, tmp_path: Path
) -> None:
    both = ["forward", "forward_backward"]
    specs: list[tuple[str, str, str, dict[str, object]]] = [
        ("dense", "dense_ffn", "dense", {"modes": both}),
        ("router", "router", "top2", {"modes": both}),
        ("operator", "soft_top_k", "soft", {"modes": both}),
        ("plain", "moe_ffn", "top1", {"modes": both}),
        ("aux", "moe_ffn", "top1", {"diagnostics": "aux", "modes": both}),
        (
            "metrics",
            "moe_ffn",
            "top1",
            {"diagnostics": "metrics", "modes": both},
        ),
        ("soft-start", "moe_ffn", "soft", {"modes": both}),
        (
            "soft-end",
            "moe_ffn",
            "soft",
            {"temperature": "end", "diagnostics": "metrics", "modes": both},
        ),
        ("balanced", "dispatch", "top2", {}),
        ("overflow", "dispatch", "top2", {"scenario": "overloaded"}),
        ("fixed", "budgets", "soft", {}),
        ("learned", "budgets", "learned", {"modes": both}),
    ]
    cases = [
        _case(name=name, component=component, recipe=recipe, **settings)
        for name, component, recipe, settings in specs
    ]
    _write_config(path=suite, cases=cases)
    output = tmp_path / "report.json"
    # A fresh interpreter has neither pytest's shape hook nor coverage tracing.
    result = subprocess.run(
        args=[
            "uv",
            "run",
            "--no-sync",
            "python",
            "-c",
            "import sys, torch; from pathlib import Path; "
            "from moe_experiments.benchmarks.components "
            "import benchmark_components; torch.set_num_threads(1); "
            "benchmark_components(config=Path(sys.argv[1]), "
            "output=Path(sys.argv[2]), repository=Path(sys.argv[3]))",
            str(suite),
            str(output),
            str(Path.cwd()),
        ],
        capture_output=True,
        text=True,
        check=False,
        timeout=90,
    )
    assert result.returncode == 0, result.stdout + result.stderr
    report = json.loads(s=output.read_text(encoding="utf-8"))
    assert report["schema_version"] == 1
    assert report["config"]["seed"] == 67
    assert report["config"]["warmup"] == 1
    assert report["environment"]["device"] == "cpu"
    for field in ("python_version", "torch_version", "platform"):
        assert report["environment"][field]
    assert len(report["provenance"]["commit"]) == 40
    assert isinstance(report["provenance"]["dirty"], bool)
    expected = set()
    for case in cases:
        modes = case["modes"]
        assert isinstance(modes, list)
        expected.update(
            (case["name"], case["component"], mode) for mode in modes
        )
    assert {
        (row["name"], row["component"], row["mode"])
        for row in report["results"]
    } == expected
    assert len(report["results"]) == len(expected)
    rows = {}
    for row in report["results"]:
        rows[row["name"], row["mode"]] = row
        recipe_path = Path(row["recipe_path"])
        assert recipe_path.is_absolute()
        assert recipe_path.parent == suite.parent
        assert row["recipe"] == load_config(path=recipe_path).model_dump(
            mode="json"
        )
        assert row["settings"]["batch_size"] == 2
        assert row["settings"]["tokens_per_image"] == 5
        if row["name"] in ("operator", "soft-start", "soft-end"):
            alpha = 0.1 if row["name"] == "soft-end" else 1.0
            assert row["settings"]["alpha"] == alpha
        samples = row["latency_ms"]["samples"]
        assert len(samples) == 2
        assert all(math.isfinite(value) and value > 0 for value in samples)
        for key, value in (
            ("median", statistics.median(data=samples)),
            ("min", min(samples)),
            ("max", max(samples)),
            ("stdev", statistics.stdev(data=samples)),
        ):
            assert row["latency_ms"][key] == pytest.approx(expected=value)
        throughput = row["tokens_per_second"]
        if row["component"] == "budgets":
            assert throughput is None
            # Allocation must not accidentally time a full ViT forward.
            assert row["operator_counts"].get("aten::linear", 0) == 0
        else:
            assert throughput == pytest.approx(
                expected=10000 / statistics.median(data=samples)
            )
        memory = row["memory"]
        assert memory["supported"] is False
        assert memory["reason"]
        assert all(
            memory[key] is None
            for key in ("before", "after_forward", "after_backward")
        )
        counts = row["operator_counts"]
        assert counts
        assert all(isinstance(n, int) and n > 0 for n in counts.values())
        if row["mode"] == "forward_backward":
            assert any("Backward" in operator for operator in counts)
    plain = rows["plain", "forward"]["operator_counts"]
    aux = rows["aux", "forward"]["operator_counts"]
    metrics = rows["metrics", "forward"]["operator_counts"]
    assert sum(aux.values()) > sum(plain.values())
    assert metrics.get("aten::log", 0) > plain.get("aten::log", 0)
    for name, retained, overflow in (("balanced", 20, 0), ("overflow", 14, 6)):
        assert rows[name, "forward"]["dispatch"] == {
            "requested": 20,
            "retained": retained,
            "overflow": overflow,
        }


@pytest.mark.parametrize(
    argnames="failure",
    argvalues=[
        "file",
        "symlink",
        "dangling-symlink",
        "mps",
        "later-recipe",
        "fixed-backward",
        "soft-aux",
    ],
)
def test_preflight_fails_without_timing_or_success_report(
    suite: Path,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    failure: str,
) -> None:
    cases = [_case(name="dense", component="dense_ffn", recipe="dense")]
    output = tmp_path / "report.json"
    target = tmp_path / "target.json"
    expected: type[Exception] = ValueError
    match: str | None = None
    if failure in ("file", "symlink", "dangling-symlink"):
        expected = FileExistsError
        if failure == "file":
            output.write_text(data="original", encoding="utf-8")
        else:
            if failure == "symlink":
                target.write_text(data="original", encoding="utf-8")
            output.symlink_to(target=target)
    elif failure == "mps":
        expected = RuntimeError
        match = "(?i)mps"
        monkeypatch.setattr(
            target=torch.backends.mps,
            name="is_available",
            value=lambda: False,
        )
    elif failure == "later-recipe":
        expected = FileNotFoundError
        cases.append(
            _case(name="missing", component="dense_ffn", recipe="missing")
        )
    elif failure == "fixed-backward":
        cases[0].update(
            component="budgets",
            recipe="soft.yaml",
            modes=["forward_backward"],
        )
    elif failure == "soft-aux":
        cases[0].update(
            component="moe_ffn", recipe="soft.yaml", diagnostics="aux"
        )
    _write_config(
        path=suite, cases=cases, device="mps" if failure == "mps" else "cpu"
    )
    monkeypatch.setattr(
        target=components,
        name="perf_counter",
        raising=False,
        value=lambda: pytest.fail(reason="Timing started before preflight"),
    )

    with pytest.raises(expected_exception=expected, match=match):
        components.benchmark_components(
            config=suite, output=output, repository=Path.cwd()
        )

    if failure == "file":
        assert output.read_text(encoding="utf-8") == "original"
    elif failure in ("symlink", "dangling-symlink"):
        assert output.is_symlink()
        if failure == "symlink":
            assert target.read_text(encoding="utf-8") == "original"
        else:
            assert not target.exists()
    else:
        assert not output.exists()


def test_clock_samples_exclude_warmup_and_convert_seconds_to_milliseconds(
    suite: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _write_config(
        path=suite,
        cases=[_case(name="dense", component="dense_ffn", recipe="dense")],
    )
    samples = iter((1.0, 1.002, 2.0, 2.004))
    monkeypatch.setattr(
        target=components,
        name="perf_counter",
        value=lambda: next(samples),
        raising=False,
    )
    output = tmp_path / "clock.json"

    # This direct call verifies the harness, not real performance under pytest.
    components.benchmark_components(
        config=suite, output=output, repository=Path.cwd()
    )

    report = json.loads(s=output.read_text(encoding="utf-8"))
    row = report["results"][0]
    assert row["latency_ms"]["samples"] == pytest.approx(expected=[2.0, 4.0])
    assert row["latency_ms"]["median"] == pytest.approx(expected=3.0)
    assert row["latency_ms"]["stdev"] == pytest.approx(expected=math.sqrt(2.0))
    assert row["tokens_per_second"] == pytest.approx(expected=10 / 0.003)
    assert next(samples, None) is None
