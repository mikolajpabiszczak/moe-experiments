import json
import math
import statistics
import subprocess
from pathlib import Path

import pytest
import torch
import yaml

from moe_experiments.benchmarks import components, runner
from moe_experiments.benchmarks.verification import verify_workload
from moe_experiments.benchmarks.workload import prepare_workload
from moe_experiments.config.benchmark import BenchmarkCase
from moe_experiments.config.experiment import ExperimentConfig
from moe_experiments.config.loader import load_config
from moe_experiments.models.moe.ffn import MoEFFN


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


def _update_recipe(
    *,
    path: Path,
    model_updates: dict[str, object],
    moe_updates: dict[str, object],
) -> None:
    recipe = load_config(path=path).model_dump(mode="json")
    recipe["model"].update(model_updates)
    recipe["model"]["moe"].update(moe_updates)
    path.write_text(data=yaml.safe_dump(data=recipe), encoding="utf-8")


def test_fractional_dispatch_counts_match_real_expert_execution(
    suite: Path, tmp_path: Path
) -> None:
    recipe_path = suite.parent / "soft.yaml"
    _update_recipe(
        path=recipe_path,
        model_updates={},
        moe_updates={"k_target": 1.2, "capacity_factor": 1.0},
    )
    case = _case(
        name="fractional",
        component="dispatch",
        recipe="soft",
        scenario="overloaded",
    )
    torch.manual_seed(seed=67)
    workload = prepare_workload(
        case=BenchmarkCase.model_validate(obj=case),
        recipe=load_config(path=recipe_path),
        device="cpu",
        backward=False,
    )
    assert isinstance(workload.model, MoEFFN)
    executed: list[int] = []

    def count_assignments(
        _module: torch.nn.Module, _args: tuple[object, ...], output: object
    ) -> None:
        assert isinstance(output, torch.Tensor)
        executed.append(math.prod(output.shape[:-1]))

    handles = [
        expert.register_forward_hook(hook=count_assignments)
        for expert in workload.model.experts
    ]
    try:
        with torch.inference_mode():
            result = workload.forward()
        assert result[0].shape == (2, 5, 8)
    finally:
        for handle in handles:
            handle.remove()
    # Float32 1.2 rounds upward: capacity is 4, not Python float's 3.
    assert sum(executed) == 8
    _write_config(path=suite, cases=[case])
    output = tmp_path / "fractional.json"
    components.benchmark_components(
        config=suite, output=output, repository=Path.cwd()
    )
    report = json.loads(s=output.read_text(encoding="utf-8"))
    assert report["results"][0]["dispatch"] == {
        "requested": 20,
        "retained": sum(executed),
        "overflow": 12,
    }


@pytest.mark.parametrize(
    argnames=(
        "component",
        "recipe_name",
        "model_updates",
        "moe_updates",
        "zero_groups",
    ),
    argvalues=[
        ("budgets", "learned", {}, {"k_target": 1.0}, ("eta",)),
        ("budgets", "learned", {"num_layers": 1}, {}, ("eta",)),
        ("router", "top1", {}, {"num_experts": 1}, ("input", "parameters")),
        ("moe_ffn", "top1", {}, {"num_experts": 1}, ("router",)),
        (
            "soft_top_k",
            "soft",
            {},
            {"num_experts": 1, "k_target": 0.5},
            ("input", "temperature"),
        ),
        (
            "router",
            "soft",
            {},
            {"num_experts": 1, "k_target": 0.5},
            ("input", "parameters", "temperature"),
        ),
        (
            "moe_ffn",
            "soft",
            {},
            {"num_experts": 1, "k_target": 0.5},
            ("router", "temperature"),
        ),
    ],
    ids=[
        "unit-budget",
        "single-layer",
        "single-router",
        "single-moe",
        "single-soft-operator",
        "single-soft-router",
        "single-soft-moe",
    ],
)
def test_constant_gradient_paths_produce_backward_reports(
    suite: Path,
    tmp_path: Path,
    component: str,
    recipe_name: str,
    model_updates: dict[str, object],
    moe_updates: dict[str, object],
    zero_groups: tuple[str, ...],
) -> None:
    recipe_path = suite.parent / f"{recipe_name}.yaml"
    _update_recipe(
        path=recipe_path,
        model_updates=model_updates,
        moe_updates=moe_updates,
    )
    case = _case(
        name="constant",
        component=component,
        recipe=recipe_name,
        modes=["forward_backward"],
    )
    _write_config(path=suite, cases=[case])
    output = tmp_path / "constant.json"
    # Budget=1, one-layer allocation and E=1 gates have zero derivatives.
    components.benchmark_components(
        config=suite, output=output, repository=Path.cwd()
    )
    report = json.loads(s=output.read_text(encoding="utf-8"))
    assert len(report["results"]) == 1
    assert report["results"][0]["mode"] == "forward_backward"
    assert len(report["results"][0]["latency_ms"]["samples"]) == 2

    recipe = load_config(path=recipe_path)
    torch.manual_seed(seed=67)
    workload = prepare_workload(
        case=BenchmarkCase.model_validate(obj=case),
        recipe=recipe,
        device="cpu",
        backward=True,
    )
    assert workload.zero_gradient_groups == frozenset(zero_groups)
    result = workload.forward()
    expected_shape = (
        (recipe.model.num_layers,)
        if component == "budgets"
        else (10, 1)
        if component == "soft_top_k"
        else (2, 5, 1 if component == "router" else 8)
    )
    assert result[0].shape == expected_shape
    (result[0].square() * workload.weights).mean().backward()
    for name in zero_groups:
        for value in workload.gradient_groups[name]:
            assert value.grad is not None
            torch.testing.assert_close(
                actual=value.grad, expected=torch.zeros_like(input=value)
            )
    for name, values in workload.gradient_groups.items():
        if name not in zero_groups:
            assert any(
                value.grad is not None
                and torch.isfinite(input=value.grad).all().item()
                and (value.grad != 0).any().item()
                for value in values
            )


@pytest.mark.parametrize(
    argnames=("component", "recipe_name", "group_name", "damage"),
    argvalues=[
        ("dense_ffn", "dense", "input", "missing"),
        ("dense_ffn", "dense", "input", "zero"),
        ("dense_ffn", "dense", "input", "nonfinite"),
        ("router", "top1", "input", "missing"),
        ("router", "top1", "parameters", "nonfinite"),
        ("router", "top1", "input", "zero"),
        ("router", "top1", "parameters", "zero"),
        ("budgets", "learned", "eta", "missing"),
        ("budgets", "learned", "eta", "nonfinite"),
        ("budgets", "learned", "eta", "zero"),
        ("moe_ffn", "top1", "router", "zero"),
        ("soft_top_k", "soft", "budget", "zero"),
        ("soft_top_k", "soft", "temperature", "zero"),
    ],
)
def test_gradient_verifier_still_rejects_broken_paths(
    suite: Path,
    component: str,
    recipe_name: str,
    group_name: str,
    damage: str,
) -> None:
    recipe_path = suite.parent / f"{recipe_name}.yaml"
    if component in ("router", "budgets") and damage != "zero":
        _update_recipe(
            path=recipe_path,
            model_updates={},
            moe_updates=(
                {"num_experts": 1}
                if component == "router"
                else {"k_target": 1.0}
            ),
        )
    case = _case(
        name="broken",
        component=component,
        recipe=recipe_name,
        modes=["forward_backward"],
    )
    torch.manual_seed(seed=67)
    workload = prepare_workload(
        case=BenchmarkCase.model_validate(obj=case),
        recipe=load_config(path=recipe_path),
        device="cpu",
        backward=True,
    )

    def discard_gradient(value: torch.Tensor) -> None:
        value.grad = None

    def replace_gradient(gradient: torch.Tensor) -> torch.Tensor:
        return torch.full_like(
            input=gradient,
            fill_value=float("nan") if damage == "nonfinite" else 0.0,
        )

    # Fault-inject gradient observations after real autograd, not model math.
    handles = [
        (
            value.register_post_accumulate_grad_hook(hook=discard_gradient)
            if damage == "missing"
            else value.register_hook(hook=replace_gradient)
        )
        for value in workload.gradient_groups[group_name]
    ]
    try:
        with pytest.raises(expected_exception=RuntimeError, match="gradient"):
            verify_workload(
                workload=workload, backward=True, aux_loss_weight=0.0
            )
    finally:
        for handle in handles:
            handle.remove()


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
        target=runner,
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
        target=runner,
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
