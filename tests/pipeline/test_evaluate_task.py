import subprocess
from pathlib import Path

import pytest
import yaml

_ROOT: Path = Path(__file__).resolve().parents[2]
_TASKFILE: Path = _ROOT / "Taskfile.yml"


def run_task(
    *, arguments: list[str], directory: Path
) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        args=["task", "--taskfile", str(object=_TASKFILE), *arguments],
        cwd=directory,
        capture_output=True,
        text=True,
        check=False,
    )


def test_evaluate_task_always_invokes_cli_without_local_freshness(
    tmp_path: Path,
) -> None:
    definition = yaml.safe_load(stream=_TASKFILE.read_text(encoding="utf-8"))
    evaluate = definition["tasks"]["evaluate"]
    for key in ("method", "sources", "generates", "status", "label", "deps"):
        assert key not in evaluate
    assert "OUTPUT" not in evaluate.get("vars", {})
    assert "CHECKPOINT_ARTIFACT" not in definition["vars"]
    assert set(evaluate["requires"]["vars"]) == {"RUN_ID"}
    tracking = tmp_path / "tracking files"
    root = tmp_path / "data files"
    arguments = [
        "--dry",
        "evaluate",
        "RUN_ID=training-run",
        f"ROOT={root}",
        f"TRACKING_DIR={tracking}",
    ]

    for _ in range(2):
        result = run_task(arguments=arguments, directory=tmp_path)
        assert result.returncode == 0, result.stderr
        output = result.stdout + result.stderr
        assert "uv run moe-experiments evaluate" in output
        assert f'--tracking-dir "{tracking}"' in output
        assert '--run-id "training-run"' in output
        assert f'--root "{root}"' in output
        assert f'--repository "{_ROOT}"' in output
        for forbidden in (
            "--output",
            "--checkpoint-artifact",
            "--tracking-database",
            "--resolve-output",
            "uv run moe-experiments train",
            "uv run moe-experiments data",
        ):
            assert forbidden not in output
    assert not tracking.exists()
    assert not root.exists()


@pytest.mark.parametrize(
    argnames=("inputs", "message"),
    argvalues=[
        ([], "RUN_ID"),
        (
            ["RUN_ID=training-run", "TRACKING_DIR=relative/tracking"],
            "TRACKING_DIR must be an absolute local directory",
        ),
    ],
    ids=["missing-run-id", "relative-tracking-directory"],
)
def test_evaluate_task_rejects_invalid_inputs(
    tmp_path: Path, inputs: list[str], message: str
) -> None:
    result = run_task(arguments=["evaluate", *inputs], directory=tmp_path)

    assert result.returncode != 0
    assert message in result.stderr
    assert not list(tmp_path.iterdir())


def test_evaluate_task_missing_store_fails_without_creating_it(
    tmp_path: Path,
) -> None:
    tracking = tmp_path / "missing tracking"
    result = run_task(
        arguments=[
            "evaluate",
            "RUN_ID=training-run",
            f"ROOT={tmp_path / 'missing dataset'}",
            f"TRACKING_DIR={tracking}",
        ],
        directory=tmp_path,
    )

    assert result.returncode != 0
    assert "FileNotFoundError" in result.stderr
    assert not tracking.exists()
    assert not (tmp_path / "missing dataset").exists()
