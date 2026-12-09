from pathlib import Path

import yaml

from tests.pipeline.test_evaluate_task import run_task

_TASKFILE: Path = Path(__file__).resolve().parents[2] / "Taskfile.yml"


def test_capture_routing_task_invokes_only_capture(tmp_path: Path) -> None:
    definition = yaml.safe_load(stream=_TASKFILE.read_text(encoding="utf-8"))
    assert "capture:routing" in definition["tasks"]
    capture = definition["tasks"]["capture:routing"]
    assert capture["requires"]["vars"] == ["RUN_ID"]
    for key in ("deps", "sources", "generates", "status"):
        assert key not in capture

    tracking = tmp_path / "tracking files"
    root = tmp_path / "data files"
    result = run_task(
        arguments=[
            "--dry",
            "capture:routing",
            "RUN_ID=training-run",
            f"ROOT={root}",
            f"TRACKING_DIR={tracking}",
        ],
        directory=tmp_path,
    )
    assert result.returncode == 0, result.stderr
    output = result.stdout + result.stderr
    assert "uv run moe-experiments capture-routing" in output
    assert '--run-id "training-run"' in output
    assert f'--root "{root}"' in output
    assert f'--tracking-dir "{tracking}"' in output
    assert not list(tmp_path.iterdir())
