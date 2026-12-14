from pathlib import Path

import yaml

from tests.pipeline.test_evaluate_task import run_task

_TASKFILE: Path = Path(__file__).resolve().parents[2] / "Taskfile.yml"


def test_analyze_routing_task_invokes_only_offline_analysis(
    tmp_path: Path,
) -> None:
    definition = yaml.safe_load(stream=_TASKFILE.read_text(encoding="utf-8"))
    assert "analyze:routing" in definition["tasks"]
    analyze = definition["tasks"]["analyze:routing"]
    assert analyze["requires"]["vars"] == ["RUN_ID", "OUTPUT_DIR"]
    for key in ("deps", "sources", "generates", "status"):
        assert key not in analyze

    tracking = tmp_path / "tracking files"
    output = tmp_path / "plot files"
    result = run_task(
        arguments=[
            "--dry",
            "analyze:routing",
            "RUN_ID=capture-run",
            f"OUTPUT_DIR={output}",
            f"TRACKING_DIR={tracking}",
        ],
        directory=tmp_path,
    )
    assert result.returncode == 0, result.stderr
    command = result.stdout + result.stderr
    assert "uv run moe-experiments analyze-routing" in command
    assert '--run-id "capture-run"' in command
    assert f'--output-dir "{output}"' in command
    assert f'--tracking-dir "{tracking}"' in command
    assert "capture:routing" not in command
    assert "evaluate" not in command
    assert not list(tmp_path.iterdir())
