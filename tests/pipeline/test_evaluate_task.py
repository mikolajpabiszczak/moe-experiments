import re
import subprocess
from pathlib import Path

import pytest
import yaml

_ROOT: Path = Path(__file__).resolve().parents[2]


def test_evaluate_task_declares_explicit_inputs_and_no_unsafe_dependencies(
    tmp_path: Path,
) -> None:
    definition = yaml.safe_load(
        stream=(_ROOT / "Taskfile.yml").read_text(encoding="utf-8")
    )
    evaluate = definition["tasks"]["evaluate"]
    assert evaluate["method"] == "checksum"
    assert evaluate["generates"] == ["{{.OUTPUT}}"]
    assert not evaluate.get("deps")
    assert "{{.TRACKING_DIR}}/mlflow.db" not in evaluate["sources"]
    for variable in (
        "RUN_ID",
        "CHECKPOINT_ARTIFACT",
        "OUTPUT",
        "TRACKING_DIR",
    ):
        assert f".{variable}" in evaluate["label"]
    assert "sha256sum" in evaluate["label"]
    assert set(evaluate["requires"]["vars"]) == {
        "RUN_ID",
        "CHECKPOINT_ARTIFACT",
        "ROOT",
        "OUTPUT",
    }
    for path in (
        "{{.ROOT}}/cifar-100-python/test",
        "{{.ROOT}}/cifar-100-python/meta",
    ):
        assert path in evaluate["sources"]
    result = subprocess.run(
        args=[
            "task",
            "--taskfile",
            str(object=_ROOT / "Taskfile.yml"),
            "--dry",
            "evaluate",
            "RUN_ID=training-run",
            "CHECKPOINT_ARTIFACT=best model/best model.ckpt",
            f"ROOT={tmp_path / 'data files'}",
            f"OUTPUT={tmp_path / 'test results.json'}",
            f"TRACKING_DIR={tmp_path / 'tracking files'}",
        ],
        cwd=tmp_path,
        capture_output=True,
        text=True,
        check=False,
    )
    assert result.returncode == 0, result.stderr
    output = result.stdout + result.stderr
    assert "moe_experiments.training.evaluate" in output
    assert re.search(pattern=r"evaluate:[0-9a-f]{64}", string=output)
    assert '--checkpoint-artifact "best model/best model.ckpt"' in output
    assert f'--output "{tmp_path / "test results.json"}"' in output
    assert f'--root "{tmp_path / "data files"}"' in output
    for forbidden in ("training.entrypoint", "data.split", "data.download"):
        assert forbidden not in output


@pytest.mark.parametrize(
    "missing", ["RUN_ID", "CHECKPOINT_ARTIFACT", "ROOT", "OUTPUT"]
)
def test_evaluate_task_requires_each_stage_input(
    tmp_path: Path, missing: str
) -> None:
    inputs = {
        "RUN_ID": "training-run",
        "CHECKPOINT_ARTIFACT": "best/best.ckpt",
        "ROOT": str(object=tmp_path / "data"),
        "OUTPUT": str(object=tmp_path / "results.json"),
    }
    result = subprocess.run(
        args=[
            "task",
            "--taskfile",
            str(object=_ROOT / "Taskfile.yml"),
            "--dry",
            "evaluate",
            *(
                f"{key}={value}"
                for key, value in inputs.items()
                if key != missing
            ),
        ],
        cwd=tmp_path,
        capture_output=True,
        text=True,
        check=False,
    )
    assert result.returncode != 0
    assert missing in result.stderr


def test_forced_evaluate_task_cannot_overwrite_existing_result(
    tmp_path: Path,
) -> None:
    output = tmp_path / "test.json"
    output.write_text(data="preserve", encoding="utf-8")
    result = subprocess.run(
        args=[
            "task",
            "--taskfile",
            str(object=_ROOT / "Taskfile.yml"),
            "--force",
            "evaluate",
            "RUN_ID=source",
            "CHECKPOINT_ARTIFACT=best/best.ckpt",
            f"ROOT={tmp_path / 'missing dataset'}",
            f"OUTPUT={output}",
            f"TRACKING_DIR={tmp_path / 'missing tracking'}",
        ],
        cwd=tmp_path,
        capture_output=True,
        text=True,
        check=False,
    )
    assert result.returncode != 0
    assert "FileExistsError" in result.stderr
    assert output.read_text(encoding="utf-8") == "preserve"
    assert not (tmp_path / "missing tracking").exists()
    assert not (tmp_path / "missing dataset").exists()
