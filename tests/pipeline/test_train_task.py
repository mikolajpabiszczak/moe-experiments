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


def test_train_uses_tracking_directory_without_local_checkpoint(
    tmp_path: Path,
) -> None:
    config = tmp_path / "recipe with spaces.yaml"
    config.write_text(data="name: smoke\nseed: 7\n", encoding="utf-8")
    tracking_directory = tmp_path / "tracking with spaces"
    result = run_task(
        arguments=[
            "--dry",
            "train",
            f"CONFIG={config}",
            f"TRACKING_DIR={tracking_directory}",
        ],
        directory=tmp_path,
    )

    assert result.returncode == 0, result.stderr
    output = result.stdout + result.stderr
    assert f'--tracking-dir "{tracking_directory}"' in output
    assert '--root "data/cifar100"' in output
    assert '--split "data/splits/cifar100.json"' in output
    assert '--output "data/splits/cifar100.json"' in output
    assert '--experiment-name "cifar100-comparison"' in output
    assert "--checkpoint" not in output
    assert not tracking_directory.exists()


@pytest.mark.parametrize(
    argnames=("assignment", "has_new_attempt"),
    argvalues=[
        (None, False),
        ("NEW_ATTEMPT=", False),
        ("NEW_ATTEMPT=false", False),
        ("NEW_ATTEMPT=true", True),
    ],
    ids=["unset", "empty", "false", "true"],
)
def test_train_new_attempt_accepts_only_boolean_values(
    tmp_path: Path, assignment: str | None, has_new_attempt: bool
) -> None:
    config = tmp_path / "recipe.yaml"
    config.write_text(data="name: smoke\nseed: 7\n", encoding="utf-8")
    arguments = ["--dry", "train", f"CONFIG={config}"]
    if assignment is not None:
        arguments.append(assignment)
    result = run_task(arguments=arguments, directory=tmp_path)

    assert result.returncode == 0, result.stderr
    output = result.stdout + result.stderr
    assert ("--new-attempt" in output) is has_new_attempt
    assert "--checkpoint" not in output
    assert f'--tracking-dir "{_ROOT / "mlflow"}"' in output


@pytest.mark.parametrize("value", argvalues=["1", "True", "typo"])
def test_train_new_attempt_rejects_invalid_values(
    tmp_path: Path, value: str
) -> None:
    config = tmp_path / "recipe.yaml"
    config.write_text(data="name: smoke\nseed: 7\n", encoding="utf-8")
    result = run_task(
        arguments=["train", f"CONFIG={config}", f"NEW_ATTEMPT={value}"],
        directory=tmp_path,
    )

    assert result.returncode != 0
    assert "NEW_ATTEMPT must be empty, true, or false" in result.stderr
    assert "missing or corrupt" not in result.stderr
    assert not list(tmp_path.glob("tracking*"))


def test_train_task_delegates_freshness_to_mlflow_and_keeps_data_dependencies(
    tmp_path: Path,
) -> None:
    definition = yaml.safe_load(stream=_TASKFILE.read_text(encoding="utf-8"))
    train = definition["tasks"]["train"]

    assert "method" not in train
    assert "sources" not in train
    assert "generates" not in train
    assert "status" not in train
    assert "CHECKPOINT" not in train["requires"]["vars"]
    assert {dependency["task"] for dependency in train["deps"]} == {
        "data:verify",
        "data:split",
    }
    config = tmp_path / "recipe.yaml"
    config.write_text(data="name: smoke\nseed: 7\n", encoding="utf-8")
    split = tmp_path / "split.json"
    result = run_task(
        arguments=["--dry", "train", f"CONFIG={config}", f"SPLIT={split}"],
        directory=tmp_path,
    )

    assert result.returncode == 0, result.stderr
    output = result.stdout + result.stderr
    assert "uv run moe-experiments train" in output
    assert f'--config "{config}"' in output
    assert "--tracking-dir" in output
    assert "uv run moe-experiments data download" not in output
    assert "uv run moe-experiments data verify" in output
    assert "uv run moe-experiments data split" in output


def test_train_task_missing_dataset_fails_without_local_checkpoint(
    tmp_path: Path,
) -> None:
    config = tmp_path / "recipe.yaml"
    config.write_text(data="name: smoke\nseed: 7\n", encoding="utf-8")
    checkpoint = tmp_path / "final.ckpt"
    result = run_task(
        arguments=[
            "train",
            f"CONFIG={config}",
            f"ROOT={tmp_path / 'missing'}",
            f"SPLIT={tmp_path / 'split.json'}",
            f"TRACKING_DIR={tmp_path / 'tracking'}",
            "EXPERIMENT=task-test",
        ],
        directory=tmp_path,
    )

    assert result.returncode != 0
    assert "missing or corrupt" in result.stderr
    assert not checkpoint.exists()
    assert not (tmp_path / "tracking" / "mlflow.db").exists()
