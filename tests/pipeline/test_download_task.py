import subprocess
from pathlib import Path

ROOT: Path = Path(__file__).resolve().parents[2]
TASKFILE: Path = ROOT / "Taskfile.yml"


def test_download_task_declares_explicit_paths_and_integrity_check(
    tmp_path: Path,
) -> None:
    config = tmp_path / "recipe with spaces.yaml"
    config.write_text(data="name: smoke\nseed: 1\n", encoding="utf-8")
    root = tmp_path / "dataset root"
    result = subprocess.run(
        args=[
            "task",
            "--taskfile",
            str(TASKFILE),
            "--dry",
            "data:download",
            f"CONFIG={config}",
            f"ROOT={root}",
        ],
        cwd=tmp_path,
        capture_output=True,
        text=True,
        check=False,
    )

    assert result.returncode == 0, result.stderr
    output = result.stdout + result.stderr
    assert "moe_experiments.data.download download" in output
    assert f'--config "{config}"' in output
    assert f'--root "{root}"' in output
    assert not root.exists()


def test_download_task_requires_explicit_paths(tmp_path: Path) -> None:
    result = subprocess.run(
        args=["task", "--taskfile", str(TASKFILE), "data:download"],
        cwd=tmp_path,
        capture_output=True,
        text=True,
        check=False,
    )

    assert result.returncode != 0
    assert "CONFIG" in result.stderr


def test_download_task_shared_root_default(tmp_path: Path) -> None:
    config = tmp_path / "recipe with spaces.yaml"
    config.write_text(data="name: smoke\nseed: 1\n", encoding="utf-8")
    result = subprocess.run(
        args=[
            "task",
            "--taskfile",
            str(object=TASKFILE),
            "--dry",
            "data:download",
            f"CONFIG={config}",
        ],
        cwd=tmp_path,
        capture_output=True,
        text=True,
        check=False,
    )
    assert result.returncode == 0, result.stderr
    assert '--root "data/cifar100"' in result.stdout + result.stderr


def test_download_task_rejects_invalid_recipe_without_network(
    tmp_path: Path,
) -> None:
    config = tmp_path / "invalid.yaml"
    config.write_text(
        data="name: smoke\nseed: 1\ndata:\n  dataset: cifar10\n",
        encoding="utf-8",
    )
    root = tmp_path / "dataset"
    result = subprocess.run(
        args=[
            "task",
            "--taskfile",
            str(TASKFILE),
            "data:download",
            f"CONFIG={config}",
            f"ROOT={root}",
        ],
        cwd=tmp_path,
        capture_output=True,
        text=True,
        check=False,
    )

    assert result.returncode != 0
    assert "dataset" in result.stderr
    assert not root.exists()
