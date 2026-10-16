import subprocess
from pathlib import Path

import yaml

ROOT: Path = Path(__file__).resolve().parents[2]
TASKFILE: Path = ROOT / "Taskfile.yml"


def test_download_task_declares_explicit_paths_and_integrity_check(
    tmp_path: Path,
) -> None:
    definition = yaml.safe_load(stream=TASKFILE.read_text(encoding="utf-8"))
    download = definition["tasks"]["data:download"]
    assert "src/moe_experiments/cli.py" in download["sources"]
    assert "uv run moe-experiments data verify" in download["status"][0]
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
    assert "uv run moe-experiments data download" in output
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
