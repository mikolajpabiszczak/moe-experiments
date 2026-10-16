import subprocess
from pathlib import Path

import yaml

_ROOT: Path = Path(__file__).resolve().parents[2]


def test_train_shared_defaults_and_directory_checkpoint(
    tmp_path: Path,
) -> None:
    config = tmp_path / "recipe with spaces.yaml"
    config.write_text(data="name: smoke\nseed: 7\n", encoding="utf-8")
    for extra, checkpoint in (
        ([], "models/model with spaces/best.ckpt"),
        (["CHECKPOINT=explicit checkpoint.ckpt"], "explicit checkpoint.ckpt"),
    ):
        result = subprocess.run(
            args=[
                "task",
                "--taskfile",
                str(object=_ROOT / "Taskfile.yml"),
                "--dry",
                "train",
                f"CONFIG={config}",
                "DIR=models/model with spaces",
                *extra,
            ],
            cwd=tmp_path,
            capture_output=True,
            text=True,
            check=False,
        )
        assert result.returncode == 0, result.stderr
        output = result.stdout + result.stderr
        assert f'--checkpoint "{checkpoint}"' in output
        assert '--root "data/cifar100"' in output
        assert '--split "data/splits/cifar100.json"' in output
        assert '--output "data/splits/cifar100.json"' in output
        assert '--experiment-name "cifar100-comparison"' in output


def test_train_requires_checkpoint_or_directory(tmp_path: Path) -> None:
    config = tmp_path / "recipe.yaml"
    config.write_text(data="name: smoke\nseed: 7\n", encoding="utf-8")
    result = subprocess.run(
        args=[
            "task",
            "--taskfile",
            str(object=_ROOT / "Taskfile.yml"),
            "--dry",
            "train",
            f"CONFIG={config}",
        ],
        cwd=tmp_path,
        capture_output=True,
        text=True,
        check=False,
    )
    assert result.returncode != 0
    assert "CHECKPOINT" in result.stderr


def test_train_task_declares_inputs_output_and_safe_dependencies(
    tmp_path: Path,
) -> None:
    definition = yaml.safe_load(
        stream=(_ROOT / "Taskfile.yml").read_text(encoding="utf-8")
    )
    train = definition["tasks"]["train"]
    assert train["method"] == "checksum"
    assert train["generates"] == ["{{.CHECKPOINT}}"]
    assert {dependency["task"] for dependency in train["deps"]} == {
        "data:verify",
        "data:split",
    }
    assert "{{.CONFIG}}" in train["sources"]
    assert "{{.SPLIT}}" in train["sources"]
    assert "{{.ROOT}}/cifar-100-python/train" in train["sources"]
    config = tmp_path / "recipe with spaces.yaml"
    config.write_text(data="name: smoke\nseed: 7\n", encoding="utf-8")
    result = subprocess.run(
        args=[
            "task",
            "--taskfile",
            str(object=_ROOT / "Taskfile.yml"),
            "--dry",
            "train",
            f"CONFIG={config}",
            f"ROOT={tmp_path / 'data files'}",
            f"SPLIT={tmp_path / 'split.json'}",
            f"CHECKPOINT={tmp_path / 'final.ckpt'}",
            "EXPERIMENT=task-test",
        ],
        cwd=tmp_path,
        capture_output=True,
        text=True,
        check=False,
    )
    assert result.returncode == 0, result.stderr
    output = result.stdout + result.stderr
    assert "uv run moe-experiments train" in output
    assert f'--config "{config}"' in output
    assert f'--checkpoint "{tmp_path / "final.ckpt"}"' in output
    assert "uv run moe-experiments data download" not in output
    assert "uv run moe-experiments data verify" in output
    assert "uv run moe-experiments data split" in output


def test_train_task_missing_dataset_fails_without_checkpoint(
    tmp_path: Path,
) -> None:
    config = tmp_path / "recipe.yaml"
    config.write_text(data="name: smoke\nseed: 7\n", encoding="utf-8")
    checkpoint = tmp_path / "final.ckpt"
    result = subprocess.run(
        args=[
            "task",
            "--taskfile",
            str(object=_ROOT / "Taskfile.yml"),
            "train",
            f"CONFIG={config}",
            f"ROOT={tmp_path / 'missing'}",
            f"SPLIT={tmp_path / 'split.json'}",
            f"CHECKPOINT={checkpoint}",
            "EXPERIMENT=task-test",
        ],
        cwd=tmp_path,
        capture_output=True,
        text=True,
        check=False,
    )
    assert result.returncode != 0
    assert "missing or corrupt" in result.stderr
    assert not checkpoint.exists()
