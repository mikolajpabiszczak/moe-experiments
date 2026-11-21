import json
import subprocess
from pathlib import Path

import yaml

ROOT: Path = Path(__file__).resolve().parents[2]


def run_split_task(
    *, config: Path, output: Path, working_directory: Path
) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        args=[
            "task",
            "--taskfile",
            str(ROOT / "Taskfile.yml"),
            "data:split",
            f"CONFIG={config}",
            f"OUTPUT={output}",
        ],
        cwd=working_directory,
        capture_output=True,
        text=True,
        check=False,
    )


def test_split_task_tracks_recipe_and_output(tmp_path: Path) -> None:
    config = tmp_path / "recipe with spaces.yaml"
    output = tmp_path / "output with spaces" / "split.json"
    config.write_text(
        data="name: smoke\nseed: 1\ndata:\n  split_seed: 42\n",
        encoding="utf-8",
    )
    first = run_split_task(
        config=config, output=output, working_directory=tmp_path
    )
    assert first.returncode == 0, first.stderr
    contents = output.read_text(encoding="utf-8")
    original = json.loads(s=contents)
    assert len(original["train_indices"]) == 45000
    assert len(original["val_indices"]) == 5000
    assert set(original["train_indices"]).isdisjoint(original["val_indices"])
    assert set(original["train_indices"]) | set(original["val_indices"]) == (
        set(range(50000))
    )
    timestamp = output.stat().st_mtime_ns
    second = run_split_task(
        config=config, output=output, working_directory=tmp_path
    )
    assert second.returncode == 0, second.stderr
    assert output.stat().st_mtime_ns == timestamp

    config.write_text(
        data="name: smoke\nseed: 1\ndata:\n  split_seed: 43\n",
        encoding="utf-8",
    )
    changed = run_split_task(
        config=config, output=output, working_directory=tmp_path
    )
    assert changed.returncode == 0, changed.stderr
    updated = json.loads(s=output.read_text(encoding="utf-8"))
    assert updated["split_seed"] == 43
    assert set(updated["val_indices"]) != set(original["val_indices"])

    contents = output.read_bytes()
    output.unlink()
    rebuilt = run_split_task(
        config=config, output=output, working_directory=tmp_path
    )
    assert rebuilt.returncode == 0, rebuilt.stderr
    assert output.read_bytes() == contents


def test_split_task_tracks_freshness_per_output(tmp_path: Path) -> None:
    config_42 = tmp_path / "seed 42.yaml"
    config_43 = tmp_path / "seed 43.yaml"
    for config, seed in ((config_42, 42), (config_43, 43)):
        config.write_text(
            data=f"name: smoke\nseed: 1\ndata:\n  split_seed: {seed}\n",
            encoding="utf-8",
        )
    first = tmp_path / "one.json"
    second = tmp_path / "two.json"
    # Regression: generating a second file must not make the first look fresh.
    for config, output, expected in (
        (config_42, first, 42),
        (config_43, second, 43),
        (config_43, first, 43),
    ):
        result = run_split_task(
            config=config, output=output, working_directory=tmp_path
        )
        assert result.returncode == 0, result.stderr
        split = json.loads(s=output.read_text(encoding="utf-8"))
        assert split["split_seed"] == expected


def test_split_task_requires_explicit_paths(tmp_path: Path) -> None:
    result = subprocess.run(
        args=["task", "--taskfile", str(ROOT / "Taskfile.yml"), "data:split"],
        cwd=tmp_path,
        capture_output=True,
        text=True,
        check=False,
    )
    assert result.returncode != 0
    assert "CONFIG" in result.stderr


def test_split_task_uses_shared_split_with_overrides(tmp_path: Path) -> None:
    definition = yaml.safe_load(
        stream=(ROOT / "Taskfile.yml").read_text(encoding="utf-8")
    )
    assert (
        "src/moe_experiments/cli.py"
        in definition["tasks"]["data:split"]["sources"]
    )
    config = tmp_path / "recipe with spaces.yaml"
    config.write_text(data="name: smoke\nseed: 1\n", encoding="utf-8")
    for arguments, expected in (
        ([], "data/splits/cifar100.json"),
        (["SPLIT=split with spaces.json"], "split with spaces.json"),
        (["SPLIT=shared.json", "OUTPUT=explicit.json"], "explicit.json"),
    ):
        result = subprocess.run(
            args=[
                "task",
                "--taskfile",
                str(object=ROOT / "Taskfile.yml"),
                "--dry",
                "data:split",
                f"CONFIG={config}",
                *arguments,
            ],
            cwd=tmp_path,
            capture_output=True,
            text=True,
            check=False,
        )
        assert result.returncode == 0, result.stderr
        output = result.stdout + result.stderr
        assert "uv run moe-experiments data split" in output
        assert f'--output "{expected}"' in output


def test_split_task_propagates_invalid_config(tmp_path: Path) -> None:
    config = tmp_path / "invalid.yaml"
    config.write_text(
        data="name: smoke\nseed: 1\ndata:\n  split_seed: -1\n",
        encoding="utf-8",
    )
    output = tmp_path / "split.json"
    result = run_split_task(
        config=config, output=output, working_directory=tmp_path
    )
    assert result.returncode != 0
    assert "split_seed" in result.stderr
    assert not output.exists()
