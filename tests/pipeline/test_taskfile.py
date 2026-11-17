import shlex
import subprocess
from pathlib import Path

from moe_experiments.training.tracking import sqlite_tracking_uri

ROOT: Path = Path(__file__).resolve().parents[2]
TASKFILE: Path = ROOT / "Taskfile.yml"


def run_task(*, arguments: list[str], directory: Path) -> str:
    result = subprocess.run(
        args=["task", "--taskfile", str(TASKFILE), *arguments],
        cwd=directory,
        capture_output=True,
        text=True,
        check=False,
    )
    assert result.returncode == 0, result.stderr
    return result.stdout + result.stderr


def test_default_lists_available_targets(tmp_path: Path) -> None:
    output = run_task(arguments=[], directory=tmp_path)
    for target in ("check:", "test:", "tracking:ui:"):
        assert target in output
    assert "data:download:" in output
    assert "data:verify:" in output
    assert "train:" in output
    assert "uv run moe-experiments" not in output
    assert not list(tmp_path.iterdir())


def test_check_runs_nonmutating_quality_commands(tmp_path: Path) -> None:
    output = run_task(arguments=["--dry", "check"], directory=tmp_path)
    assert "uv run ruff check" in output
    assert "uv run ruff format --check" in output
    assert "TY_UV=1 uv run ty check" in output
    assert "--fix" not in output


def test_tracking_uses_explicit_local_storage(tmp_path: Path) -> None:
    storage = tmp_path / "tracking with spaces"
    output = run_task(
        arguments=[
            "--dry",
            "tracking:ui",
            f"TRACKING_DIR={storage}",
            "PORT=5123",
        ],
        directory=tmp_path,
    )
    expected_backend_arg = (
        "--backend-store-uri "
        '"$(uv run python -c '
        "'import sys; from pathlib import Path; "
        "from moe_experiments.training.tracking import sqlite_tracking_uri; "
        "print(sqlite_tracking_uri("
        'database_path=Path(sys.argv[1]) / "mlflow.db"))\' '
        f'"{storage}")"'
    )
    assert expected_backend_arg in output
    assert f"{storage}/artifacts" in output
    assert "--no-serve-artifacts" in output
    assert "--host 127.0.0.1" in output
    assert '--port "5123"' in output
    assert not storage.exists()

    reserved = tmp_path / "tracking with spaces?query#fragment"
    expected_uri = (
        f"sqlite:///{tmp_path.as_posix()}"
        "/tracking%20with%20spaces%3Fquery%23fragment/mlflow.db"
    )
    assert (
        sqlite_tracking_uri(database_path=reserved / "mlflow.db")
        == expected_uri
    )


def test_test_target_forwards_pytest_arguments(tmp_path: Path) -> None:
    output = run_task(
        arguments=[
            "--dry",
            "test",
            "--",
            "sentinel_test.py",
            "--device=cpu",
            "--no-cov",
        ],
        directory=tmp_path,
    )
    assert shlex.split(s=output)[-6:] == [
        "uv",
        "run",
        "pytest",
        "sentinel_test.py",
        "--device=cpu",
        "--no-cov",
    ]


def test_test_target_propagates_pytest_failure(tmp_path: Path) -> None:
    # Invalid pytest arguments must fail Task rather than report success.
    result = subprocess.run(
        args=[
            "task",
            "--taskfile",
            str(TASKFILE),
            "test",
            "--",
            "--not-a-pytest-option",
        ],
        cwd=tmp_path,
        capture_output=True,
        text=True,
        check=False,
    )
    assert result.returncode != 0
    assert "unrecognized arguments: --not-a-pytest-option" in result.stderr
