import inspect
import subprocess
from pathlib import Path

import pytest
from typer.testing import CliRunner

from moe_experiments.cli import app
from moe_experiments.training.entrypoint import train


@pytest.mark.parametrize(
    argnames="command",
    argvalues=[
        ["uv", "run", "moe-experiments"],
        ["uv", "run", "python", "-m", "moe_experiments"],
    ],
)
def test_entry_points_show_central_command_tree(
    command: list[str],
) -> None:
    result = subprocess.run(
        args=[*command, "--help"],
        capture_output=True,
        text=True,
        check=False,
    )

    assert result.returncode == 0, result.stderr
    assert all(
        name in result.stdout
        for name in ("data", "train", "evaluate", "recover")
    )


def test_train_accepts_plain_python_types() -> None:
    signature = inspect.signature(obj=train)

    assert signature.parameters["config"].annotation is Path
    assert signature.parameters["root"].annotation is Path
    assert signature.parameters["split"].annotation is Path
    assert signature.parameters["tracking_directory"].annotation is Path
    assert signature.parameters["experiment_name"].annotation is str
    assert signature.parameters["repository"].annotation is Path
    assert signature.parameters["new_attempt"].annotation is bool


def test_data_subapp_lists_data_commands(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.chdir(path=tmp_path)
    result = CliRunner().invoke(app=app, args=["data", "--help"])

    assert result.exit_code == 0, result.output
    assert all(
        name in result.stdout for name in ("download", "verify", "split")
    )
    assert not list(tmp_path.iterdir())


@pytest.mark.parametrize(argnames="arguments", argvalues=[[], ["--help"]])
def test_root_help_does_not_start_work(
    arguments: list[str],
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.chdir(path=tmp_path)
    result = CliRunner().invoke(app=app, args=arguments)

    assert result.exit_code in ((0,) if arguments else (0, 2)), result.output
    assert "Usage:" in result.output
    assert all(
        name in result.output
        for name in ("data", "train", "evaluate", "recover")
    )
    assert not list(tmp_path.iterdir())


@pytest.mark.parametrize(
    argnames=("command", "option"),
    argvalues=[
        (["data", "download"], "--config"),
        (["data", "verify"], "--root"),
        (["data", "split"], "--output"),
        (["train"], "--tracking-dir"),
        (["evaluate"], "--tracking-dir"),
    ],
)
def test_command_help_does_not_require_inputs(
    command: list[str],
    option: str,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.chdir(path=tmp_path)
    result = CliRunner().invoke(app=app, args=[*command, "--help"])

    assert result.exit_code == 0, result.output
    assert "Usage:" in result.output
    assert option in result.output
    if command == ["train"]:
        assert "--new-attempt" in result.output
        assert "--checkpoint" not in result.output
    assert not list(tmp_path.iterdir())


@pytest.mark.parametrize(
    argnames="arguments",
    argvalues=[
        ["unknown-command"],
        ["data", "unknown-command"],
        ["data", "download"],
        ["data", "verify"],
        ["data", "split"],
        ["train"],
        ["evaluate"],
    ],
)
def test_invalid_commands_and_missing_options_do_not_start_work(
    arguments: list[str],
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.chdir(path=tmp_path)
    result = CliRunner().invoke(app=app, args=arguments)

    assert result.exit_code == 2, result.output
    assert "Usage:" in result.output
    assert isinstance(result.exception, SystemExit)
    assert not list(tmp_path.iterdir())


def test_retired_benchmark_command_is_unknown(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.chdir(path=tmp_path)
    result = CliRunner().invoke(app=app, args=["benchmark"])

    assert result.exit_code == 2, result.output
    assert "No such command" in result.output, result.output
    assert not list(tmp_path.iterdir())


@pytest.mark.parametrize(
    argnames=("command", "options"),
    argvalues=[
        ("publish", ()),
        ("evaluation", ("--retry-inference", "--root", "--repository")),
    ],
)
def test_recover_help_is_read_only(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    command: str,
    options: tuple[str, ...],
) -> None:
    # Regression: recovery help must not create a tracking store or start work.
    monkeypatch.chdir(path=tmp_path)
    result = CliRunner().invoke(app=app, args=["recover", command, "--help"])

    assert result.exit_code == 0, result.output
    assert all(
        option in result.output
        for option in (
            "--tracking-dir",
            "--run-id",
            "--confirm-not-running",
            *options,
        )
    )
    assert not list(tmp_path.iterdir())


@pytest.mark.parametrize(
    argnames="command", argvalues=["publish", "evaluation"]
)
def test_recover_requires_confirmation_without_creating_store(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, command: str
) -> None:
    # Regression: an explicit owner confirmation must precede recovery.
    monkeypatch.chdir(path=tmp_path)
    result = CliRunner().invoke(
        app=app,
        args=[
            "recover",
            command,
            "--tracking-dir",
            str(object=tmp_path / "missing"),
            "--run-id",
            "training-run",
        ],
    )

    assert result.exit_code != 0
    assert not list(tmp_path.iterdir())


@pytest.mark.parametrize(
    argnames="command", argvalues=["publish", "evaluation"]
)
def test_recover_rejects_missing_store_without_creating_it(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, command: str
) -> None:
    # Regression: recovery must not create an empty store for a missing run.
    monkeypatch.chdir(path=tmp_path)
    result = CliRunner().invoke(
        app=app,
        args=[
            "recover",
            command,
            "--tracking-dir",
            str(object=tmp_path / "missing"),
            "--run-id",
            "training-run",
            "--confirm-not-running",
        ],
    )

    assert result.exit_code != 0
    assert isinstance(result.exception, FileNotFoundError)
    assert not list(tmp_path.iterdir())


def test_evaluate_rejects_missing_store_without_creating_it(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # Regression: evaluation must not create a store, staging or dataset.
    monkeypatch.chdir(path=tmp_path)
    result = CliRunner().invoke(
        app=app,
        args=[
            "evaluate",
            "--tracking-dir",
            str(object=tmp_path / "missing"),
            "--run-id",
            "training-run",
            "--root",
            str(object=tmp_path / "data"),
            "--repository",
            str(object=tmp_path),
        ],
    )

    assert result.exit_code != 0
    assert isinstance(result.exception, FileNotFoundError)
    assert not list(tmp_path.iterdir())
