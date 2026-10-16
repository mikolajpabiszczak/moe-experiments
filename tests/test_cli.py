import subprocess
from pathlib import Path

import pytest
from typer.testing import CliRunner

from moe_experiments.cli import app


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
        for name in ("data", "train", "evaluate", "benchmark")
    )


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
        for name in ("data", "train", "evaluate", "benchmark")
    )
    assert not list(tmp_path.iterdir())


@pytest.mark.parametrize(
    argnames=("command", "option"),
    argvalues=[
        (["data", "download"], "--config"),
        (["data", "verify"], "--root"),
        (["data", "split"], "--output"),
        (["train"], "--checkpoint"),
        (["evaluate"], "--resolve-output"),
        (["benchmark"], "--output"),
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
        ["benchmark"],
        ["benchmark", "--config", "benchmark.yaml"],
        [
            "benchmark",
            "--config",
            "benchmark.yaml",
            "--output",
            "report.json",
        ],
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
