import errno
from pathlib import Path

import pytest

from moe_experiments.training import _durable_files
from moe_experiments.training._durable_files import write_json


def test_write_json_cleans_up_on_serialization_failure(tmp_path: Path) -> None:
    target = tmp_path / "record.json"
    original = b'{"epoch": 1}'
    target.write_bytes(data=original)

    with pytest.raises(
        expected_exception=ValueError, match="Out of range float"
    ):
        write_json(path=target, value={"epoch": float("nan")})

    assert target.read_bytes() == original
    # Serialization can fail after partial JSON has reached the temporary file.
    assert set(tmp_path.iterdir()) == {target}


@pytest.mark.parametrize(
    argnames="boundary", argvalues=["file_sync", "replace"]
)
def test_write_json_cleans_up_on_os_error(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, boundary: str
) -> None:
    target = tmp_path / "record.json"
    original = b'{"epoch": 1}'
    target.write_bytes(data=original)
    error = OSError(errno.EIO, "injected filesystem failure")

    def fail(**_kwargs: object) -> None:
        raise error

    with monkeypatch.context() as patch:
        if boundary == "file_sync":
            patch.setattr(
                target=_durable_files, name="_sync_file_descriptor", value=fail
            )
        else:
            patch.setattr(target=_durable_files.os, name="replace", value=fail)
        with pytest.raises(
            expected_exception=OSError, match="injected filesystem failure"
        ) as caught:
            write_json(path=target, value={"epoch": 2})

    assert caught.value is error
    assert target.read_bytes() == original
    # A failed write must not leave the uncommitted JSON behind.
    assert set(tmp_path.iterdir()) == {target}


def test_write_json_preserves_original_error_when_cleanup_fails(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    target = tmp_path / "record.json"
    original = b'{"epoch": 1}'
    target.write_bytes(data=original)
    sync_error = OSError(errno.EIO, "injected file-sync failure")
    cleanup_error = PermissionError(errno.EACCES, "injected cleanup denial")
    original_unlink = Path.unlink

    def fail_sync(**_kwargs: int) -> None:
        raise sync_error

    def deny_temporary_unlink(self: Path, missing_ok: bool = False) -> None:
        if self.parent == tmp_path and self.match(
            path_pattern=f".{target.name}.*.tmp"
        ):
            raise cleanup_error
        original_unlink(self=self, missing_ok=missing_ok)

    with monkeypatch.context() as patch:
        patch.setattr(
            target=_durable_files,
            name="_sync_file_descriptor",
            value=fail_sync,
        )
        patch.setattr(target=Path, name="unlink", value=deny_temporary_unlink)
        with pytest.raises(
            expected_exception=OSError, match="injected file-sync failure"
        ) as caught:
            write_json(path=target, value={"epoch": 2})

    # A second error during cleanup must not hide the original write failure.
    assert caught.value is sync_error
    assert any(str(cleanup_error) in note for note in caught.value.__notes__)
    assert target.read_bytes() == original
