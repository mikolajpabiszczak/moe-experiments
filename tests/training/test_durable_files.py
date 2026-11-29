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
