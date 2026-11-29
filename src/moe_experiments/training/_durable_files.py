"""Filesystem durability operations for local run staging."""

import json
import os
import sys
import tempfile
from pathlib import Path
from typing import IO


def _sync_file_descriptor(*, descriptor: int) -> None:
    if sys.platform == "darwin":
        import fcntl

        # macOS fsync alone does not request the stronger drive-cache flush.
        fcntl.fcntl(descriptor, fcntl.F_FULLFSYNC)
    else:
        os.fsync(fd=descriptor)


def sync_file(*, path: Path) -> None:
    """Flush an existing file to durable storage.

    Args:
        path: File to sync.

    Raises:
        OSError: If the file cannot be opened, synced, or closed.
    """
    with path.open(mode="rb") as stream:
        _sync_file_descriptor(descriptor=stream.fileno())


def flush_and_sync(*, stream: IO[str]) -> None:
    """Flush a text stream's buffers before syncing its open file.

    Args:
        stream: Open writable text file to flush and sync.

    Raises:
        OSError: If flushing or syncing fails.
    """
    stream.flush()
    _sync_file_descriptor(descriptor=stream.fileno())


def sync_directory(*, path: Path) -> None:
    """Flush directory entry changes to durable storage.

    Args:
        path: Directory to sync.

    Raises:
        OSError: If the directory cannot be opened, synced, or closed.
    """
    descriptor = os.open(path=path, flags=os.O_RDONLY)
    try:
        os.fsync(fd=descriptor)
    finally:
        os.close(fd=descriptor)


def write_json(*, path: Path, value: object) -> None:
    """Durably replace a JSON file using a temporary file alongside it.

    A failed cleanup is noted on the original error.
    A directory sync failure is reported after replacement, without rollback.

    Args:
        path: Destination in an existing directory.
        value: JSON-serializable value with finite numbers and mutually
            sortable keys within each mapping.

    Raises:
        TypeError: If the value is not JSON-serializable or keys in a mapping
            cannot be sorted together.
        ValueError: If the value contains a non-finite number or a cycle.
        OSError: If the write, replacement, or sync fails.
    """
    temporary: Path | None = None
    try:
        with tempfile.NamedTemporaryFile(
            mode="w",
            encoding="utf-8",
            dir=path.parent,
            prefix=f".{path.name}.",
            suffix=".tmp",
            delete=False,
        ) as stream:
            temporary = Path(stream.name)
            json.dump(obj=value, fp=stream, sort_keys=True, allow_nan=False)
            flush_and_sync(stream=stream.file)
        os.replace(src=temporary, dst=path)
    except BaseException as error:
        if temporary is not None:
            try:
                temporary.unlink(missing_ok=True)
            except OSError as cleanup_error:
                error.add_note(
                    f"Could not remove {temporary}: {cleanup_error}"
                )
        raise
    sync_directory(path=path.parent)
