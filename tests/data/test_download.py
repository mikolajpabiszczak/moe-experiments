import tarfile
from pathlib import Path
from urllib.error import HTTPError

import pytest
from pydantic import ValidationError
from torchvision.datasets import CIFAR100
from torchvision.datasets.utils import calculate_md5
from typer.testing import CliRunner

from moe_experiments.data.download import (
    app,
    download_cifar100,
    verify_cifar100,
)
from tests.data.conftest import CifarArchive


def test_download_prepares_real_train_test_and_metadata(
    cifar_archive: CifarArchive,
) -> None:
    download_cifar100(root=cifar_archive.root)
    verify_cifar100(root=cifar_archive.root)
    train = CIFAR100(root=cifar_archive.root, train=True, download=False)
    test = CIFAR100(root=cifar_archive.root, train=False, download=False)

    assert len(train) == 4
    assert len(test) == 2
    assert train.targets == [0, 1, 2, 3]
    assert test.targets == [4, 5]
    assert train.classes == [f"class-{i}" for i in range(100)]
    image, label = test[0]
    assert image.size == (32, 32)
    assert image.getpixel(xy=(0, 0)) == (29, 29, 29)
    assert label == 4
    assert cifar_archive.requests


def test_valid_extracted_data_is_reused_without_fetch_or_rewrite(
    cifar_archive: CifarArchive,
) -> None:
    download_cifar100(root=cifar_archive.root)
    files = [
        cifar_archive.root / CIFAR100.base_folder / name
        for name in ("train", "test", "meta")
    ]
    times = [path.stat().st_mtime_ns for path in files]
    requests = list(cifar_archive.requests)
    (cifar_archive.root / CIFAR100.filename).unlink()

    download_cifar100(root=cifar_archive.root)

    assert cifar_archive.requests == requests
    assert [path.stat().st_mtime_ns for path in files] == times
    assert not (cifar_archive.root / CIFAR100.filename).exists()


@pytest.mark.parametrize(
    argnames="filename", argvalues=["train", "test", "meta"]
)
def test_corrupt_extracted_file_is_rejected_and_repaired_from_cache(
    cifar_archive: CifarArchive, filename: str
) -> None:
    # Metadata-only corruption must be repaired, unlike the library shortcut.
    download_cifar100(root=cifar_archive.root)
    path = cifar_archive.root / CIFAR100.base_folder / filename
    original = path.read_bytes()
    path.write_bytes(data=b"corrupt")
    requests = list(cifar_archive.requests)

    with pytest.raises(
        expected_exception=RuntimeError, match=r"missing|corrupt"
    ):
        verify_cifar100(root=cifar_archive.root)
    assert cifar_archive.requests == requests

    download_cifar100(root=cifar_archive.root)

    assert path.read_bytes() == original
    assert cifar_archive.requests == requests
    verify_cifar100(root=cifar_archive.root)


def test_verification_does_not_download_or_create_missing_root(
    cifar_archive: CifarArchive,
) -> None:
    with pytest.raises(
        expected_exception=RuntimeError, match=r"missing|corrupt"
    ):
        verify_cifar100(root=cifar_archive.root)

    assert not cifar_archive.root.exists()
    assert not cifar_archive.requests


def test_corrupt_cached_archive_is_refetched_when_repair_is_needed(
    cifar_archive: CifarArchive,
) -> None:
    download_cifar100(root=cifar_archive.root)
    requests = len(cifar_archive.requests)
    (cifar_archive.root / CIFAR100.base_folder / "test").unlink()
    (cifar_archive.root / CIFAR100.filename).write_bytes(data=b"corrupt")

    download_cifar100(root=cifar_archive.root)

    assert len(cifar_archive.requests) > requests
    verify_cifar100(root=cifar_archive.root)


def test_missing_remote_archive_propagates_http_error(
    cifar_archive: CifarArchive,
) -> None:
    cifar_archive.archive.unlink()

    with pytest.raises(expected_exception=HTTPError) as error:
        download_cifar100(root=cifar_archive.root)

    try:
        assert error.value.code == 404
    finally:
        error.value.close()
    assert not (cifar_archive.root / CIFAR100.base_folder).exists()


def test_corrupt_remote_archive_fails_checksum_before_extraction(
    cifar_archive: CifarArchive,
) -> None:
    cifar_archive.archive.write_bytes(data=b"corrupt")

    with pytest.raises(expected_exception=RuntimeError, match="corrupt"):
        download_cifar100(root=cifar_archive.root)

    assert not (cifar_archive.root / CIFAR100.base_folder).exists()


def test_malformed_archive_propagates_extraction_error(
    cifar_archive: CifarArchive, monkeypatch: pytest.MonkeyPatch
) -> None:
    cifar_archive.archive.write_bytes(data=b"not an archive")
    monkeypatch.setattr(
        target=CIFAR100,
        name="tgz_md5",
        value=calculate_md5(fpath=cifar_archive.archive),
    )

    with pytest.raises(expected_exception=tarfile.ReadError):
        download_cifar100(root=cifar_archive.root)


def test_download_propagates_filesystem_error(
    cifar_archive: CifarArchive,
) -> None:
    cifar_archive.root.write_bytes(data=b"not a directory")

    with pytest.raises(expected_exception=FileExistsError):
        download_cifar100(root=cifar_archive.root)

    assert not cifar_archive.requests


def test_download_rechecks_extracted_metadata(
    cifar_archive: CifarArchive, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(
        target=CIFAR100,
        name="meta",
        value={**CIFAR100.meta, "md5": "0" * 32},
    )

    with pytest.raises(expected_exception=RuntimeError, match="meta"):
        download_cifar100(root=cifar_archive.root)

    assert (cifar_archive.root / CIFAR100.base_folder / "meta").is_file()
    assert cifar_archive.requests


def test_cli_download_and_verify_use_explicit_paths(
    cifar_archive: CifarArchive, tmp_path: Path
) -> None:
    config = tmp_path / "recipe.yaml"
    config.write_text(
        data="name: download-smoke\nseed: 1\ndata:\n  dataset: cifar100\n",
        encoding="utf-8",
    )
    runner = CliRunner()
    arguments = ["--config", str(config), "--root", str(cifar_archive.root)]
    result = runner.invoke(app=app, args=["download", *arguments])
    assert result.exit_code == 0, result.exception
    requests = list(cifar_archive.requests)
    result = runner.invoke(app=app, args=["verify", *arguments])
    assert result.exit_code == 0, result.exception
    assert cifar_archive.requests == requests
    assert len(CIFAR100(root=cifar_archive.root, train=False)) == 2


def test_cli_rejects_unsupported_dataset_before_downloading(
    cifar_archive: CifarArchive, tmp_path: Path
) -> None:
    config = tmp_path / "recipe.yaml"
    config.write_text(
        data="name: invalid\nseed: 1\ndata:\n  dataset: cifar10\n",
        encoding="utf-8",
    )
    result = CliRunner().invoke(
        app=app,
        args=[
            "download",
            "--config",
            str(config),
            "--root",
            str(cifar_archive.root),
        ],
    )

    assert result.exit_code != 0
    assert isinstance(result.exception, ValidationError)
    assert not cifar_archive.requests
    assert not cifar_archive.root.exists()
