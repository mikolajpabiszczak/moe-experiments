from pathlib import Path
from typing import Annotated

import typer
from loguru import logger
from torchvision.datasets import CIFAR100
from torchvision.datasets.utils import (
    check_integrity,
    download_and_extract_archive,
)

from moe_experiments.config.loader import load_config

app: typer.Typer = typer.Typer()


def _invalid_files(*, root: Path) -> list[Path]:
    folder = root / CIFAR100.base_folder
    files = (
        CIFAR100.train_list
        + CIFAR100.test_list
        + [[CIFAR100.meta["filename"], CIFAR100.meta["md5"]]]
    )
    return [
        folder / filename
        for filename, checksum in files
        if not check_integrity(fpath=folder / filename, md5=checksum)
    ]


def verify_cifar100(*, root: Path) -> None:
    """Verify extracted training, test and metadata files without downloading.

    Args:
        root: Explicit dataset root containing torchvision's archive layout.

    Raises:
        OSError: If existing files cannot be read.
        RuntimeError: If training, test or metadata files are missing/corrupt.
    """
    invalid = _invalid_files(root=root)
    if invalid:
        paths = ", ".join(str(path) for path in invalid)
        raise RuntimeError(f"CIFAR-100 files missing or corrupt: {paths}")
    logger.info(
        "Verified CIFAR-100 training, test and metadata files at {}", root
    )


def download_cifar100(*, root: Path) -> None:
    """Prepare and verify official CIFAR-100 files at an explicit root.

    Args:
        root: Dataset root; torchvision creates it as needed. Valid extracted
            files are reused, otherwise the archive is fetched or reused and
            extracted to repair them. No images are loaded or evaluated.

    Raises:
        OSError: If files cannot be accessed or a network request fails.
        RuntimeError: If archive checksums or extracted integrity checks fail.
        tarfile.TarError: If a checksum-valid archive cannot be extracted.
    """
    if not _invalid_files(root=root):
        logger.info("Reusing verified CIFAR-100 files at {}", root)
        return
    # Include metadata: CIFAR100.download's shortcut checks only train/test.
    download_and_extract_archive(
        url=CIFAR100.url,
        download_root=root,
        filename=CIFAR100.filename,
        md5=CIFAR100.tgz_md5,
    )
    verify_cifar100(root=root)


@app.command(name="download")
def download_dataset(
    *,
    config: Annotated[Path, typer.Option(help="Experiment YAML recipe.")],
    root: Annotated[Path, typer.Option(help="Explicit dataset root.")],
) -> None:
    """Validate the recipe and download its supported dataset.

    Args:
        config: Explicit experiment YAML path.
        root: Explicit dataset root, relative to the working directory or
            absolute.

    Raises:
        OSError: If files cannot be accessed or downloading fails.
        UnicodeDecodeError: If the recipe is not valid UTF-8.
        yaml.YAMLError: If the recipe is invalid YAML.
        ValueError: If the recipe is not a mapping.
        pydantic.ValidationError: If the recipe settings are invalid.
        RuntimeError: If archive or extracted integrity checks fail.
        tarfile.TarError: If a checksum-valid archive cannot be extracted.
    """
    load_config(path=config)
    download_cifar100(root=root)


@app.command(name="verify")
def verify_dataset(
    *,
    config: Annotated[Path, typer.Option(help="Experiment YAML recipe.")],
    root: Annotated[Path, typer.Option(help="Explicit dataset root.")],
) -> None:
    """Validate the recipe and verify its dataset without downloading.

    Args:
        config: Explicit experiment YAML path.
        root: Explicit dataset root, relative to the working directory or
            absolute.

    Raises:
        OSError: If existing files cannot be accessed.
        UnicodeDecodeError: If the recipe is not valid UTF-8.
        yaml.YAMLError: If the recipe is invalid YAML.
        ValueError: If the recipe is not a mapping.
        pydantic.ValidationError: If the recipe settings are invalid.
        RuntimeError: If dataset files are missing or corrupt.
    """
    load_config(path=config)
    verify_cifar100(root=root)


if __name__ == "__main__":
    app()
