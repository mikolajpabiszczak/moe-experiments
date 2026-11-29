import hashlib
import json
import platform
import subprocess
from dataclasses import dataclass
from importlib.metadata import version
from pathlib import Path

from moe_experiments.config.experiment import ExperimentConfig
from moe_experiments.data.split import DataSplit

type JsonValue = (
    str | int | float | bool | list[JsonValue] | dict[str, JsonValue] | None
)

_SCHEMA_VERSION: int = 2
_DATASET_FILES: tuple[str, ...] = (
    "cifar-100-python/train",
    "cifar-100-python/test",
    "cifar-100-python/meta",
)
_RUNTIME_DISTRIBUTIONS: tuple[str, ...] = (
    "jaxtyping",
    "lightning",
    "loguru",
    "mlflow",
    "pydantic",
    "pyyaml",
    "torch",
    "torchmetrics",
    "torchvision",
    "typer",
)


@dataclass(frozen=True)
class FingerprintResult:
    """Hold a fingerprint digest and its canonical JSON payload.

    Args:
        digest: Lowercase SHA-256 digest of the canonical payload.
        payload: Schema-versioned input values used to derive the digest.
    """

    digest: str
    payload: dict[str, JsonValue]


def _git_output(*, repository: Path, arguments: list[str]) -> str:
    result = subprocess.run(
        args=["git", "--no-pager", "-C", str(object=repository), *arguments],
        check=True,
        capture_output=True,
        text=True,
    )
    return result.stdout.strip()


def _sha256_file(*, path: Path) -> str:
    with path.open(mode="rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def _canonical_json_bytes(*, payload: dict[str, JsonValue]) -> bytes:
    """Encode a JSON payload using the canonical fingerprint settings.

    Returns:
        UTF-8 bytes using sorted keys and compact separators.
    """
    canonical_json = json.dumps(
        obj=payload,
        sort_keys=True,
        separators=(",", ":"),
        ensure_ascii=False,
        allow_nan=False,
    )
    return canonical_json.encode(encoding="utf-8")


def compute_fingerprint(
    *,
    config: ExperimentConfig,
    split: DataSplit,
    data_root: Path,
    repository: Path,
) -> FingerprintResult:
    """Compute the schema-v2 fingerprint from explicit experiment inputs.

    Args:
        config: Validated settings; its descriptive name is excluded.
        split: Validated partition with persisted train and validation order.
        data_root: CIFAR-100 root containing the extracted dataset files.
        repository: Explicit Git repository; its worktree must be clean.

    Returns:
        SHA-256 digest and the complete canonical input payload.

    Raises:
        OSError: If a dataset file cannot be read or Git cannot be started.
        subprocess.CalledProcessError: If a Git command fails.
        ValueError: If the repository worktree is not clean.
        importlib.metadata.PackageNotFoundError: If a runtime dependency is
            not installed.
    """
    worktree_status = _git_output(
        repository=repository,
        arguments=["status", "--porcelain", "--untracked-files=all"],
    )
    if worktree_status:
        raise ValueError(
            "Repository worktree must be clean to compute a fingerprint"
        )
    code_identity = _git_output(
        repository=repository,
        arguments=["rev-parse", "HEAD^{tree}"],
    )

    config_values: dict[str, JsonValue] = config.model_dump(
        mode="json", exclude={"name"}
    )
    split_values: dict[str, JsonValue] = split.model_dump(mode="json")
    dataset_values: dict[str, JsonValue] = {
        relative_path: _sha256_file(path=data_root / relative_path)
        for relative_path in _DATASET_FILES
    }
    environment_values: dict[str, JsonValue] = {
        "python": platform.python_version(),
        "python_implementation": platform.python_implementation(),
        "system": platform.system(),
        "machine": platform.machine(),
    }
    for distribution_name in _RUNTIME_DISTRIBUTIONS:
        environment_values[distribution_name] = version(
            distribution_name=distribution_name
        )

    payload: dict[str, JsonValue] = {
        "schema_version": _SCHEMA_VERSION,
        "config": config_values,
        "split": split_values,
        "dataset": dataset_values,
        "code": code_identity,
        "environment": environment_values,
    }
    canonical_payload = _canonical_json_bytes(payload=payload)
    digest = hashlib.sha256(canonical_payload).hexdigest()
    return FingerprintResult(digest=digest, payload=payload)
