from dataclasses import dataclass
from pathlib import Path

from moe_experiments.config.experiment import ExperimentConfig
from moe_experiments.data.split import DataSplit

type JsonValue = (
    str | int | float | bool | list[JsonValue] | dict[str, JsonValue] | None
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


def compute_fingerprint(
    *,
    config: ExperimentConfig,
    split: DataSplit,
    data_root: Path,
    repository: Path,
) -> FingerprintResult:
    """Build a schema-versioned fingerprint from explicit experiment inputs.

    Args:
        config: Validated experiment configuration; its name is a label.
        split: Validated train/validation partition with persisted index order.
        data_root: CIFAR-100 root containing the extracted dataset files.
        repository: Git repository whose committed tree identifies code.

    Returns:
        The fingerprint digest and its complete canonical input payload.

    Raises:
        OSError: If a required dataset file cannot be read.
        subprocess.CalledProcessError: If a Git command fails.
        ValueError: If the repository worktree is not clean.
    """
    # Keep this placeholder behavior-free so focused tests can assert the API.
    return FingerprintResult(digest="", payload={})
