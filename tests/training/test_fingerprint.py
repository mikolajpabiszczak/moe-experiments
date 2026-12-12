import hashlib
import json
import platform
import subprocess
from importlib.metadata import version
from pathlib import Path

import pytest

from moe_experiments.config.experiment import ExperimentConfig
from moe_experiments.data.split import DataSplit
from moe_experiments.tracking import canonical_json_bytes
from moe_experiments.tracking.files import JsonValue
from moe_experiments.training.fingerprint import compute_fingerprint

_DATASET_PATHS: tuple[str, ...] = (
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
_REPOSITORY_FILES: dict[str, str] = {
    ".gitignore": "ignored.txt\n",
    "README.md": "temporary repository fixture\n",
    "configs/recipe.yaml": "name: fixture\n",
    "src/moe_experiments/example.py": "VALUE = 1\n",
    "tests/test_example.py": "def test_fixture() -> None:\n    pass\n",
}


@pytest.fixture
def valid_config() -> ExperimentConfig:
    return ExperimentConfig(name="fingerprint-test", seed=11)


@pytest.fixture
def valid_split() -> DataSplit:
    return make_split(swap_first_training_indices=False)


def make_split(*, swap_first_training_indices: bool) -> DataSplit:
    train_indices = list(range(45000))
    if swap_first_training_indices:
        train_indices[0], train_indices[1] = (
            train_indices[1],
            train_indices[0],
        )
    return DataSplit(
        split_seed=42,
        train_indices=train_indices,
        val_indices=list(range(45000, 50000)),
    )


def run_git(*, repository: Path, arguments: list[str]) -> str:
    result = subprocess.run(
        args=["git", "-C", str(object=repository), *arguments],
        check=True,
        capture_output=True,
        text=True,
    )
    return result.stdout.strip()


def create_git_repository(
    *,
    repository: Path,
    files: dict[str, str],
    commit_message: str = "fixture",
) -> Path:
    repository.mkdir(parents=True, exist_ok=True)
    run_git(
        repository=repository,
        arguments=["init", "--quiet", "--initial-branch=main"],
    )
    run_git(
        repository=repository,
        arguments=["config", "user.name", "Fingerprint Test"],
    )
    run_git(
        repository=repository,
        arguments=[
            "config",
            "user.email",
            "fingerprint-test@example.invalid",
        ],
    )
    for relative_path, contents in files.items():
        path = repository / relative_path
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(data=contents, encoding="utf-8")
    run_git(repository=repository, arguments=["add", "--all"])
    run_git(
        repository=repository,
        arguments=["commit", "--quiet", "--message", commit_message],
    )
    return repository


def write_dataset_files(*, data_root: Path) -> None:
    contents: dict[str, bytes] = {
        "cifar-100-python/train": b"synthetic training bytes",
        "cifar-100-python/test": b"synthetic test bytes",
        "cifar-100-python/meta": b"synthetic metadata bytes",
    }
    for relative_path, value in contents.items():
        path = data_root / relative_path
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(data=value)


def prepare_roots(*, root: Path) -> tuple[Path, Path]:
    data_root = root / "data"
    write_dataset_files(data_root=data_root)
    repository = create_git_repository(
        repository=root / "repository",
        files=_REPOSITORY_FILES,
    )
    return data_root, repository


def expected_payload(
    *,
    config: ExperimentConfig,
    split: DataSplit,
    data_root: Path,
    repository: Path,
) -> dict[str, object]:
    config_values: dict[str, object] = config.model_dump(mode="json")
    config_values.pop("name")
    dataset_values: dict[str, str] = {}
    for relative_path in _DATASET_PATHS:
        file_bytes = (data_root / relative_path).read_bytes()
        dataset_values[relative_path] = hashlib.sha256(file_bytes).hexdigest()
    environment_values: dict[str, str] = {
        "python": platform.python_version(),
        "python_implementation": platform.python_implementation(),
        "system": platform.system(),
        "machine": platform.machine(),
    }
    for distribution_name in _RUNTIME_DISTRIBUTIONS:
        environment_values[distribution_name] = version(
            distribution_name=distribution_name
        )
    return {
        "schema_version": 2,
        "config": config_values,
        "split": {
            "split_seed": split.split_seed,
            "train_indices": split.train_indices,
            "val_indices": split.val_indices,
        },
        "dataset": dataset_values,
        "code": run_git(
            repository=repository,
            arguments=["rev-parse", "HEAD^{tree}"],
        ),
        "environment": environment_values,
    }


def expected_digest(*, payload: dict[str, object]) -> str:
    canonical = json.dumps(
        obj=payload,
        sort_keys=True,
        separators=(",", ":"),
        ensure_ascii=False,
        allow_nan=False,
    ).encode("utf-8")
    return hashlib.sha256(canonical).hexdigest()


def test_canonical_json_keeps_unicode_as_utf8() -> None:
    payload: dict[str, JsonValue] = {"label": "café"}

    assert canonical_json_bytes(payload=payload) == b'{"label":"caf\xc3\xa9"}'


def test_fingerprint_matches_schema_v2_and_canonical_digest(
    tmp_path: Path,
    valid_config: ExperimentConfig,
    valid_split: DataSplit,
) -> None:
    data_root, repository = prepare_roots(root=tmp_path)

    result = compute_fingerprint(
        config=valid_config,
        split=valid_split,
        data_root=data_root,
        repository=repository,
    )
    payload = expected_payload(
        config=valid_config,
        split=valid_split,
        data_root=data_root,
        repository=repository,
    )

    assert result.payload == payload
    assert result.digest == expected_digest(payload=payload)


def test_name_paths_and_commit_metadata_do_not_change_fingerprint(
    tmp_path: Path,
    valid_split: DataSplit,
) -> None:
    first_config = ExperimentConfig(name="first-label", seed=11)
    second_config = ExperimentConfig(name="second-label", seed=11)
    first_data, first_repository = prepare_roots(root=tmp_path / "first")
    second_data, second_repository = prepare_roots(root=tmp_path / "second")

    first = compute_fingerprint(
        config=first_config,
        split=valid_split,
        data_root=first_data,
        repository=first_repository,
    )
    second = compute_fingerprint(
        config=second_config,
        split=valid_split,
        data_root=second_data,
        repository=second_repository,
    )
    run_git(
        repository=second_repository,
        arguments=[
            "commit",
            "--quiet",
            "--allow-empty",
            "--message",
            "different commit metadata",
        ],
    )
    after_empty_commit = compute_fingerprint(
        config=second_config,
        split=valid_split,
        data_root=second_data,
        repository=second_repository,
    )
    expected = expected_payload(
        config=first_config,
        split=valid_split,
        data_root=first_data,
        repository=first_repository,
    )

    assert first.payload == expected
    assert first.digest == expected_digest(payload=expected)
    assert first.digest == second.digest
    assert second.digest == after_empty_commit.digest


def test_configuration_and_split_order_change_fingerprint(
    tmp_path: Path,
    valid_config: ExperimentConfig,
    valid_split: DataSplit,
) -> None:
    data_root, repository = prepare_roots(root=tmp_path)
    baseline = compute_fingerprint(
        config=valid_config,
        split=valid_split,
        data_root=data_root,
        repository=repository,
    )
    changed_config = ExperimentConfig(name=valid_config.name, seed=12)
    changed_split = make_split(swap_first_training_indices=True)

    config_changed = compute_fingerprint(
        config=changed_config,
        split=valid_split,
        data_root=data_root,
        repository=repository,
    )
    split_changed = compute_fingerprint(
        config=valid_config,
        split=changed_split,
        data_root=data_root,
        repository=repository,
    )

    assert baseline.digest != config_changed.digest
    assert baseline.digest != split_changed.digest


def test_dataset_bytes_change_fingerprint(
    tmp_path: Path,
    valid_config: ExperimentConfig,
    valid_split: DataSplit,
) -> None:
    data_root, repository = prepare_roots(root=tmp_path)
    baseline = compute_fingerprint(
        config=valid_config,
        split=valid_split,
        data_root=data_root,
        repository=repository,
    )
    train_path = data_root / "cifar-100-python" / "train"
    train_path.write_bytes(data=b"changed training bytes")

    changed = compute_fingerprint(
        config=valid_config,
        split=valid_split,
        data_root=data_root,
        repository=repository,
    )

    assert baseline.digest != changed.digest


@pytest.mark.parametrize(
    argnames="relative_path",
    argvalues=[
        "src/moe_experiments/example.py",
        "README.md",
        "tests/test_example.py",
        "configs/recipe.yaml",
    ],
)
def test_tracked_tree_changes_affect_fingerprint(
    tmp_path: Path,
    valid_config: ExperimentConfig,
    valid_split: DataSplit,
    relative_path: str,
) -> None:
    data_root, repository = prepare_roots(root=tmp_path)
    baseline = compute_fingerprint(
        config=valid_config,
        split=valid_split,
        data_root=data_root,
        repository=repository,
    )
    changed_path = repository / relative_path
    changed_path.write_text(data="changed tracked content\n", encoding="utf-8")
    run_git(repository=repository, arguments=["add", relative_path])
    run_git(
        repository=repository,
        arguments=["commit", "--quiet", "--message", "change tracked content"],
    )

    changed = compute_fingerprint(
        config=valid_config,
        split=valid_split,
        data_root=data_root,
        repository=repository,
    )

    assert baseline.payload["code"] != changed.payload["code"]
    assert baseline.digest != changed.digest


@pytest.mark.parametrize(
    argnames="dirty_state",
    argvalues=["staged", "unstaged", "untracked"],
)
def test_dirty_repository_is_rejected(
    tmp_path: Path,
    valid_config: ExperimentConfig,
    valid_split: DataSplit,
    dirty_state: str,
) -> None:
    data_root, repository = prepare_roots(root=tmp_path)
    if dirty_state == "untracked":
        dirty_path = repository / "new_file.py"
    else:
        dirty_path = repository / "src/moe_experiments/example.py"
    dirty_path.write_text(data="dirty content\n", encoding="utf-8")
    if dirty_state == "staged":
        run_git(repository=repository, arguments=["add", str(dirty_path)])

    with pytest.raises(expected_exception=ValueError, match="clean"):
        compute_fingerprint(
            config=valid_config,
            split=valid_split,
            data_root=data_root,
            repository=repository,
        )


def test_ignored_repository_file_does_not_change_fingerprint(
    tmp_path: Path,
    valid_config: ExperimentConfig,
    valid_split: DataSplit,
) -> None:
    data_root, repository = prepare_roots(root=tmp_path)
    baseline = compute_fingerprint(
        config=valid_config,
        split=valid_split,
        data_root=data_root,
        repository=repository,
    )
    (repository / "ignored.txt").write_text(
        data="ignored content\n", encoding="utf-8"
    )

    ignored_added = compute_fingerprint(
        config=valid_config,
        split=valid_split,
        data_root=data_root,
        repository=repository,
    )
    expected = expected_payload(
        config=valid_config,
        split=valid_split,
        data_root=data_root,
        repository=repository,
    )

    assert baseline.payload == expected
    assert baseline.digest == expected_digest(payload=expected)
    assert ignored_added.payload == expected
    assert ignored_added.digest == expected_digest(payload=expected)
    assert baseline.digest == ignored_added.digest


def test_git_errors_propagate_for_non_repository(
    tmp_path: Path,
    valid_config: ExperimentConfig,
    valid_split: DataSplit,
) -> None:
    data_root, _ = prepare_roots(root=tmp_path)
    non_repository = tmp_path / "not-a-repository"
    non_repository.mkdir()

    with pytest.raises(expected_exception=subprocess.CalledProcessError):
        compute_fingerprint(
            config=valid_config,
            split=valid_split,
            data_root=data_root,
            repository=non_repository,
        )


def test_missing_dataset_file_error_propagates(
    tmp_path: Path,
    valid_config: ExperimentConfig,
    valid_split: DataSplit,
) -> None:
    data_root, repository = prepare_roots(root=tmp_path)
    missing_file = data_root / "cifar-100-python" / "meta"
    missing_file.unlink()

    with pytest.raises(expected_exception=FileNotFoundError):
        compute_fingerprint(
            config=valid_config,
            split=valid_split,
            data_root=data_root,
            repository=repository,
        )
