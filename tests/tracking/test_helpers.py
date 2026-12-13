import hashlib
import subprocess
from pathlib import Path

import pytest

from moe_experiments import tracking


def run_git(*, repository: Path, arguments: list[str]) -> str:
    result = subprocess.run(
        args=["git", "-C", str(object=repository), *arguments],
        check=True,
        capture_output=True,
        text=True,
    )
    return result.stdout.strip()


@pytest.fixture
def repository(tmp_path: Path) -> Path:
    root = tmp_path / "repository"
    root.mkdir()
    run_git(repository=root, arguments=["init", "--quiet"])
    run_git(
        repository=root,
        arguments=["config", "user.name", "Tracking Test"],
    )
    run_git(
        repository=root,
        arguments=[
            "config",
            "user.email",
            "tracking-test@example.invalid",
        ],
    )
    (root / ".gitignore").write_text(data="tracking/\n", encoding="utf-8")
    (root / "README.md").write_text(data="fixture\n", encoding="utf-8")
    run_git(repository=root, arguments=["add", "--all"])
    run_git(repository=root, arguments=["commit", "--quiet", "-m", "fixture"])
    return root


def test_git_helpers_report_commit_and_dirty_status(repository: Path) -> None:
    commit = run_git(repository=repository, arguments=["rev-parse", "HEAD"])

    assert (
        tracking.git_output(
            repository=repository, arguments=["rev-parse", "HEAD"]
        )
        == commit
    )
    assert tracking.git_provenance(
        repository=repository
    ) == tracking.GitProvenance(commit=commit, dirty=False)

    (repository / "untracked.txt").write_text(data="new\n", encoding="utf-8")

    assert tracking.git_provenance(
        repository=repository
    ) == tracking.GitProvenance(commit=commit, dirty=True)


def test_validate_tracking_directory_requires_all_store_paths_ignored(
    repository: Path,
) -> None:
    ignored = repository / "tracking"
    ignored.mkdir()

    tracking.validate_tracking_directory_for_repository(
        tracking_directory=ignored, repository_path=repository
    )

    (repository / ".gitignore").write_text(
        data="tracking/mlflow.db\n", encoding="utf-8"
    )
    with pytest.raises(ValueError, match="must be gitignored"):
        tracking.validate_tracking_directory_for_repository(
            tracking_directory=ignored, repository_path=repository
        )


def test_prepare_experiment_store_creates_and_reuses_local_experiment(
    tmp_path: Path,
) -> None:
    directory, client, experiment_id = tracking.prepare_experiment_store(
        tracking_directory=tmp_path / "tracking dir",
        experiment_name="shared-store",
    )

    assert directory == (tmp_path / "tracking dir").resolve()
    experiment = client.get_experiment(experiment_id=experiment_id)
    assert experiment.artifact_location == (directory / "artifacts").as_uri()

    reused_directory, reused_client, reused_id = (
        tracking.prepare_experiment_store(
            tracking_directory=directory, experiment_name="shared-store"
        )
    )
    assert reused_directory == directory
    assert reused_id == experiment_id
    reused_experiment = reused_client.get_experiment_by_name(
        name="shared-store"
    )
    assert reused_experiment is not None
    assert reused_experiment.experiment_id == experiment_id


def test_file_identity_measures_bytes_and_digest(tmp_path: Path) -> None:
    path = tmp_path / "artifact.bin"
    path.write_bytes(data=b"shared tracking identity")

    identity = tracking.file_identity(path=path)

    assert identity.sha256 == hashlib.sha256(path.read_bytes()).hexdigest()
    assert identity.bytes == path.stat().st_size
