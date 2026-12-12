from pathlib import Path

import pytest
from mlflow.tracking.client import MlflowClient

from moe_experiments.tracking import ArtifactPublisher, LocalStore


@pytest.fixture
def publisher_case(
    tmp_path: Path,
) -> tuple[ArtifactPublisher, LocalStore, str, Path]:
    store = LocalStore(directory=tmp_path / "tracking", create=True)
    experiment_id = store.client.create_experiment(
        name="artifact-tests", artifact_location=store.artifact_root.as_uri()
    )
    run_id = store.client.create_run(experiment_id=experiment_id).info.run_id
    workspace = store.create_workspace(run_id=run_id)
    return ArtifactPublisher(store=store), store, run_id, workspace


def downloaded(
    *, store: LocalStore, run_id: str, artifact: str, root: Path
) -> Path:
    return Path(
        store.client.download_artifacts(
            run_id=run_id, path=artifact, dst_path=str(object=root)
        )
    )


def test_publish_repairs_missing_and_mismatched_artifacts(
    publisher_case: tuple[ArtifactPublisher, LocalStore, str, Path],
    tmp_path: Path,
) -> None:
    publisher, store, run_id, workspace = publisher_case
    first = workspace / "first.bin"
    second = workspace / "second.bin"
    first.write_bytes(data=b"first payload")
    second.write_bytes(data=b"second payload")

    wrong = tmp_path / "wrong.bin"
    wrong.write_bytes(data=b"wrong")
    store.client.log_artifact(
        run_id=run_id,
        local_path=str(object=wrong),
        artifact_path="nested",
    )
    stored_path = (
        store.artifact_root / run_id / "artifacts" / "nested" / "wrong.bin"
    )
    stored_path.replace(
        store.artifact_root / run_id / "artifacts" / "nested" / "second.bin"
    )

    evidence = publisher.publish(
        run_id=run_id,
        files={"nested/first.bin": first, "nested/second.bin": second},
    )

    assert evidence["nested/first.bin"].bytes == first.stat().st_size
    assert evidence["nested/second.bin"].bytes == second.stat().st_size
    assert (
        downloaded(
            store=store,
            run_id=run_id,
            artifact="nested/first.bin",
            root=tmp_path / "first-download",
        ).read_bytes()
        == b"first payload"
    )
    assert (
        downloaded(
            store=store,
            run_id=run_id,
            artifact="nested/second.bin",
            root=tmp_path / "second-download",
        ).read_bytes()
        == b"second payload"
    )


def test_publish_preserves_mismatches_and_skips_matching_artifacts(
    publisher_case: tuple[ArtifactPublisher, LocalStore, str, Path],
) -> None:
    publisher, store, run_id, workspace = publisher_case
    source = workspace / "payload.bin"
    source.write_bytes(data=b"expected")
    artifact = store.artifact_root / run_id / "artifacts" / source.name
    artifact.parent.mkdir(parents=True, exist_ok=True)
    artifact.write_bytes(data=b"stored mismatch")

    # Non-destructive mode must retain mismatched bytes for manual recovery.
    with pytest.raises(ValueError, match="replacement is disabled"):
        publisher.publish(
            run_id=run_id,
            files={source.name: source},
            replace_mismatched=False,
        )
    assert artifact.read_bytes() == b"stored mismatch"

    artifact.write_bytes(data=source.read_bytes())
    before = artifact.stat()
    identity = publisher.publish(run_id=run_id, files={source.name: source})
    after = artifact.stat()

    assert identity[source.name].bytes == source.stat().st_size
    assert artifact.read_bytes() == source.read_bytes()
    assert (after.st_ino, after.st_mtime_ns) == (
        before.st_ino,
        before.st_mtime_ns,
    )


@pytest.mark.parametrize(
    "artifact", [".", "./payload.bin", "nested//payload.bin", "payload.bin/"]
)
def test_publish_rejects_noncanonical_artifact_paths(
    publisher_case: tuple[ArtifactPublisher, LocalStore, str, Path],
    artifact: str,
) -> None:
    publisher, _, run_id, workspace = publisher_case
    source = workspace / "payload.bin"
    source.write_bytes(data=b"payload")

    # Canonical paths prevent directory downloads and ambiguous targets.
    with pytest.raises(ValueError, match="safe run-relative path"):
        publisher.publish(run_id=run_id, files={artifact: source})


def test_publish_rejects_source_changed_after_expected_identity(
    publisher_case: tuple[ArtifactPublisher, LocalStore, str, Path],
) -> None:
    publisher, _, run_id, workspace = publisher_case
    source = workspace / "payload.bin"
    source.write_bytes(data=b"original")
    expected = publisher.publish(run_id=run_id, files={source.name: source})
    source.write_bytes(data=b"modified")

    # Regression: a source can change after capture but before upload.
    with pytest.raises(RuntimeError, match="changed during publication"):
        publisher.publish(
            run_id=run_id,
            files={source.name: source},
            expected=expected,
        )


def test_publish_rejects_source_filename_that_differs_from_artifact(
    publisher_case: tuple[ArtifactPublisher, LocalStore, str, Path],
) -> None:
    publisher, _, run_id, workspace = publisher_case
    source = workspace / "pending.bin"
    source.write_bytes(data=b"payload")

    # MLflow keeps the source filename, so renamed targets cannot be read back.
    with pytest.raises(ValueError, match="filename"):
        publisher.publish(run_id=run_id, files={"nested/final.bin": source})


@pytest.mark.parametrize("target_kind", ["symlink", "directory"])
def test_publish_rejects_unsafe_existing_artifact_targets(
    publisher_case: tuple[ArtifactPublisher, LocalStore, str, Path],
    tmp_path: Path,
    target_kind: str,
) -> None:
    publisher, store, run_id, workspace = publisher_case
    source = workspace / "payload.bin"
    source.write_bytes(data=b"payload")
    target = store.artifact_root / run_id / "artifacts" / "payload.bin"
    target.parent.mkdir(parents=True, exist_ok=True)
    outside = tmp_path / "outside.bin"
    if target_kind == "symlink":
        outside.write_bytes(data=b"untouched")
        target.symlink_to(outside)
    else:
        target.mkdir()

    # Existing non-files must not be treated as missing upload destinations.
    with pytest.raises(ValueError, match="regular file"):
        publisher.publish(run_id=run_id, files={"payload.bin": source})

    if target_kind == "symlink":
        assert outside.read_bytes() == b"untouched"


def test_verify_downloads_each_artifact_into_a_fresh_directory(
    publisher_case: tuple[ArtifactPublisher, LocalStore, str, Path],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    publisher, _, run_id, workspace = publisher_case
    files = {"one.bin": b"one", "two.bin": b"two"}
    for name, contents in files.items():
        (workspace / name).write_bytes(data=contents)
    evidence = publisher.publish(
        run_id=run_id,
        files={name: workspace / name for name in files},
    )

    original = MlflowClient.download_artifacts
    destinations: list[str] = []

    def observe_download(
        self: MlflowClient,
        run_id: str,
        path: str,
        dst_path: str | None = None,
    ) -> str:
        assert dst_path is not None
        destinations.append(dst_path)
        return original(
            self=self,
            run_id=run_id,
            path=path,
            dst_path=dst_path,
        )

    monkeypatch.setattr(
        target=MlflowClient, name="download_artifacts", value=observe_download
    )
    verified = publisher.verify(run_id=run_id, expected=evidence)

    assert verified == evidence
    assert len(destinations) == 2
    assert len(set(destinations)) == 2


def test_download_verified_isolates_repeated_destination_calls(
    publisher_case: tuple[ArtifactPublisher, LocalStore, str, Path],
    tmp_path: Path,
) -> None:
    publisher, _, run_id, workspace = publisher_case
    source = workspace / "payload.bin"
    source.write_bytes(data=b"verified payload")
    expected = publisher.publish(run_id=run_id, files={source.name: source})
    destination = tmp_path / "downloads"
    destination.mkdir()

    first = publisher.download_verified(
        run_id=run_id, expected=expected, destination=destination
    )
    second = publisher.download_verified(
        run_id=run_id, expected=expected, destination=destination
    )

    assert first[source.name].read_bytes() == b"verified payload"
    assert second[source.name].read_bytes() == b"verified payload"
    assert first[source.name].parent != second[source.name].parent


def test_download_verified_rejects_corrupt_bytes(
    publisher_case: tuple[ArtifactPublisher, LocalStore, str, Path],
    tmp_path: Path,
) -> None:
    publisher, store, run_id, workspace = publisher_case
    source = workspace / "payload.bin"
    source.write_bytes(data=b"expected payload")
    expected = publisher.publish(run_id=run_id, files={source.name: source})
    stored = store.artifact_root / run_id / "artifacts" / source.name
    stored.write_bytes(data=b"corrupt bytes")
    destination = tmp_path / "downloads"
    destination.mkdir()

    with pytest.raises(RuntimeError, match="readback verification"):
        publisher.download_verified(
            run_id=run_id, expected=expected, destination=destination
        )


def test_verify_rejects_corrupt_readback_before_commit(
    publisher_case: tuple[ArtifactPublisher, LocalStore, str, Path],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    publisher, store, run_id, workspace = publisher_case
    path = workspace / "payload.bin"
    path.write_bytes(data=b"expected bytes")
    evidence = publisher.publish(run_id=run_id, files={"payload.bin": path})
    original = MlflowClient.download_artifacts

    def corrupt_download(
        self: MlflowClient,
        run_id: str,
        path: str,
        dst_path: str | None = None,
    ) -> str:
        result = original(
            self=self,
            run_id=run_id,
            path=path,
            dst_path=dst_path,
        )
        Path(result).write_bytes(data=b"corrupt")
        return result

    monkeypatch.setattr(
        target=MlflowClient, name="download_artifacts", value=corrupt_download
    )
    with pytest.raises(RuntimeError, match="readback verification"):
        publisher.verify(run_id=run_id, expected=evidence)
    assert store.client.get_run(run_id=run_id).info.status == "RUNNING"


def test_commit_verifies_tags_status_and_removes_workspace(
    publisher_case: tuple[ArtifactPublisher, LocalStore, str, Path],
) -> None:
    publisher, store, run_id, workspace = publisher_case
    publisher.commit(
        run_id=run_id,
        evidence_tags={"payload_sha256": "a" * 64, "payload_bytes": "7"},
        run_kind="routing capture",
    )

    run = store.client.get_run(run_id=run_id)
    assert run.info.status == "FINISHED"
    assert run.data.tags["payload_sha256"] == "a" * 64
    assert run.data.tags["payload_bytes"] == "7"
    assert run.data.tags["publication_state"] == "verified"
    assert not workspace.exists()
