import io
import sqlite3
from pathlib import Path

import pytest
from loguru import logger as loguru_logger
from mlflow.entities import ViewType
from mlflow.tracking.client import MlflowClient

from moe_experiments.tracking import LocalStore, failure_guard


def make_store(*, tmp_path: Path) -> tuple[LocalStore, str, list[str]]:
    store = LocalStore(directory=tmp_path / "tracking", create=True)
    experiment_id = store.client.create_experiment(
        name="tracking-tests", artifact_location=store.artifact_root.as_uri()
    )
    run_ids = [
        store.client.create_run(experiment_id=experiment_id).info.run_id
        for _ in range(3)
    ]
    return store, experiment_id, run_ids


def test_store_validates_layout_and_isolates_runs(tmp_path: Path) -> None:
    store, _, run_ids = make_store(tmp_path=tmp_path)

    assert store.isolated_run(run_id=run_ids[0]).info.run_id == run_ids[0]
    with pytest.raises(ValueError, match="single path component"):
        store.isolated_run(run_id="../other")

    database = sqlite3.connect(database=store.database_path)
    try:
        changed = database.execute(
            "UPDATE runs SET artifact_uri = ? WHERE run_uuid = ?",
            ((tmp_path / "other-run" / "artifacts").as_uri(), run_ids[1]),
        ).rowcount
        database.commit()
    finally:
        database.close()
    assert changed == 1

    with pytest.raises(ValueError, match="isolated artifact directory"):
        LocalStore(directory=store.directory).isolated_run(run_id=run_ids[1])


def test_paginated_search_returns_all_matching_runs(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    store, experiment_id, _ = make_store(tmp_path=tmp_path)
    for index in range(6):
        store.client.create_run(
            experiment_id=experiment_id, tags={"search_group": str(index % 2)}
        )
    original = MlflowClient.search_runs
    tokens: list[str | None] = []

    def limited_search(
        self: MlflowClient,
        experiment_ids: list[str],
        filter_string: str = "",
        run_view_type: int = ViewType.ACTIVE_ONLY,
        max_results: int = 1000,
        order_by: list[str] | None = None,
        page_token: str | None = None,
    ) -> object:
        result = original(
            self=self,
            experiment_ids=experiment_ids,
            filter_string=filter_string,
            run_view_type=run_view_type,
            max_results=min(max_results, 2),
            order_by=order_by,
            page_token=page_token,
        )
        tokens.append(result.token)
        return result

    monkeypatch.setattr(
        target=MlflowClient, name="search_runs", value=limited_search
    )

    matches = store.search_runs(
        experiment_ids=[experiment_id],
        filter_string="tags.search_group = '1'",
        run_view_type=ViewType.ALL,
    )

    assert len(matches) == 3
    assert all(run.data.tags["search_group"] == "1" for run in matches)
    assert any(token is not None for token in tokens)


def test_workspace_lifecycle_rejects_unsafe_paths(tmp_path: Path) -> None:
    store, _, run_ids = make_store(tmp_path=tmp_path)
    workspace = store.create_workspace(run_id=run_ids[0])
    marker = workspace / "marker"
    marker.write_text(data="retained", encoding="utf-8")

    with pytest.raises(FileExistsError):
        store.create_workspace(run_id=run_ids[0])

    store.remove_workspace(run_id=run_ids[0])
    store.remove_workspace(run_id=run_ids[0])
    assert not workspace.exists()

    (store.directory / "staging").rmdir()
    (store.directory / "staging").symlink_to(target=tmp_path / "outside")
    with pytest.raises(ValueError, match="symlink"):
        store.workspace(run_id=run_ids[1])


def test_validate_attempt_chain_uses_caller_tag_names(tmp_path: Path) -> None:
    store, _, run_ids = make_store(tmp_path=tmp_path)
    for run_id, attempt, previous in (
        (run_ids[0], "1", None),
        (run_ids[1], "2", run_ids[0]),
        (run_ids[2], "3", run_ids[1]),
    ):
        store.client.set_tag(run_id=run_id, key="try_number", value=attempt)
        if previous is not None:
            store.client.set_tag(
                run_id=run_id, key="prior_try_id", value=previous
            )

    ordered = store.validate_attempt_chain(
        attempts=[
            store.client.get_run(run_id=run_id) for run_id in reversed(run_ids)
        ],
        attempt_tag="try_number",
        previous_tag="prior_try_id",
    )

    assert [run.info.run_id for run in ordered] == run_ids
    broken = store.client.get_run(run_id=run_ids[2])
    store.client.set_tag(
        run_id=broken.info.run_id, key="prior_try_id", value=run_ids[0]
    )
    with pytest.raises(ValueError, match="predecessor"):
        store.validate_attempt_chain(
            attempts=[
                store.client.get_run(run_id=run_id) for run_id in run_ids
            ],
            attempt_tag="try_number",
            previous_tag="prior_try_id",
        )


def test_failure_guard_records_failure_without_masking_error(
    tmp_path: Path,
) -> None:
    store, _, run_ids = make_store(tmp_path=tmp_path)

    with (
        pytest.raises(OSError, match="original failure"),
        failure_guard(
            client=store.client, run_id=run_ids[0], known_running=True
        ),
    ):
        raise OSError("original failure")
    assert store.client.get_run(run_id=run_ids[0]).info.status == "FAILED"

    with (
        pytest.raises(KeyboardInterrupt),
        failure_guard(client=store.client, run_id=run_ids[1]),
    ):
        raise KeyboardInterrupt
    assert store.client.get_run(run_id=run_ids[1]).info.status == "KILLED"

    store.client.set_terminated(run_id=run_ids[2], status="FINISHED")
    with (
        pytest.raises(OSError, match="late cleanup"),
        failure_guard(client=store.client, run_id=run_ids[2]),
    ):
        raise OSError("late cleanup")
    assert store.client.get_run(run_id=run_ids[2]).info.status == "FINISHED"


def test_failure_guard_does_not_log_finished_run_cleanup_as_mlflow_failure(
    tmp_path: Path,
) -> None:
    store, _, run_ids = make_store(tmp_path=tmp_path)
    store.client.set_terminated(run_id=run_ids[0], status="FINISHED")
    output = io.StringIO()
    handler = loguru_logger.add(sink=output, format="{level} {message}")

    try:
        # Late cleanup errors must not be mistaken for failed MLflow updates.
        with (
            pytest.raises(OSError, match="late cleanup"),
            failure_guard(client=store.client, run_id=run_ids[0]),
        ):
            raise OSError("late cleanup")
    finally:
        loguru_logger.remove(handler_id=handler)

    assert "Could not record failure" not in output.getvalue()
    assert store.client.get_run(run_id=run_ids[0]).info.status == "FINISHED"
