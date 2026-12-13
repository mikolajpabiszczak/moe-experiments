import shutil
from pathlib import Path

import pytest
import torch
import yaml
from mlflow.entities import Run
from mlflow.tracking.client import MlflowClient

from moe_experiments.routing.capture import load_verified_capture
from tests.data.conftest import cifar_archive as cifar_archive
from tests.data.test_datamodule import DatasetBoundary
from tests.data.test_datamodule import dataset_boundary as dataset_boundary
from tests.evaluation.test_staged import (
    Source,
    artifact_directory,
    fail,
    fake_test_labels,
    head_forward_hook,
    make_source,
    run_cli,
    succeed,
)
from tests.training.conftest import device_advisories
from tests.training.test_entrypoint import arguments as arguments
from tests.training.test_tracking import (
    capture_sqlalchemy_deprecation as capture_sqlalchemy_deprecation,
)


@pytest.fixture
def source(
    arguments: list[str],
    dataset_boundary: DatasetBoundary,
    device: torch.device,
    tmp_path: Path,
) -> Source:
    recipe = tmp_path / "recipe.yaml"
    values = yaml.safe_load(stream=recipe.read_text(encoding="utf-8"))
    values["model"]["num_layers"] = 2
    values["model"]["moe"] = {
        "num_experts": 3,
        "expert_hidden_dim": 7,
        "top_k": 2,
        "capacity_factor": 0.75,
        "aux_loss_weight": 0.01,
    }
    recipe.write_text(data=yaml.safe_dump(data=values), encoding="utf-8")
    with device_advisories(device=device, allow_mps_determinism_warnings=True):
        return make_source(
            arguments=arguments, device=device, tmp_path=tmp_path
        )


def capture_arguments(*, source: Source) -> list[str]:
    return [
        "capture-routing",
        "--tracking-dir",
        str(object=source.tracking),
        "--run-id",
        source.run_id,
        "--root",
        str(object=source.root),
    ]


def captures(*, source: Source) -> list[Run]:
    runs = source.client.search_runs(experiment_ids=[source.experiment_id])
    return sorted(
        (run for run in runs if run.info.run_id != source.run_id),
        key=lambda run: run.info.start_time or 0,
    )


def test_capture_publishes_best_trace_and_reuses_without_evaluation(
    source: Source,
    device: torch.device,
) -> None:
    command = capture_arguments(source=source)
    before = source.source_run()
    with head_forward_hook(action=None) as forwards:
        succeed(arguments=command, device=device)
    attempts = captures(source=source)
    assert len(attempts) == 1, "Capture must create a separate MLflow run"
    (attempt,) = attempts
    attempt_id = attempt.info.run_id
    assert attempt.info.status == "FINISHED"
    assert attempt.data.tags["mlflow.parentRunId"] == source.run_id
    assert attempt.data.tags["checkpoint_sha256"] == source.checkpoint_sha256
    assert attempt.data.tags["publication_state"] == "verified"
    assert not attempt.data.metrics
    assert [batch.shape[0] for batch in forwards] == [4096, 4096, 1808]
    assert all(
        (batch.argmax(dim=1) == source.predicted).all().item()
        for batch in forwards
    )
    assert source.source_run().data.tags == before.data.tags
    assert source.source_run().data.metrics == before.data.metrics
    assert not source.attempts()

    artifact = artifact_directory(client=source.client, run_id=attempt_id)
    trace_path = artifact / "routing" / "trace.pt"
    trace = torch.load(f=trace_path, map_location="cpu", weights_only=True)
    assert trace["schema_version"] == 1
    assert trace["layer_indices"] == [0, 1]
    assert trace["tokens_per_image"] == 5
    assert trace["labels"].tolist() == list(fake_test_labels())
    torch.testing.assert_close(
        actual=trace["token_offsets"],
        expected=torch.arange(start=0, end=200001, step=2),
    )
    assert trace["expert_ids"].shape == (200000,)
    assert trace["gate_weights"].shape == (200000,)
    assert trace["gate_weights"].dtype == torch.float32
    assert trace["retained"].shape == (200000,)
    assert trace["retained"].any()
    assert not trace["retained"].all()

    with head_forward_hook(action=None) as forwards:
        succeed(arguments=command, device=device)
        trace_path.write_bytes(data=b"corrupted capture")
        fail(arguments=command, device=device)
    assert not forwards
    assert [run.info.run_id for run in captures(source=source)] == [attempt_id]

    succeed(arguments=source.evaluate_arguments(), device=device)
    assert len(source.attempts()) == 1


def test_load_verified_capture_is_read_only(
    source: Source,
    device: torch.device,
) -> None:
    succeed(arguments=capture_arguments(source=source), device=device)
    (attempt,) = captures(source=source)
    before = attempt.data.tags

    loaded = load_verified_capture(
        tracking_directory=source.tracking,
        capture_run_id=attempt.info.run_id,
    )

    assert loaded.capture_run_id == attempt.info.run_id
    assert loaded.source_run_id == source.run_id
    assert loaded.sample_count == 10000
    assert loaded.num_layers == 2
    assert loaded.top_k == 2
    refreshed = source.client.get_run(run_id=attempt.info.run_id)
    assert refreshed.data.tags == before
    assert refreshed.info.status == "FINISHED"
    assert not source.staging(attempt.info.run_id).exists()


def test_load_verified_capture_rejects_unverified_run(
    source: Source,
    device: torch.device,
) -> None:
    succeed(arguments=capture_arguments(source=source), device=device)
    (attempt,) = captures(source=source)
    source.client.set_tag(
        run_id=attempt.info.run_id, key="publication_state", value="pending"
    )

    with pytest.raises(ValueError, match="verified FINISHED"):
        load_verified_capture(
            tracking_directory=source.tracking,
            capture_run_id=attempt.info.run_id,
        )


def test_load_verified_capture_rejects_tampered_trace(
    source: Source,
    device: torch.device,
) -> None:
    succeed(arguments=capture_arguments(source=source), device=device)
    (attempt,) = captures(source=source)
    trace_path = (
        artifact_directory(client=source.client, run_id=attempt.info.run_id)
        / "routing"
        / "trace.pt"
    )
    trace_path.write_bytes(data=trace_path.read_bytes() + b"tampered")

    with pytest.raises(ValueError, match="evidence does not match"):
        load_verified_capture(
            tracking_directory=source.tracking,
            capture_run_id=attempt.info.run_id,
        )


def test_load_verified_capture_rejects_inactive_run(
    source: Source,
    device: torch.device,
) -> None:
    succeed(arguments=capture_arguments(source=source), device=device)
    (attempt,) = captures(source=source)
    source.client.delete_run(run_id=attempt.info.run_id)

    with pytest.raises(ValueError, match="active"):
        load_verified_capture(
            tracking_directory=source.tracking,
            capture_run_id=attempt.info.run_id,
        )


def stage_blocked_capture(
    *, source: Source, device: torch.device
) -> list[torch.Tensor]:
    command = capture_arguments(source=source)
    blocked: list[Path] = []

    def block_publication() -> None:
        if not blocked:
            (attempt,) = captures(source=source)
            directory = artifact_directory(
                client=source.client, run_id=attempt.info.run_id
            )
            directory.mkdir(parents=True, exist_ok=True)
            obstacle = directory / "routing"
            obstacle.write_text(data="artifact directory is blocked")
            blocked.append(obstacle)

    try:
        with head_forward_hook(action=block_publication) as forwards:
            fail(arguments=command, device=device)
    finally:
        for obstacle in blocked:
            obstacle.unlink()
    return forwards


def test_capture_recovers_complete_staging_without_another_pass(
    source: Source,
    device: torch.device,
) -> None:
    command = capture_arguments(source=source)
    forwards = stage_blocked_capture(source=source, device=device)
    assert [batch.shape[0] for batch in forwards] == [4096, 4096, 1808]
    (attempt,) = captures(source=source)
    attempt_id = attempt.info.run_id
    assert attempt.info.status == "FAILED"
    staged = source.staging(attempt_id) / "trace.pt"
    original = staged.read_bytes()

    confirmed = [*command, "--confirm-not-running"]
    with head_forward_hook(action=None) as forwards:
        fail(arguments=command, device=device)
        fail(arguments=[*confirmed, "--retry-inference"], device=device)
        succeed(arguments=confirmed, device=device)
    assert not forwards
    (published,) = captures(source=source)
    assert published.info.run_id == attempt_id
    assert published.info.status == "FINISHED"
    artifact = artifact_directory(client=source.client, run_id=attempt_id)
    assert (artifact / "routing" / "trace.pt").read_bytes() == original


def test_recovery_publication_failure_records_running_attempt_status(
    source: Source,
    device: torch.device,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # Regression: recovery publication errors left RUNNING capture attempts.
    command = capture_arguments(source=source)
    stage_blocked_capture(source=source, device=device)
    (attempt,) = captures(source=source)
    run_id = attempt.info.run_id
    assert attempt.info.status == "FAILED"

    cases: tuple[tuple[BaseException, str], ...] = (
        (OSError("injected recovery failure"), "FAILED"),
        (KeyboardInterrupt(), "KILLED"),
    )
    for error, status in cases:
        source.client.update_run(run_id=run_id, status="RUNNING")

        def fail_upload(
            self: MlflowClient,
            run_id: str,
            local_path: str,
            artifact_path: str | None = None,
            *,
            injected: BaseException = error,
        ) -> None:
            raise injected

        with monkeypatch.context() as patch:
            patch.setattr(
                target=MlflowClient, name="log_artifact", value=fail_upload
            )
            result = run_cli(
                arguments=[*command, "--confirm-not-running"], device=device
            )

        if isinstance(error, KeyboardInterrupt):
            assert isinstance(result.exception, SystemExit)
            assert result.exception.code == 130
        else:
            assert result.exception is error
        assert source.client.get_run(run_id=run_id).info.status == status


def test_capture_requires_confirmed_explicit_retry_after_partial_inference(
    source: Source,
    device: torch.device,
) -> None:
    command = capture_arguments(source=source)

    def interrupt_pass() -> None:
        raise RuntimeError("Stopped during synthetic capture")

    with head_forward_hook(action=interrupt_pass) as forwards:
        result = run_cli(arguments=command, device=device)
    assert isinstance(result.exception, RuntimeError)
    assert str(object=result.exception) == "Stopped during synthetic capture"
    assert len(forwards) == 1
    (previous,) = captures(source=source)
    assert previous.info.status == "FAILED"

    confirmed = [*command, "--confirm-not-running"]
    with head_forward_hook(action=None) as forwards:
        fail(arguments=command, device=device)
        fail(arguments=confirmed, device=device)
        fail(arguments=[*command, "--retry-inference"], device=device)
    assert not forwards

    succeed(arguments=[*confirmed, "--retry-inference"], device=device)
    prior, latest = captures(source=source)
    assert prior.info.run_id == previous.info.run_id
    assert prior.info.status == "FAILED"
    assert latest.info.status == "FINISHED"
    assert latest.data.tags["previous_capture_run_id"] == prior.info.run_id
    assert not source.attempts()


def test_capture_retries_after_corrupted_published_artifact_without_staging(
    source: Source,
    device: torch.device,
) -> None:
    # Regression: a corrupted published trace raised RuntimeError during
    # recovery and blocked --confirm-not-running --retry-inference.
    command = capture_arguments(source=source)
    stage_blocked_capture(source=source, device=device)
    (previous,) = captures(source=source)
    previous_id = previous.info.run_id
    assert previous.info.status == "FAILED"

    shutil.rmtree(path=source.staging(previous_id))
    routing_dir = (
        artifact_directory(client=source.client, run_id=previous_id)
        / "routing"
    )
    routing_dir.mkdir(parents=True, exist_ok=True)
    (routing_dir / "trace.pt").write_bytes(data=b"corrupted capture")

    confirmed = [*command, "--confirm-not-running"]
    without_retry = run_cli(arguments=confirmed, device=device)
    assert isinstance(without_retry.exception, ValueError)

    succeed(arguments=[*confirmed, "--retry-inference"], device=device)
    prior, latest = captures(source=source)
    assert prior.info.run_id == previous_id
    assert prior.info.status == "FAILED"
    assert latest.info.status == "FINISHED"
    assert latest.data.tags["previous_capture_run_id"] == previous_id
