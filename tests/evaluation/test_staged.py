import hashlib
import json
import math
import shutil
import subprocess
from collections.abc import Callable, Iterator
from contextlib import contextmanager
from dataclasses import dataclass
from functools import cache
from io import StringIO
from itertools import islice
from pathlib import Path
from typing import override
from urllib.parse import unquote, urlparse

import pytest
import torch
import yaml
from lightning.pytorch import Callback, LightningModule, Trainer
from loguru import logger as loguru_logger
from mlflow.entities import Run
from mlflow.tracking.client import MlflowClient
from torchvision.datasets import FakeData
from typer.testing import CliRunner, Result

from moe_experiments.cli import app
from moe_experiments.models.moe.router import SoftTopKRouter
from moe_experiments.training.module import ClassificationModule
from tests.data.conftest import cifar_archive as cifar_archive
from tests.data.test_datamodule import DatasetBoundary
from tests.data.test_datamodule import dataset_boundary as dataset_boundary
from tests.training.conftest import device_advisories, loader_advisory
from tests.training.test_entrypoint import arguments as arguments
from tests.training.test_entrypoint import (
    attach_training_callback,
    invoke,
    published_best_checkpoint,
)
from tests.training.test_tracking import (
    capture_sqlalchemy_deprecation as capture_sqlalchemy_deprecation,
)

_ROOT: Path = Path(__file__).resolve().parents[2]
_MAGNITUDE: float = 2.0


@cache
def fake_test_labels() -> tuple[int, ...]:
    # FakeData's seeded labels are independent of every prediction.
    dataset = FakeData(
        size=10000,
        image_size=(3, 32, 32),
        num_classes=100,
        random_offset=50000,
    )
    return tuple(int(dataset[index][1]) for index in range(10000))


def expected_metrics(*, predicted: int) -> dict[str, float]:
    # The selected head has zero weights, so every logit vector is its bias.
    correct = fake_test_labels().count(predicted)
    return {
        "test_accuracy": correct / 10000,
        "test_loss": math.log(math.exp(_MAGNITUDE) + 99)
        - _MAGNITUDE * correct / 10000,
    }


class SelectFirstEpoch(Callback):
    """Make epoch 0 the Best by predicting a frequent, then rare, label."""

    @override
    def on_validation_epoch_start(
        self, trainer: Trainer, pl_module: LightningModule
    ) -> None:
        assert isinstance(pl_module, ClassificationModule)
        loader = trainer.val_dataloaders
        assert isinstance(loader, torch.utils.data.DataLoader)
        assert isinstance(trainer.limit_val_batches, int)
        labels = [
            int(label)
            for _, targets in islice(loader, trainer.limit_val_batches)
            for label in targets
        ]
        counts = [labels.count(label) for label in range(100)]
        chooser = max if trainer.current_epoch == 0 else min
        predicted = chooser(range(100), key=counts.__getitem__)
        with torch.no_grad():
            pl_module.model.head.weight.zero_()
            pl_module.model.head.bias.zero_()
            pl_module.model.head.bias[predicted] = _MAGNITUDE


@dataclass
class Source:
    client: MlflowClient
    experiment_id: str
    run_id: str
    tracking: Path
    root: Path
    repository: Path
    checkpoint_artifact: str
    checkpoint_sha256: str
    checkpoint: Path
    checkpoint_bytes: bytes
    predicted: int
    config: object

    def evaluate_arguments(self) -> list[str]:
        return [
            "evaluate",
            "--tracking-dir",
            str(object=self.tracking),
            "--run-id",
            self.run_id,
            "--root",
            str(object=self.root),
            "--repository",
            str(object=self.repository),
        ]

    def recover_arguments(
        self, *, attempt: str, retry: bool = False
    ) -> list[str]:
        command = [
            "recover",
            "evaluation",
            "--tracking-dir",
            str(object=self.tracking),
            "--run-id",
            attempt,
            "--confirm-not-running",
        ]
        if retry:
            command += [
                "--retry-inference",
                "--root",
                str(object=self.root),
                "--repository",
                str(object=self.repository),
            ]
        return command

    def attempts(self) -> list[Run]:
        runs = self.client.search_runs(
            experiment_ids=[self.experiment_id],
            filter_string=f"tags.source_run_id = '{self.run_id}'",
        )
        return sorted(
            runs, key=lambda run: int(run.data.tags["evaluation_attempt"])
        )

    def source_run(self) -> Run:
        return self.client.get_run(run_id=self.run_id)

    def staging(self, run_id: str) -> Path:
        return self.tracking / "staging" / run_id


def make_source(
    *,
    arguments: list[str],
    device: torch.device,
    tmp_path: Path,
    soft: bool = False,
) -> Source:
    recipe = tmp_path / "recipe.yaml"
    values = yaml.safe_load(stream=recipe.read_text(encoding="utf-8"))
    values["data"]["batch_size"] = 4096
    values["optim"]["accumulate_grad_batches"] = 1
    values["runtime"]["limit_train_batches"] = 1
    values["runtime"]["limit_val_batches"] = 1
    if soft:
        values["model"]["num_layers"] = 2
        values["model"]["moe"] = {
            "num_experts": 3,
            "expert_hidden_dim": 7,
            "top_k": 1,
            "capacity_factor": 0.75,
            "aux_loss_weight": 0.0,
            "routing_mode": "soft_moe",
            "k_target": 1.25,
            "alpha_start": 4.0,
            "alpha_end": 1.0,
            "tau": 0.75,
            "hard_threshold_coeff": 2.0,
        }
    recipe.write_text(data=yaml.safe_dump(data=values), encoding="utf-8")
    with attach_training_callback(factory=SelectFirstEpoch):
        invoke(
            arguments=arguments,
            device=device,
            expect_mps_determinism_warnings=soft,
        )
    tracking = tmp_path / "tracking"
    client = MlflowClient(tracking_uri=f"sqlite:///{tracking / 'mlflow.db'}")
    experiment = client.get_experiment_by_name(name="entrypoint-tests")
    assert experiment is not None
    (run,) = client.search_runs(experiment_ids=[experiment.experiment_id])
    record = json.loads(
        s=Path(
            client.download_artifacts(
                run_id=run.info.run_id,
                path="recovery/best.json",
                dst_path=str(object=tmp_path / "record"),
            )
        ).read_text(encoding="utf-8")
    )
    checkpoint = published_best_checkpoint(
        client=client,
        run_id=run.info.run_id,
        destination=tmp_path / "selected",
    )
    saved = torch.load(f=checkpoint, weights_only=True)
    assert saved["epoch"] == 0
    head = saved["state_dict"]["model.head.weight"]
    assert not head.any()
    predicted = int(saved["state_dict"]["model.head.bias"].argmax())
    _, config = download_json(
        client=client,
        run_id=run.info.run_id,
        path="config/resolved.json",
        destination=tmp_path / "source-config",
    )
    return Source(
        client=client,
        experiment_id=experiment.experiment_id,
        run_id=run.info.run_id,
        tracking=tracking,
        root=Path(arguments[arguments.index("--root") + 1]),
        repository=Path(arguments[arguments.index("--repository") + 1]),
        checkpoint_artifact=record["checkpoint"],
        checkpoint_sha256=record["checkpoint_sha256"],
        checkpoint=checkpoint,
        checkpoint_bytes=checkpoint.read_bytes(),
        predicted=predicted,
        config=config,
    )


@pytest.fixture
def source(
    arguments: list[str],
    device: torch.device,
    tmp_path: Path,
    dataset_boundary: DatasetBoundary,
) -> Source:
    return make_source(arguments=arguments, device=device, tmp_path=tmp_path)


def run_cli(*, arguments: list[str], device: torch.device) -> Result:
    previous = torch.are_deterministic_algorithms_enabled()
    warn_only = torch.is_deterministic_algorithms_warn_only_enabled()
    benchmark = torch.backends.cudnn.benchmark
    try:
        with (
            device_advisories(
                device=device, allow_mps_determinism_warnings=True
            ),
            loader_advisory(stage="test"),
        ):
            return CliRunner().invoke(app=app, args=arguments)
    finally:
        torch.use_deterministic_algorithms(mode=previous, warn_only=warn_only)
        torch.backends.cudnn.benchmark = benchmark


def succeed(*, arguments: list[str], device: torch.device) -> Result:
    result = run_cli(arguments=arguments, device=device)
    if result.exception is not None and not isinstance(
        result.exception, SystemExit
    ):
        raise result.exception
    assert result.exit_code == 0, result.output
    return result


def fail(*, arguments: list[str], device: torch.device) -> BaseException:
    result = run_cli(arguments=arguments, device=device)
    assert result.exit_code != 0, result.output
    assert result.exception is not None
    return result.exception


@contextmanager
def head_forward_hook(
    *, action: Callable[[], None] | None
) -> Iterator[list[torch.Tensor]]:
    outputs: list[torch.Tensor] = []

    def observe(
        module: torch.nn.Module,
        inputs: tuple[object, ...],
        output: object,
    ) -> None:
        if (
            isinstance(output, torch.Tensor)
            and output.ndim == 2
            and output.shape[1] == 100
            and type(module) is torch.nn.Linear
        ):
            outputs.append(output)
            if action is not None:
                action()

    handle = torch.nn.modules.module.register_module_forward_hook(hook=observe)
    try:
        yield outputs
    finally:
        handle.remove()


def artifact_directory(*, client: MlflowClient, run_id: str) -> Path:
    return Path(
        unquote(
            string=urlparse(
                url=client.get_run(run_id=run_id).info.artifact_uri
            ).path
        )
    )


def download_json(
    *, client: MlflowClient, run_id: str, path: str, destination: Path
) -> tuple[bytes, dict[str, object]]:
    destination.mkdir(parents=True, exist_ok=True)
    local = Path(
        client.download_artifacts(
            run_id=run_id, path=path, dst_path=str(object=destination)
        )
    )
    content = local.read_bytes()
    return content, json.loads(s=content)


def git_status() -> str:
    return subprocess.run(
        args=[
            "git",
            "--no-pager",
            "-C",
            str(object=_ROOT),
            "status",
            "--porcelain",
        ],
        check=True,
        capture_output=True,
        text=True,
    ).stdout


def assert_verified_attempt(
    *,
    source: Source,
    attempt: Run,
    number: int,
    previous: str | None,
    destination: Path,
) -> dict[str, object]:
    attempt_id = attempt.info.run_id
    tags = attempt.data.tags
    assert attempt.info.status == "FINISHED"
    assert attempt.info.experiment_id == source.experiment_id
    assert tags["mlflow.parentRunId"] == source.run_id
    assert tags["source_run_id"] == source.run_id
    assert tags["evaluation_protocol"] == "staged-v1"
    assert tags["evaluation_attempt"] == str(object=number)
    assert tags["publication_state"] == "verified"
    assert tags["checkpoint_artifact"] == source.checkpoint_artifact
    assert tags["checkpoint_sha256"] == source.checkpoint_sha256
    assert tags["git_commit"] == source.source_run().data.tags["git_commit"]
    assert tags["git_dirty"] == "false"
    assert tags.get("previous_evaluation_run_id") == previous
    content, payload = download_json(
        client=source.client,
        run_id=attempt_id,
        path="evaluation/results.json",
        destination=destination,
    )
    assert tags["results_sha256"] == hashlib.sha256(string=content).hexdigest()
    expected = expected_metrics(predicted=source.predicted)
    metrics = payload.pop("metrics")
    assert isinstance(metrics, dict)
    assert payload == {
        "schema_version": 1,
        "source_run_id": source.run_id,
        "evaluation_run_id": attempt_id,
        "attempt": number,
        "previous_evaluation_run_id": previous,
        "checkpoint_artifact": source.checkpoint_artifact,
        "checkpoint_sha256": source.checkpoint_sha256,
        "selected_epoch": 0,
        "selected_global_step": 1,
        "sample_count": 10000,
    }
    assert expected.keys() <= metrics.keys()
    assert all(key.startswith("test_") for key in metrics)
    for key, value in expected.items():
        assert metrics[key] == pytest.approx(expected=value)
    for key, value in metrics.items():
        assert math.isfinite(value)
        (point,) = source.client.get_metric_history(run_id=attempt_id, key=key)
        assert point.step == 1
        assert point.value == pytest.approx(expected=value)
    _, config = download_json(
        client=source.client,
        run_id=attempt_id,
        path="config/resolved.json",
        destination=destination / "config",
    )
    assert config == source.config
    assert not source.staging(attempt_id).exists()
    return metrics


@pytest.mark.parametrize(
    argnames=("soft", "async_logging"),
    argvalues=[(False, False), (True, False), (False, True)],
    ids=["dense", "soft", "background-logging"],
)
def test_evaluation_publishes_selected_best_once_and_skips_reruns(
    arguments: list[str],
    dataset_boundary: DatasetBoundary,
    device: torch.device,
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    soft: bool,
    async_logging: bool,
) -> None:
    if async_logging:
        # Regression: a queued MLflow write is not yet visible to readers.
        monkeypatch.setenv(name="MLFLOW_ENABLE_ASYNC_LOGGING", value="true")
        monkeypatch.setenv(
            name="MLFLOW_ASYNC_LOGGING_BUFFERING_SECONDS", value="1"
        )
    source = make_source(
        arguments=arguments, device=device, tmp_path=tmp_path, soft=soft
    )
    saved = torch.load(
        f=source.checkpoint,
        weights_only=True,
    )
    before = source.source_run()
    git_before = git_status()
    owners: list[ClassificationModule] = []
    batches: list[int] = []
    alphas: list[float] = []

    def register(
        module: torch.nn.Module, name: str, child: torch.nn.Module | None
    ) -> None:
        if isinstance(module, ClassificationModule) and name == "model":
            owners.append(module)

    def observe(
        module: torch.nn.Module,
        inputs: tuple[object, ...],
        kwargs: dict[str, object],
        output: object,
    ) -> None:
        if isinstance(module, SoftTopKRouter):
            alpha = kwargs["alpha"]
            assert isinstance(alpha, torch.Tensor)
            alphas.append(alpha.item())
        if owners and module is owners[-1].model.head:
            if not batches:
                (attempt,) = source.attempts()
                assert (
                    source.source_run().data.tags.get("evaluation_run_id")
                    == attempt.info.run_id
                )
            # Regression: scratch artifacts must not change repository status.
            assert git_status() == git_before
            assert isinstance(output, torch.Tensor)
            assert not torch.is_grad_enabled()
            owner = owners[-1]
            assert not owner.training
            assert not owner.trainer.optimizers
            assert owner.trainer.limit_test_batches == 1.0
            assert owner.trainer.precision == "32-true"
            assert torch.are_deterministic_algorithms_enabled()
            assert torch.is_deterministic_algorithms_warn_only_enabled()
            assert not torch.backends.cudnn.benchmark
            for key, value in owner.state_dict().items():
                torch.testing.assert_close(
                    actual=value.cpu(),
                    expected=saved["state_dict"][key].cpu(),
                    atol=0.0,
                    rtol=0.0,
                )
            batches.append(output.shape[0])

    registration = (
        torch.nn.modules.module.register_module_module_registration_hook(
            hook=register
        )
    )
    hook = torch.nn.modules.module.register_module_forward_hook(
        hook=observe, with_kwargs=True
    )
    try:
        succeed(arguments=source.evaluate_arguments(), device=device)
    finally:
        registration.remove()
        hook.remove()

    assert batches == [4096, 4096, 1808]
    assert dataset_boundary.calls == [True, True, False]
    if soft:
        assert set(alphas) == {saved["state_dict"]["soft_alpha"].item()}
    attempts = source.attempts()
    assert len(attempts) == 1
    (attempt,) = attempts
    metrics = assert_verified_attempt(
        source=source,
        attempt=attempt,
        number=1,
        previous=None,
        destination=tmp_path / "downloads",
    )
    if soft:
        assert any(key.startswith("test_moe_layer_") for key in metrics)
    after = source.source_run()
    assert after.info.status == "FINISHED"
    assert after.data.metrics == before.data.metrics
    assert after.data.tags == {
        **before.data.tags,
        "evaluation_run_id": attempt.info.run_id,
    }
    assert source.checkpoint.read_bytes() == source.checkpoint_bytes

    skipped_output = StringIO()
    handler = loguru_logger.add(
        sink=skipped_output, format="{level} {message}"
    )
    try:
        with head_forward_hook(action=None) as forwards:
            succeed(arguments=source.evaluate_arguments(), device=device)
        skipped_messages = skipped_output.getvalue()
    finally:
        loguru_logger.remove(handler_id=handler)
    assert not forwards
    assert source.run_id in skipped_messages
    assert attempt.info.run_id in skipped_messages
    (unchanged,) = source.attempts()
    assert unchanged.info.run_id == attempt.info.run_id
    for key in metrics:
        assert (
            len(
                source.client.get_metric_history(
                    run_id=attempt.info.run_id, key=key
                )
            )
            == 1
        )


def test_invalid_published_results_are_errors_not_permission_to_rerun(
    source: Source, device: torch.device, tmp_path: Path
) -> None:
    succeed(arguments=source.evaluate_arguments(), device=device)
    attempts = source.attempts()
    assert len(attempts) == 1
    (attempt,) = attempts
    attempt_id = attempt.info.run_id
    source.client.set_tag(
        run_id=attempt_id, key="results_sha256", value="0" * 64
    )

    with head_forward_hook(action=None) as forwards:
        fail(arguments=source.evaluate_arguments(), device=device)
        fail(
            arguments=source.recover_arguments(attempt=attempt_id),
            device=device,
        )
        fail(
            arguments=source.recover_arguments(attempt=attempt_id, retry=True),
            device=device,
        )
    assert not forwards
    (unchanged,) = source.attempts()
    assert unchanged.info.status == "FINISHED"


def corrupt_best_checkpoint(source: Source) -> None:
    path = (
        artifact_directory(client=source.client, run_id=source.run_id)
        / source.checkpoint_artifact
    )
    path.write_bytes(data=b"corrupt" + path.read_bytes())


@pytest.mark.parametrize(
    argnames="defect",
    argvalues=["failed-source", "missing-data", "corrupt-checkpoint"],
)
def test_preflight_failures_leave_no_reservation_or_staging(
    source: Source, device: torch.device, defect: str
) -> None:
    if defect == "failed-source":
        source.client.set_terminated(run_id=source.run_id, status="FAILED")
    elif defect == "missing-data":
        shutil.rmtree(path=source.root / "cifar-100-python")
    else:
        corrupt_best_checkpoint(source=source)

    with head_forward_hook(action=None) as forwards:
        fail(arguments=source.evaluate_arguments(), device=device)

    assert not forwards
    assert not source.attempts()
    runs = source.client.search_runs(experiment_ids=[source.experiment_id])
    assert [run.info.run_id for run in runs] == [source.run_id]
    assert "evaluation_run_id" not in source.source_run().data.tags
    staging = source.tracking / "staging"
    assert not staging.exists() or not list(staging.iterdir())
    if defect == "missing-data":
        assert not (source.root / "cifar-100-python").exists()


def test_unreserved_orphan_attempt_stops_evaluation_without_inference(
    source: Source, device: torch.device
) -> None:
    orphan = source.client.create_run(
        experiment_id=source.experiment_id,
        tags={
            "mlflow.parentRunId": source.run_id,
            "source_run_id": source.run_id,
            "evaluation_protocol": "staged-v1",
            "evaluation_attempt": "1",
            "publication_state": "pending",
            "checkpoint_artifact": source.checkpoint_artifact,
            "checkpoint_sha256": source.checkpoint_sha256,
        },
    )
    orphan_id = orphan.info.run_id
    source.client.set_terminated(run_id=orphan_id, status="FAILED")

    with head_forward_hook(action=None) as forwards:
        error = fail(arguments=source.evaluate_arguments(), device=device)
        recover_error = fail(
            arguments=source.recover_arguments(attempt=orphan_id, retry=False),
            device=device,
        )

    assert not forwards
    assert isinstance(error, ValueError)
    assert orphan_id in str(error)
    assert isinstance(recover_error, ValueError)
    assert [run.info.run_id for run in source.attempts()] == [orphan_id]
    assert "evaluation_run_id" not in source.source_run().data.tags
    assert source.client.get_run(run_id=orphan_id).info.status == "FAILED"
    staging = source.tracking / "staging"
    assert not staging.exists() or not list(staging.iterdir())


def test_failed_inference_requires_explicit_retry_of_latest_attempt(
    source: Source, device: torch.device, tmp_path: Path
) -> None:
    def interrupt() -> None:
        raise RuntimeError("injected inference failure")

    with head_forward_hook(action=interrupt):
        error = fail(arguments=source.evaluate_arguments(), device=device)
    assert isinstance(error, RuntimeError)
    assert "injected inference failure" in str(object=error)
    (first,) = source.attempts()
    first_id = first.info.run_id
    assert first.info.status == "FAILED"
    assert first.data.tags["publication_state"] == "pending"
    assert first.data.tags["evaluation_attempt"] == "1"
    assert "previous_evaluation_run_id" not in first.data.tags
    assert source.source_run().data.tags["evaluation_run_id"] == first_id
    assert source.staging(first_id).is_dir()
    assert not (source.staging(first_id) / "results.json").exists()
    assert not source.client.list_artifacts(run_id=first_id, path="evaluation")

    with head_forward_hook(action=None) as forwards:
        error = fail(arguments=source.evaluate_arguments(), device=device)
        assert "recover evaluation" in str(object=error)
        fail(
            arguments=source.recover_arguments(attempt=first_id),
            device=device,
        )
        missing_inputs = source.recover_arguments(attempt=first_id)
        missing_inputs.append("--retry-inference")
        fail(arguments=missing_inputs, device=device)
        unconfirmed = source.recover_arguments(attempt=first_id, retry=True)
        unconfirmed.remove("--confirm-not-running")
        fail(arguments=unconfirmed, device=device)
        source.client.set_tag(
            run_id=first_id, key="checkpoint_sha256", value="0" * 64
        )
        fail(
            arguments=source.recover_arguments(attempt=first_id, retry=True),
            device=device,
        )
    assert not forwards
    assert [run.info.run_id for run in source.attempts()] == [first_id]
    source.client.set_tag(
        run_id=first_id,
        key="checkpoint_sha256",
        value=source.checkpoint_sha256,
    )
    # A prior attempt left RUNNING after inspection is closed as FAILED.
    source.client.update_run(run_id=first_id, status="RUNNING")

    succeed(
        arguments=source.recover_arguments(attempt=first_id, retry=True),
        device=device,
    )

    first, second = source.attempts()
    assert first.info.run_id == first_id
    assert first.info.status == "FAILED"
    assert first.data.tags["publication_state"] == "pending"
    assert source.staging(first_id).is_dir()
    second_id = second.info.run_id
    assert_verified_attempt(
        source=source,
        attempt=second,
        number=2,
        previous=first_id,
        destination=tmp_path / "downloads",
    )
    assert source.source_run().data.tags["evaluation_run_id"] == first_id

    with head_forward_hook(action=None) as forwards:
        fail(
            arguments=source.recover_arguments(attempt=second_id, retry=True),
            device=device,
        )
        fail(
            arguments=source.recover_arguments(attempt=first_id, retry=True),
            device=device,
        )
        fail(
            arguments=source.recover_arguments(attempt=first_id),
            device=device,
        )
        succeed(arguments=source.evaluate_arguments(), device=device)
    assert not forwards
    assert len(source.attempts()) == 2


def test_retry_rejects_attempt_with_wrong_parent(
    source: Source, device: torch.device
) -> None:
    # Matching Best tags must not authorize retry for a mislinked attempt.
    attempt = source.client.create_run(
        experiment_id=source.experiment_id,
        tags={
            "source_run_id": source.run_id,
            "evaluation_protocol": "staged-v1",
            "evaluation_attempt": "1",
            "publication_state": "pending",
            "checkpoint_artifact": source.checkpoint_artifact,
            "checkpoint_sha256": source.checkpoint_sha256,
        },
    )
    attempt_id = attempt.info.run_id
    source.client.set_tag(
        run_id=attempt_id,
        key="mlflow.parentRunId",
        value=attempt_id,
        synchronous=True,
    )
    source.client.set_tag(
        run_id=source.run_id,
        key="evaluation_run_id",
        value=attempt_id,
        synchronous=True,
    )
    source.staging(attempt_id).mkdir(parents=True)

    with head_forward_hook(action=None) as forwards:
        result = run_cli(
            arguments=source.recover_arguments(attempt=attempt_id, retry=True),
            device=device,
        )

    assert not forwards, "Retry ran inference despite the wrong parent"
    assert result.exit_code != 0
    assert isinstance(result.exception, ValueError)
    assert "parent" in str(object=result.exception)
    assert [run.info.run_id for run in source.attempts()] == [attempt_id]
    assert source.client.get_run(run_id=attempt_id).info.status == "RUNNING"
    assert source.source_run().data.tags["evaluation_run_id"] == attempt_id


def test_failed_publication_recovers_staged_results_without_inference(
    source: Source, device: torch.device, tmp_path: Path
) -> None:
    locked: list[Path] = []

    def lock_attempt_artifacts() -> None:
        if not locked:
            (attempt,) = source.attempts()
            directory = artifact_directory(
                client=source.client, run_id=attempt.info.run_id
            )
            directory.chmod(mode=0o555)
            locked.append(directory)

    try:
        with head_forward_hook(action=lock_attempt_artifacts):
            fail(arguments=source.evaluate_arguments(), device=device)
    finally:
        for directory in locked:
            directory.chmod(mode=0o755)
    attempts = source.attempts()
    assert len(attempts) == 1
    (attempt,) = attempts
    attempt_id = attempt.info.run_id
    assert attempt.info.status == "FAILED"
    assert attempt.data.tags["publication_state"] == "pending"
    staged = source.staging(attempt_id) / "results.json"
    original = staged.read_bytes()
    payload = json.loads(s=original)
    assert payload["evaluation_run_id"] == attempt_id
    assert payload["sample_count"] == 10000

    with head_forward_hook(action=None) as forwards:
        fail(arguments=source.evaluate_arguments(), device=device)
        fail(
            arguments=source.recover_arguments(attempt=attempt_id, retry=True),
            device=device,
        )
        staged.write_text(
            data=json.dumps(obj={**payload, "attempt": 2}), encoding="utf-8"
        )
        fail(
            arguments=source.recover_arguments(attempt=attempt_id),
            device=device,
        )
        staged.write_bytes(data=original)
        succeed(
            arguments=source.recover_arguments(attempt=attempt_id),
            device=device,
        )
        (published,) = source.attempts()
        assert_verified_attempt(
            source=source,
            attempt=published,
            number=1,
            previous=None,
            destination=tmp_path / "downloads",
        )
        content, _ = download_json(
            client=source.client,
            run_id=attempt_id,
            path="evaluation/results.json",
            destination=tmp_path / "exact",
        )
        assert content == original
        stray = source.staging(attempt_id)
        stray.mkdir(parents=True)
        (stray / "results.json").write_bytes(data=original)
        succeed(
            arguments=source.recover_arguments(attempt=attempt_id),
            device=device,
        )
        assert not stray.exists()
        succeed(arguments=source.evaluate_arguments(), device=device)
    assert not forwards
    assert len(source.attempts()) == 1


def test_deleted_retry_attempt_blocks_further_evaluation(
    source: Source, device: torch.device
) -> None:
    # Regression: soft-deleting a successful retry must not hide it from
    # attempt-history checks and allow re-evaluating the test set.
    def interrupt() -> None:
        raise RuntimeError("injected inference failure")

    with head_forward_hook(action=interrupt):
        fail(arguments=source.evaluate_arguments(), device=device)
    (first,) = source.attempts()
    first_id = first.info.run_id

    succeed(
        arguments=source.recover_arguments(attempt=first_id, retry=True),
        device=device,
    )
    _, second = source.attempts()
    second_id = second.info.run_id
    source.client.delete_run(run_id=second_id)

    with head_forward_hook(action=None) as forwards:
        error = fail(
            arguments=source.recover_arguments(attempt=first_id, retry=True),
            device=device,
        )

    assert not forwards
    assert isinstance(error, ValueError)
    assert "deleted" in str(object=error).lower()
