"""Once-only staged-v1 final-test evaluation and its recovery."""

from __future__ import annotations

import math
import tempfile
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import override

from lightning.pytorch import Callback, LightningModule, Trainer
from loguru import logger
from mlflow.entities import Run, ViewType
from pydantic import BaseModel, ConfigDict, Field, model_validator
from torch import Tensor

from moe_experiments.data.datamodule import CIFAR100DataModule
from moe_experiments.tracking import (
    ArtifactPublisher,
    LocalStore,
    failure_guard,
)
from moe_experiments.tracking.artifacts import ArtifactIdentity, measure_file
from moe_experiments.training._durable_files import write_json
from moe_experiments.training._evaluation_eligibility import (
    finished_evaluation,
    recovery_history,
    retry_recovery,
    verify_finished_recovery,
)
from moe_experiments.training.build import prepare_inference
from moe_experiments.training.fingerprint import _git_output
from moe_experiments.training.module import ClassificationModule
from moe_experiments.training.publication import (
    PublishedTraining,
    verify_published_training,
)

_PROTOCOL = "staged-v1"
_TEST_SAMPLES = 10000
_RESULTS_ARTIFACT = "evaluation/results.json"


class _Results(BaseModel):
    model_config = ConfigDict(strict=True, extra="forbid", allow_inf_nan=False)

    schema_version: int = Field(ge=1, le=1)
    source_run_id: str
    evaluation_run_id: str
    attempt: int = Field(ge=1)
    previous_evaluation_run_id: str | None
    checkpoint_artifact: str
    checkpoint_sha256: str = Field(pattern=r"^[0-9a-f]{64}$")
    selected_epoch: int = Field(ge=0)
    selected_global_step: int = Field(gt=0)
    sample_count: int = Field(ge=_TEST_SAMPLES, le=_TEST_SAMPLES)
    metrics: dict[str, float]

    @model_validator(mode="after")
    def _test_metrics(self) -> _Results:
        if not {"test_loss", "test_accuracy"} <= self.metrics.keys() or any(
            not name.startswith("test_") for name in self.metrics
        ):
            raise ValueError("Results lack valid test metrics")
        return self


class _TestSamples(Callback):
    def __init__(self) -> None:
        self.count = 0

    @override
    def on_test_batch_end(
        self,
        trainer: Trainer,
        pl_module: LightningModule,
        outputs: Tensor | Mapping[str, object] | None,
        batch: Sequence[Tensor],
        batch_idx: int,
        dataloader_idx: int = 0,
    ) -> None:
        self.count += batch[0].shape[0]


def _tagged_attempts(*, store: LocalStore, source: Run) -> list[Run]:
    return store.search_runs(
        experiment_ids=[source.info.experiment_id],
        filter_string=f"tags.source_run_id = '{source.info.run_id}'",
        run_view_type=ViewType.ALL,
    )


def _validate_results(
    *, results: _Results, attempt: Run, published: PublishedTraining
) -> None:
    tags = attempt.data.tags
    if (
        tags.get("evaluation_protocol") != _PROTOCOL
        or results.evaluation_run_id != attempt.info.run_id
        or results.source_run_id != published.run_id
        or tags.get("source_run_id") != published.run_id
        or tags.get("mlflow.parentRunId") != published.run_id
        or str(object=results.attempt) != tags.get("evaluation_attempt")
        or results.previous_evaluation_run_id
        != tags.get("previous_evaluation_run_id")
        or results.checkpoint_artifact != tags.get("checkpoint_artifact")
        or results.checkpoint_sha256 != tags.get("checkpoint_sha256")
        or results.checkpoint_artifact != published.best_artifact
        or results.checkpoint_sha256 != published.best_sha256
        or results.selected_epoch != published.best_epoch
        or results.selected_global_step != published.best_global_step
    ):
        raise ValueError("Evaluation results do not match their attempt")


def _read_results(
    *, path: Path, attempt: Run, published: PublishedTraining
) -> _Results:
    if path.is_symlink() or not path.is_file():
        raise ValueError(f"Evaluation results are not a regular file: {path}")
    results = _Results.model_validate_json(
        json_data=path.read_text(encoding="utf-8")
    )
    _validate_results(results=results, attempt=attempt, published=published)
    return results


def _verify_finished(
    *,
    publisher: ArtifactPublisher,
    attempt: Run,
    published: PublishedTraining,
    temporary: Path,
) -> None:
    tags = attempt.data.tags
    if (
        attempt.info.status != "FINISHED"
        or tags.get("evaluation_protocol") != _PROTOCOL
        or tags.get("publication_state") != "verified"
    ):
        raise ValueError("Evaluation attempt lacks verified publication")
    destination = Path(
        tempfile.mkdtemp(dir=temporary, prefix="published-results-")
    )
    path = Path(
        publisher.store.client.download_artifacts(
            run_id=attempt.info.run_id,
            path=_RESULTS_ARTIFACT,
            dst_path=str(object=destination),
        )
    )
    if path.is_symlink() or not path.is_file():
        raise ValueError("Published evaluation results are not a regular file")
    digest, size = measure_file(path=path)
    expected = ArtifactIdentity(
        sha256=tags.get("results_sha256", ""), bytes=size
    )
    if digest != expected.sha256:
        raise ValueError("Published results digest does not match its tag")
    publisher.verify(
        run_id=attempt.info.run_id, expected={_RESULTS_ARTIFACT: expected}
    )
    _read_results(path=path, attempt=attempt, published=published)


def _reserve(
    *,
    store: LocalStore,
    source: Run,
    published: PublishedTraining,
    repository: Path,
    previous: Run | None,
) -> str:
    commit = _git_output(
        repository=repository, arguments=["rev-parse", "HEAD"]
    )
    dirty = bool(
        _git_output(
            repository=repository,
            arguments=["status", "--porcelain=v1", "--untracked-files=all"],
        )
    )
    number = (
        1
        if previous is None
        else int(previous.data.tags["evaluation_attempt"]) + 1
    )
    tags = {
        "mlflow.parentRunId": published.run_id,
        "source_run_id": published.run_id,
        "evaluation_protocol": _PROTOCOL,
        "evaluation_attempt": str(object=number),
        "publication_state": "pending",
        "checkpoint_artifact": published.best_artifact,
        "checkpoint_sha256": published.best_sha256,
        "git_commit": commit,
        "git_dirty": "true" if dirty else "false",
    }
    if previous is not None:
        tags["previous_evaluation_run_id"] = previous.info.run_id
    run = store.client.create_run(
        experiment_id=source.info.experiment_id,
        run_name=f"{published.config.name}-test",
        tags=tags,
    )
    run_id = run.info.run_id
    with failure_guard(client=store.client, run_id=run_id):
        store.client.log_dict(
            run_id=run_id,
            dictionary=published.config.model_dump(mode="json"),
            artifact_file="config/resolved.json",
        )
        if previous is None:
            # Inference must not start before MLflow records the reservation.
            store.client.set_tag(
                run_id=published.run_id,
                key="evaluation_run_id",
                value=run_id,
                synchronous=True,
            )
        store.create_workspace(run_id=run_id)
    return run_id


def _publish_results(
    *,
    publisher: ArtifactPublisher,
    run_id: str,
    path: Path,
    results: _Results,
) -> None:
    for key, value in results.metrics.items():
        history = publisher.store.client.get_metric_history(
            run_id=run_id, key=key
        )
        if history:
            if len(history) != 1 or (
                history[0].step != results.selected_global_step
                or history[0].value != value
            ):
                raise ValueError(
                    f"Attempt records a conflicting metric: {key}"
                )
            continue
        publisher.store.client.log_metric(
            run_id=run_id,
            key=key,
            value=value,
            step=results.selected_global_step,
            synchronous=True,
        )
    identities = publisher.publish(
        run_id=run_id, files={_RESULTS_ARTIFACT: path}
    )
    publisher.commit(
        run_id=run_id,
        evidence_tags={"results_sha256": identities[_RESULTS_ARTIFACT].sha256},
        run_kind="Evaluation",
    )


def _publish_staged_results(
    *,
    publisher: ArtifactPublisher,
    attempt: Run,
    published: PublishedTraining,
    workspace: Path,
) -> None:
    path = workspace / "results.json"
    results = _read_results(path=path, attempt=attempt, published=published)
    _publish_results(
        publisher=publisher,
        run_id=attempt.info.run_id,
        path=path,
        results=results,
    )


def _infer_and_publish(
    *,
    store: LocalStore,
    publisher: ArtifactPublisher,
    run_id: str,
    published: PublishedTraining,
    module: ClassificationModule,
    data_module: CIFAR100DataModule,
    temporary: Path,
) -> None:
    config = published.config
    with failure_guard(client=store.client, run_id=run_id):
        samples = _TestSamples()
        trainer = Trainer(
            accelerator=config.runtime.device,
            devices=1,
            precision=config.runtime.precision,
            deterministic="warn",
            benchmark=False,
            default_root_dir=temporary,
            limit_test_batches=1.0,
            logger=False,
            callbacks=[samples],
            enable_checkpointing=False,
            enable_progress_bar=False,
            enable_model_summary=False,
        )
        outputs = trainer.test(
            model=module, datamodule=data_module, verbose=False
        )
        if samples.count != _TEST_SAMPLES or len(outputs) != 1:
            raise ValueError("Evaluation must cover exactly 10000 examples")
        metrics = outputs[0]
        if any(not math.isfinite(value) for value in metrics.values()):
            raise ValueError("Evaluation returned non-finite test metrics")
        attempt = store.client.get_run(run_id=run_id)
        results = _Results(
            schema_version=1,
            source_run_id=published.run_id,
            evaluation_run_id=run_id,
            attempt=int(attempt.data.tags["evaluation_attempt"]),
            previous_evaluation_run_id=attempt.data.tags.get(
                "previous_evaluation_run_id"
            ),
            checkpoint_artifact=published.best_artifact,
            checkpoint_sha256=published.best_sha256,
            selected_epoch=published.best_epoch,
            selected_global_step=published.best_global_step,
            sample_count=samples.count,
            metrics={name: float(value) for name, value in metrics.items()},
        )
        workspace = store.workspace(run_id=run_id)
        write_json(
            path=workspace / "results.json",
            value=results.model_dump(mode="json"),
        )
        _publish_staged_results(
            publisher=publisher,
            attempt=attempt,
            published=published,
            workspace=workspace,
        )
    logger.info(
        "Evaluation run {} of source {} published", run_id, published.run_id
    )


def evaluate(
    *, tracking_directory: Path, run_id: str, root: Path, repository: Path
) -> None:
    """Evaluate a training run's Best weights once on the full test set.

    Args:
        tracking_directory: Local directory containing the tracking store.
        run_id: FINISHED staged-v1 training run to evaluate.
        root: Prepared official dataset root, never downloaded.
        repository: Directory used for read-only Git provenance.

    Raises:
        FileNotFoundError: If the tracking directory does not exist.
        ValueError: If the source, publication, reservation, or results are
            invalid.
        RuntimeError: If device setup, inference, or publication fails.
        OSError: If storage, data, or repository paths cannot be accessed.
    """
    store = LocalStore(directory=tracking_directory)
    publisher = ArtifactPublisher(store=store)
    with tempfile.TemporaryDirectory(
        dir=store.directory, prefix=".evaluation-"
    ) as temporary_name:
        temporary = Path(temporary_name)
        published = verify_published_training(
            tracking_directory=store.directory,
            run_id=run_id,
            destination=temporary,
        )
        source = store.client.get_run(run_id=run_id)
        finished = finished_evaluation(
            store=store,
            source=source,
            runs=_tagged_attempts(store=store, source=source),
        )
        if finished is not None:
            _verify_finished(
                publisher=publisher,
                attempt=finished,
                published=published,
                temporary=temporary,
            )
            logger.info(
                "Source {} already has verified evaluation run {}; skipping",
                run_id,
                finished.info.run_id,
            )
            return
        module, data_module = prepare_inference(published=published, root=root)
        attempt_id = _reserve(
            store=store,
            source=source,
            published=published,
            repository=repository,
            previous=None,
        )
        _infer_and_publish(
            store=store,
            publisher=publisher,
            run_id=attempt_id,
            published=published,
            module=module,
            data_module=data_module,
            temporary=temporary,
        )


def recover_evaluation(
    *,
    tracking_directory: Path,
    run_id: str,
    confirm_not_running: bool,
    retry_inference: bool = False,
    root: Path | None = None,
    repository: Path | None = None,
) -> None:
    """Recover an evaluation attempt's publication or explicitly retry it.

    Args:
        tracking_directory: Local directory containing the tracking store.
        run_id: Latest evaluation attempt identifier.
        confirm_not_running: Owner confirmation that no process is writing.
        retry_inference: Create a new attempt and repeat inference.
        root: Prepared dataset root, required with `retry_inference`.
        repository: Provenance repository, required with `retry_inference`.

    Raises:
        FileNotFoundError: If the tracking directory does not exist.
        ValueError: If confirmation, attempt history, or recovery evidence
            is invalid.
        RuntimeError: If device setup, inference, or publication fails.
        OSError: If storage, data, or repository paths cannot be accessed.
    """
    if not confirm_not_running:
        raise ValueError(
            "Recovery requires confirmation that no process is writing"
        )
    store = LocalStore(directory=tracking_directory)
    publisher = ArtifactPublisher(store=store)
    attempt = store.isolated_run(run_id=run_id)
    source_id = attempt.data.tags.get("source_run_id")
    if (
        attempt.data.tags.get("evaluation_protocol") != _PROTOCOL
        or source_id is None
    ):
        raise ValueError("Run is not a staged-v1 evaluation attempt")
    with tempfile.TemporaryDirectory(
        dir=store.directory, prefix=".evaluation-"
    ) as temporary_name:
        temporary = Path(temporary_name)
        published = verify_published_training(
            tracking_directory=store.directory,
            run_id=source_id,
            destination=temporary,
        )
        source = store.client.get_run(run_id=source_id)
        history = recovery_history(
            store=store,
            source=source,
            runs=(
                _tagged_attempts(store=store, source=source)
                if "evaluation_run_id" in source.data.tags
                else []
            ),
            run_id=run_id,
        )
        workspace = store.workspace(run_id=run_id)
        if verify_finished_recovery(
            attempt=attempt, history=history, retry_inference=retry_inference
        ):
            _verify_finished(
                publisher=publisher,
                attempt=attempt,
                published=published,
                temporary=temporary,
            )
            store.remove_workspace(run_id=run_id)
            logger.info("Evaluation run {} is verified", run_id)
            return
        staged = workspace / "results.json"
        retry_paths = retry_recovery(
            attempt=attempt,
            staged_results=staged.exists() or staged.is_symlink(),
            retry_inference=retry_inference,
            retry_paths=(
                (root, repository)
                if root is not None and repository is not None
                else None
            ),
            source_run_id=published.run_id,
            best_sha256=published.best_sha256,
            best_artifact=published.best_artifact,
        )
        if retry_paths is None:
            with failure_guard(client=store.client, run_id=run_id):
                _publish_staged_results(
                    publisher=publisher,
                    attempt=attempt,
                    published=published,
                    workspace=workspace,
                )
            logger.info("Recovered evaluation run {} publication", run_id)
            return
        root, repository = retry_paths
        module, data_module = prepare_inference(published=published, root=root)
        if attempt.info.status == "RUNNING":
            store.client.set_terminated(run_id=run_id, status="FAILED")
        retry_id = _reserve(
            store=store,
            source=source,
            published=published,
            repository=repository,
            previous=attempt,
        )
        _infer_and_publish(
            store=store,
            publisher=publisher,
            run_id=retry_id,
            published=published,
            module=module,
            data_module=data_module,
            temporary=temporary,
        )
