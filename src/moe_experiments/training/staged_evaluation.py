"""Once-only staged-v1 final-test evaluation and its recovery."""

from __future__ import annotations

import math
import shutil
import tempfile
from collections.abc import Iterator, Mapping, Sequence
from contextlib import contextmanager
from itertools import pairwise
from pathlib import Path
from typing import Annotated, override

import torch
import typer
from lightning.pytorch import (
    Callback,
    LightningModule,
    Trainer,
    seed_everything,
)
from loguru import logger
from mlflow.entities import Run, ViewType
from mlflow.tracking.client import MlflowClient
from pydantic import BaseModel, ConfigDict, Field, model_validator
from torch import Tensor

from moe_experiments.data.datamodule import CIFAR100DataModule
from moe_experiments.training._durable_files import sync_directory, write_json
from moe_experiments.training.build import build_classification_module
from moe_experiments.training.module import ClassificationModule
from moe_experiments.training.publication import (
    PublishedTraining,
    _download,
    _identity,
    _mark_failed,
    verify_published_training,
)
from moe_experiments.training.tracking import (
    _git_output,
    _isolated_local_run,
    _local_store,
)

_PROTOCOL = "staged-v1"
_TEST_SAMPLES = 10000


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


def _prepare_inference(
    *, published: PublishedTraining, root: Path
) -> tuple[ClassificationModule, CIFAR100DataModule]:
    config = published.config
    moe = config.model.moe
    if (
        moe is not None
        and moe.routing_mode == "soft_moe"
        and moe.aux_loss_weight != 0.0
    ):
        raise ValueError("soft_moe requires aux_loss_weight=0.0")
    device = config.runtime.device
    if device == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("Requested CUDA device is unavailable")
    if device == "mps" and not torch.backends.mps.is_available():
        raise RuntimeError("Requested MPS device is unavailable")
    seed_everything(seed=config.seed, workers=True)
    module = build_classification_module(config=config)
    checkpoint = torch.load(
        f=published.best_checkpoint, map_location="cpu", weights_only=True
    )
    module.load_state_dict(state_dict=checkpoint["state_dict"], strict=True)
    if module.soft_alpha is not None and (
        not torch.isfinite(input=module.soft_alpha).item()
        or module.soft_alpha.item() <= 0.0
    ):
        raise ValueError(
            "Selected soft temperature must be finite and positive"
        )
    settings = config.model
    data = config.data
    data_module = CIFAR100DataModule(
        root=root.resolve(),
        split_path=None,
        seed=config.seed,
        image_size=settings.image_size,
        in_channels=settings.in_channels,
        num_classes=settings.num_classes,
        dataset=data.dataset,
        train_size=data.train_size,
        val_size=data.val_size,
        split_seed=data.split_seed,
        crop_padding=data.crop_padding,
        horizontal_flip_prob=data.horizontal_flip_prob,
        autoaugment=data.autoaugment,
        batch_size=data.batch_size,
        num_workers=data.num_workers,
        pin_memory=data.pin_memory,
        train_drop_last=data.train_drop_last,
    )
    data_module.prepare_data()
    data_module.setup(stage="test")
    return module, data_module


def _tagged_attempts(*, client: MlflowClient, source: Run) -> list[Run]:
    attempts: list[Run] = []
    page_token: str | None = None
    while True:
        page = client.search_runs(
            experiment_ids=[source.info.experiment_id],
            filter_string=f"tags.source_run_id = '{source.info.run_id}'",
            run_view_type=ViewType.ALL,
            page_token=page_token,
        )
        attempts.extend(page)
        page_token = page.token
        if page_token is None:
            return attempts


def _attempts(*, client: MlflowClient, source: Run) -> list[Run]:
    runs = _tagged_attempts(client=client, source=source)
    if any(run.info.lifecycle_stage != "active" for run in runs):
        raise ValueError(
            "Evaluation attempts include deleted runs; "
            "inspect them before proceeding"
        )
    attempts = sorted(
        runs, key=lambda run: int(run.data.tags["evaluation_attempt"])
    )
    numbers = [int(run.data.tags["evaluation_attempt"]) for run in attempts]
    if (
        numbers != list(range(1, len(attempts) + 1))
        or not attempts
        or attempts[0].info.run_id != source.data.tags["evaluation_run_id"]
    ):
        raise ValueError("Evaluation attempts do not match the reservation")
    for previous, attempt in pairwise(attempts):
        if (
            attempt.data.tags.get("previous_evaluation_run_id")
            != previous.info.run_id
        ):
            raise ValueError("Evaluation attempts are not linked in order")
    return attempts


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
    client: MlflowClient,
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
    path = _download(
        client=client,
        run_id=attempt.info.run_id,
        artifact="evaluation/results.json",
        destination=destination,
    )
    if _identity(path=path).sha256 != tags.get("results_sha256"):
        raise ValueError("Published results digest does not match its tag")
    _read_results(path=path, attempt=attempt, published=published)


def _workspace(*, directory: Path, run_id: str) -> Path:
    staging = directory / "staging"
    workspace = staging / run_id
    if staging.is_symlink() or workspace.is_symlink():
        raise ValueError("Staging directories must not be symlinks")
    return workspace


def _remove_workspace(*, workspace: Path) -> None:
    if workspace.exists():
        shutil.rmtree(path=workspace)
        sync_directory(path=workspace.parent)


def _reserve(
    *,
    directory: Path,
    client: MlflowClient,
    source: Run,
    published: PublishedTraining,
    repository: Path,
    previous: Run | None,
) -> str:
    commit = _git_output(
        repository_path=repository, arguments=["rev-parse", "HEAD"]
    )
    dirty = bool(
        _git_output(
            repository_path=repository,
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
    run = client.create_run(
        experiment_id=source.info.experiment_id,
        run_name=f"{published.config.name}-test",
        tags=tags,
    )
    run_id = run.info.run_id
    try:
        client.log_dict(
            run_id=run_id,
            dictionary=published.config.model_dump(mode="json"),
            artifact_file="config/resolved.json",
        )
        if previous is None:
            # Inference must not start before MLflow records the reservation.
            client.set_tag(
                run_id=published.run_id,
                key="evaluation_run_id",
                value=run_id,
                synchronous=True,
            )
        workspace = _workspace(directory=directory, run_id=run_id)
        workspace.mkdir(parents=True)
        sync_directory(path=workspace.parent)
    except BaseException as error:
        _mark_failed(client=client, run_id=run_id, error=error)
        raise
    return run_id


def _publish_results(
    *,
    client: MlflowClient,
    run_id: str,
    path: Path,
    results: _Results,
    temporary: Path,
) -> None:
    for key, value in results.metrics.items():
        history = client.get_metric_history(run_id=run_id, key=key)
        if history:
            if len(history) != 1 or (
                history[0].step != results.selected_global_step
                or history[0].value != value
            ):
                raise ValueError(
                    f"Attempt records a conflicting metric: {key}"
                )
            continue
        client.log_metric(
            run_id=run_id,
            key=key,
            value=value,
            step=results.selected_global_step,
            synchronous=True,
        )
    identity = _identity(path=path)
    client.log_artifact(
        run_id=run_id, local_path=str(object=path), artifact_path="evaluation"
    )
    published = _download(
        client=client,
        run_id=run_id,
        artifact="evaluation/results.json",
        destination=Path(
            tempfile.mkdtemp(dir=temporary, prefix="published-results-")
        ),
    )
    if _identity(path=published) != identity:
        raise RuntimeError("Published results failed verification")
    client.set_tag(
        run_id=run_id,
        key="results_sha256",
        value=identity.sha256,
        synchronous=True,
    )
    client.set_tag(
        run_id=run_id,
        key="publication_state",
        value="verified",
        synchronous=True,
    )
    tags = client.get_run(run_id=run_id).data.tags
    if (
        tags.get("results_sha256") != identity.sha256
        or tags.get("publication_state") != "verified"
    ):
        raise RuntimeError("Evaluation publication tags could not be verified")
    client.set_terminated(run_id=run_id, status="FINISHED")
    if client.get_run(run_id=run_id).info.status != "FINISHED":
        raise RuntimeError("Evaluation run status could not be verified")


def _publish_staged_results(
    *,
    client: MlflowClient,
    attempt: Run,
    published: PublishedTraining,
    workspace: Path,
    temporary: Path,
) -> None:
    path = workspace / "results.json"
    results = _read_results(path=path, attempt=attempt, published=published)
    _publish_results(
        client=client,
        run_id=attempt.info.run_id,
        path=path,
        results=results,
        temporary=temporary,
    )
    _remove_workspace(workspace=workspace)


@contextmanager
def _record_attempt_failure(
    *, client: MlflowClient, run_id: str
) -> Iterator[None]:
    try:
        yield
    except BaseException as error:
        _mark_failed(client=client, run_id=run_id, error=error)
        raise


def _infer_and_publish(
    *,
    directory: Path,
    client: MlflowClient,
    run_id: str,
    published: PublishedTraining,
    module: ClassificationModule,
    data_module: CIFAR100DataModule,
    temporary: Path,
) -> None:
    config = published.config
    with _record_attempt_failure(client=client, run_id=run_id):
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
        attempt = client.get_run(run_id=run_id)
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
        workspace = _workspace(directory=directory, run_id=run_id)
        write_json(
            path=workspace / "results.json",
            value=results.model_dump(mode="json"),
        )
        _publish_staged_results(
            client=client,
            attempt=attempt,
            published=published,
            workspace=workspace,
            temporary=temporary,
        )
    logger.info(
        "Evaluation run {} of source {} published", run_id, published.run_id
    )


def evaluate(
    *,
    tracking_directory: Annotated[
        Path, typer.Option("--tracking-dir", help="Local tracking directory.")
    ],
    run_id: Annotated[
        str,
        typer.Option("--run-id", help="Successful staged training run."),
    ],
    root: Annotated[Path, typer.Option(help="Prepared CIFAR-100 root.")],
    repository: Annotated[
        Path, typer.Option(help="Git provenance repository.")
    ],
) -> None:
    """Evaluate a training run's Best weights once on the full test set.

    A verified successful evaluation of the source is skipped; any other
    reserved state stops for `recover evaluation`.

    Args:
        tracking_directory: Local directory containing the tracking store.
        run_id: FINISHED staged-v1 training run to evaluate.
        root: Prepared official dataset root, never downloaded.
        repository: Directory used for read-only Git provenance.

    Raises:
        FileNotFoundError: If the tracking directory does not exist.
        ValueError: If the source, its publication or its evaluation attempts
            are invalid, soft_moe settings are invalid, or the reserved
            source has no verified successful attempt.
        RuntimeError: If the device is unavailable, weights do not match the
            source configuration, or inference or publication fails.
        OSError: If storage, data or repository paths cannot be accessed.
        subprocess.CalledProcessError: If Git provenance cannot be read.
        MlflowException: If tracking or artifact operations fail.
    """
    directory, client, _ = _local_store(tracking_directory=tracking_directory)
    with tempfile.TemporaryDirectory(
        dir=directory, prefix=".evaluation-"
    ) as temporary_name:
        temporary = Path(temporary_name)
        published = verify_published_training(
            tracking_directory=directory, run_id=run_id, destination=temporary
        )
        source = client.get_run(run_id=run_id)
        if "evaluation_run_id" in source.data.tags:
            attempts = _attempts(client=client, source=source)
            finished = [
                attempt
                for attempt in attempts
                if attempt.info.status == "FINISHED"
            ]
            if not finished:
                raise ValueError(
                    f"Source {run_id} has an incomplete evaluation; inspect "
                    "it and use `recover evaluation`"
                )
            if len(finished) != 1 or finished[0] is not attempts[-1]:
                raise ValueError("Source has inconsistent finished attempts")
            _verify_finished(
                client=client,
                attempt=finished[0],
                published=published,
                temporary=temporary,
            )
            logger.info(
                "Source {} already has verified evaluation run {}; skipping",
                run_id,
                finished[0].info.run_id,
            )
            return
        orphans = _tagged_attempts(client=client, source=source)
        if orphans:
            names = ", ".join(sorted(run.info.run_id for run in orphans))
            raise ValueError(
                f"Source {run_id} has no reservation but has evaluation "
                f"runs {names}; inspect them before evaluating"
            )
        module, data_module = _prepare_inference(
            published=published, root=root
        )
        attempt_id = _reserve(
            directory=directory,
            client=client,
            source=source,
            published=published,
            repository=repository,
            previous=None,
        )
        _infer_and_publish(
            directory=directory,
            client=client,
            run_id=attempt_id,
            published=published,
            module=module,
            data_module=data_module,
            temporary=temporary,
        )


def recover_evaluation(
    *,
    tracking_directory: Annotated[
        Path, typer.Option("--tracking-dir", help="Local tracking directory.")
    ],
    run_id: Annotated[
        str,
        typer.Option("--run-id", help="Latest evaluation attempt identifier."),
    ],
    confirm_not_running: Annotated[
        bool,
        typer.Option(
            "--confirm-not-running",
            help="Confirm that no process is writing the attempt.",
        ),
    ],
    retry_inference: Annotated[
        bool,
        typer.Option(
            "--retry-inference",
            help="Repeat full-test inference after an incomplete attempt.",
        ),
    ] = False,
    root: Annotated[
        Path | None,
        typer.Option(help="Prepared CIFAR-100 root for a retry."),
    ] = None,
    repository: Annotated[
        Path | None,
        typer.Option(help="Git provenance repository for a retry."),
    ] = None,
) -> None:
    """Recover an evaluation attempt's publication or explicitly retry it.

    Args:
        tracking_directory: Local directory containing the tracking store.
        run_id: Evaluation attempt; must be its source's latest attempt.
        confirm_not_running: Owner confirmation that no process is writing.
        retry_inference: Create a new attempt and repeat inference.
        root: Prepared dataset root, required with `retry_inference`.
        repository: Provenance repository, required with `retry_inference`.

    Raises:
        FileNotFoundError: If the tracking directory does not exist.
        ValueError: If confirmation or retry inputs are absent, the attempt is
            not its source's latest, or recovery evidence is invalid.
        RuntimeError: If the device is unavailable, weights do not match the
            source configuration, or inference or publication fails.
        OSError: If storage, data or repository paths cannot be accessed.
        subprocess.CalledProcessError: If Git provenance cannot be read.
        MlflowException: If tracking or artifact operations fail.
    """
    if not confirm_not_running:
        raise ValueError(
            "Recovery requires confirmation that no process is writing"
        )
    directory, client, artifact_root = _local_store(
        tracking_directory=tracking_directory
    )
    attempt = _isolated_local_run(
        client=client, artifact_root=artifact_root, run_id=run_id
    )
    source_id = attempt.data.tags.get("source_run_id")
    if (
        attempt.data.tags.get("evaluation_protocol") != _PROTOCOL
        or source_id is None
    ):
        raise ValueError("Run is not a staged-v1 evaluation attempt")
    with tempfile.TemporaryDirectory(
        dir=directory, prefix=".evaluation-"
    ) as temporary_name:
        temporary = Path(temporary_name)
        published = verify_published_training(
            tracking_directory=directory,
            run_id=source_id,
            destination=temporary,
        )
        source = client.get_run(run_id=source_id)
        if "evaluation_run_id" not in source.data.tags:
            raise ValueError("Source has no evaluation reservation")
        attempts = _attempts(client=client, source=source)
        if attempts[-1].info.run_id != run_id:
            raise ValueError(
                "Only the latest evaluation attempt is recoverable"
            )
        workspace = _workspace(directory=directory, run_id=run_id)
        if attempt.info.status == "FINISHED":
            if retry_inference:
                raise ValueError("A finished evaluation cannot be retried")
            _verify_finished(
                client=client,
                attempt=attempt,
                published=published,
                temporary=temporary,
            )
            _remove_workspace(workspace=workspace)
            logger.info("Evaluation run {} is verified", run_id)
            return
        if any(run.info.status == "FINISHED" for run in attempts):
            raise ValueError("Source already has a finished evaluation")
        staged = workspace / "results.json"
        if staged.exists() or staged.is_symlink():
            if retry_inference:
                raise ValueError(
                    "Staged results exist; recover without --retry-inference"
                )
            with _record_attempt_failure(client=client, run_id=run_id):
                _publish_staged_results(
                    client=client,
                    attempt=attempt,
                    published=published,
                    workspace=workspace,
                    temporary=temporary,
                )
            logger.info("Recovered evaluation run {} publication", run_id)
            return
        if not retry_inference:
            raise ValueError(
                "Attempt has no staged results; inspect it and use "
                "--retry-inference to repeat inference"
            )
        if root is None or repository is None:
            raise ValueError(
                "--retry-inference requires --root and --repository"
            )
        if attempt.data.tags.get("mlflow.parentRunId") != published.run_id:
            raise ValueError(
                "Attempt parent does not match the verified evaluation source"
            )
        if (
            attempt.data.tags.get("checkpoint_sha256") != published.best_sha256
            or attempt.data.tags.get("checkpoint_artifact")
            != published.best_artifact
        ):
            raise ValueError("Attempt checkpoint does not match source Best")
        module, data_module = _prepare_inference(
            published=published, root=root
        )
        if attempt.info.status == "RUNNING":
            client.set_terminated(run_id=run_id, status="FAILED")
        retry_id = _reserve(
            directory=directory,
            client=client,
            source=source,
            published=published,
            repository=repository,
            previous=attempt,
        )
        _infer_and_publish(
            directory=directory,
            client=client,
            run_id=retry_id,
            published=published,
            module=module,
            data_module=data_module,
            temporary=temporary,
        )
