import sys
from pathlib import Path
from typing import override

from lightning.pytorch import Callback, LightningModule, Trainer
from lightning.pytorch.loggers import MLFlowLogger as NativeMLFlowLogger
from mlflow.entities import Run
from mlflow.tracking.client import MlflowClient

from moe_experiments.tracking import (
    LocalStore,
    canonical_json_bytes,
    failure_guard,
    git_provenance,
    record_run_failure,
    sqlite_tracking_uri,
)
from moe_experiments.tracking.files import JsonValue
from moe_experiments.training.fingerprint import FingerprintResult


def local_training_run(*, store: LocalStore, run_id: str) -> Run:
    """Read an isolated run that belongs to the training lifecycle.

    Args:
        store: Local tracking store used to resolve the run.
        run_id: MLflow run identifier.

    Returns:
        The requested top-level training run.

    Raises:
        ValueError: If the run is an evaluation or routing child attempt.
        MlflowException: If the run cannot be read.
    """
    run = store.isolated_run(run_id=run_id)
    if "source_run_id" in run.data.tags or "mlflow.parentRunId" in (
        run.data.tags
    ):
        raise ValueError("Run must be an active training attempt")
    return run


class DeferredPublicationMLFlowLogger(NativeMLFlowLogger):
    """Log an existing staged training run without premature success.

    Args:
        tracking_directory: Local directory containing `mlflow.db` and
            `artifacts` for the existing run.
        run_id: Existing, running training attempt identifier.

    Raises:
        ValueError: If the store, run or artifact location is incompatible, or
            the run already belongs to a publication lifecycle.
        OSError: If the tracking directory cannot be resolved.
        MlflowException: If the run cannot be read or its tags cannot be set.
    """

    interrupted: bool = False

    def __init__(self, *, tracking_directory: Path, run_id: str) -> None:
        store = LocalStore(directory=tracking_directory)
        run = local_training_run(store=store, run_id=run_id)
        if run.info.status != "RUNNING" or (
            "storage_protocol" in run.data.tags
            or "publication_state" in run.data.tags
        ):
            raise ValueError("Run is not a new running training attempt")
        super().__init__(
            tracking_uri=sqlite_tracking_uri(
                database_path=store.database_path
            ),
            run_id=run_id,
            synchronous=True,
            log_model=False,
        )
        self.tracking_directory = store.directory
        self._attached_client = store.client
        self._attached_run_id = run_id
        with failure_guard(
            client=store.client, run_id=run_id, known_running=True
        ):
            store.client.set_tag(
                run_id=run_id,
                key="storage_protocol",
                value="staged-v1",
                synchronous=True,
            )
            store.client.set_tag(
                run_id=run_id,
                key="publication_state",
                value="pending",
                synchronous=True,
            )

    @override
    def finalize(self, status: str = "success") -> None:
        """Record fit failures best-effort and defer successful publication.

        Args:
            status: Lightning's completion status; failed and interrupted
                fits use the existing FAILED/KILLED mapping.

        Raises:
            MlflowException: If recording a status other than Lightning's
                standard fit statuses fails.
        """
        if status in ("success", "finished"):
            return
        if status == "failed":
            # Preserve any interrupt the callback saved before a later hook.
            if isinstance(sys.exception(), KeyboardInterrupt):
                self.interrupted = True
            # Lightning may fail before its native logger initializes.
            record_run_failure(
                client=self._attached_client,
                run_id=self._attached_run_id,
                interrupted=self.interrupted,
            )
            return
        run = self.experiment.get_run(run_id=self._attached_run_id)
        if run.info.status == "RUNNING":
            super().finalize(status=status)


def create_deferred_training_run(
    *,
    client: MlflowClient,
    experiment_id: str,
    tracking_directory: Path,
    run_name: str,
    repository_path: Path,
    resolved_config: dict[str, JsonValue],
    fingerprint: FingerprintResult,
) -> tuple[DeferredPublicationMLFlowLogger, str]:
    """Create and initialize a staged-v1 MLflow training attempt.

    Args:
        client: Client connected to the selected local training store.
        experiment_id: Experiment that scopes the logical training job.
        tracking_directory: Resolved local directory containing the store.
        run_name: Descriptive label from the resolved configuration.
        repository_path: Clean repository used for provenance tags.
        resolved_config: Complete JSON-compatible experiment configuration.
        fingerprint: Schema-versioned material-input identity.

    Returns:
        The deferred-publication logger and the new MLflow run ID.

    Raises:
        ValueError: If the repository is dirty or the fingerprint schema is
            unsupported.
        MlflowException: If the run, tags or required input artifacts cannot be
            recorded.
        OSError: If repository or artifact operations fail.
    """
    if (
        type(fingerprint.payload.get("schema_version")) is not int
        or fingerprint.payload["schema_version"] != 2
    ):
        raise ValueError("Training requires fingerprint schema version 2")
    provenance = git_provenance(repository=repository_path)
    if provenance.dirty:
        raise ValueError(
            "Repository worktree must be clean to create a training attempt"
        )
    run = client.create_run(
        experiment_id=experiment_id,
        run_name=run_name,
        tags={
            "git_commit": provenance.commit,
            "git_dirty": "false",
            "fingerprint": fingerprint.digest,
            "fingerprint_schema_version": "2",
        },
    )
    run_id = run.info.run_id
    with failure_guard(client=client, run_id=run_id, known_running=True):
        tracking_logger = DeferredPublicationMLFlowLogger(
            tracking_directory=tracking_directory, run_id=run_id
        )
        client.log_dict(
            run_id=run_id,
            dictionary=resolved_config,
            artifact_file="config/resolved.json",
        )
        client.log_text(
            run_id=run_id,
            text=canonical_json_bytes(payload=fingerprint.payload).decode(
                encoding="utf-8"
            ),
            artifact_file="fingerprint/inputs.json",
        )
    return tracking_logger, run_id


class MLFlowInterruptCallback(Callback):
    """Identify Ctrl+C before Lightning finalizes its MLflow loggers."""

    @override
    def on_exception(
        self,
        trainer: Trainer,
        pl_module: LightningModule,
        exception: BaseException,
    ) -> None:
        """Record whether training ended through an intentional interruption.

        Args:
            trainer: Trainer whose loggers will be finalized after this hook.
            pl_module: Training module associated with the exception.
            exception: Exception that caused training to stop.
        """
        for tracking_logger in trainer.loggers:
            if isinstance(tracking_logger, DeferredPublicationMLFlowLogger):
                tracking_logger.interrupted = isinstance(
                    exception, KeyboardInterrupt
                )
