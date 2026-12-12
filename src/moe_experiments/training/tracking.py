import subprocess
import sys
from pathlib import Path
from typing import override
from urllib.parse import quote

from lightning.pytorch import Callback, LightningModule, Trainer
from lightning.pytorch.loggers import MLFlowLogger as NativeMLFlowLogger
from mlflow.entities import Run
from mlflow.tracking.client import MlflowClient

from moe_experiments.tracking import LocalStore, failure_guard
from moe_experiments.training._run_status import record_run_failure
from moe_experiments.training.fingerprint import (
    FingerprintResult,
    JsonValue,
    _canonical_json_bytes,
    _git_output,
)


def validate_tracking_directory_for_repository(
    *, tracking_directory: Path, repository_path: Path
) -> None:
    """Reject non-ignored in-repository tracking directories before setup.

    Args:
        tracking_directory: Requested local directory for MLflow storage.
        repository_path: Git repository used for code provenance.

    Raises:
        ValueError: If `tracking_directory` is inside `repository_path` and its
            store entries are not gitignored.
        subprocess.CalledProcessError: If `git check-ignore` fails with an
            error.
        OSError: If path resolution or invoking Git fails.
    """
    resolved_repository = repository_path.resolve()
    resolved_tracking = tracking_directory.resolve()
    if not resolved_tracking.is_relative_to(other=resolved_repository):
        return
    if resolved_tracking == resolved_repository:
        raise ValueError(
            "Tracking directory inside the repository must be gitignored; "
            "choose an external or ignored directory (for example, mlflow/)"
        )
    relative_directory = resolved_tracking.relative_to(
        other=resolved_repository
    )
    relative_prefix = relative_directory.as_posix()
    probes = (
        f"{relative_prefix}/",
        f"{relative_prefix}/mlflow.db",
        f"{relative_prefix}/artifacts/",
        f"{relative_prefix}/staging/",
    )
    for probe in probes:
        result = subprocess.run(
            args=[
                "git",
                "-C",
                str(object=resolved_repository),
                "check-ignore",
                "--quiet",
                "--no-index",
                "--",
                probe,
            ],
            check=False,
            capture_output=True,
            text=True,
        )
        if result.returncode == 0:
            continue
        if result.returncode == 1:
            raise ValueError(
                "Tracking directory inside the repository must be gitignored; "
                "choose an external or ignored directory (for example, "
                "mlflow/)"
            )
        raise subprocess.CalledProcessError(
            returncode=result.returncode,
            cmd=result.args,
            output=result.stdout,
            stderr=result.stderr,
        )


def sqlite_tracking_uri(*, database_path: Path) -> str:
    """Build the percent-encoded URI used for a local SQLite store.

    Args:
        database_path: Local path to the MLflow SQLite database file.

    Returns:
        Percent-encoded SQLite tracking URI.
    """
    encoded_path = quote(string=database_path.as_posix(), safe="/")
    return f"sqlite:///{encoded_path}"


def _local_training_run(*, store: LocalStore, run_id: str) -> Run:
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
        run = _local_training_run(store=store, run_id=run_id)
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


def prepare_training_store(
    *, tracking_directory: Path, experiment_name: str
) -> tuple[Path, MlflowClient, str]:
    """Create the local MLflow store and resolve its training experiment.

    Call this only after validating material training inputs, since it creates
    the tracking directory, SQLite database and artifact root.

    Args:
        tracking_directory: Local directory for the MLflow database and
            artifacts.
        experiment_name: Training experiment to create or reuse.

    Returns:
        The resolved directory, local MLflow client and experiment ID.

    Raises:
        ValueError: If storage paths are unsafe or the experiment uses another
            artifact location.
        IsADirectoryError: If `mlflow.db` is a directory.
        OSError: If the local tracking store cannot be created.
        MlflowException: If MLflow cannot create or read the experiment.
    """
    store = LocalStore(directory=tracking_directory, create=True)
    directory = store.directory
    client = store.client
    artifact_uri = store.artifact_root.as_uri()
    experiment = client.get_experiment_by_name(name=experiment_name)
    if experiment is None:
        experiment_id = client.create_experiment(
            name=experiment_name, artifact_location=artifact_uri
        )
    else:
        if experiment.artifact_location != artifact_uri:
            raise ValueError(
                f"Experiment {experiment_name!r} artifact location "
                f"{experiment.artifact_location!r} does not match "
                f"{artifact_uri!r}"
            )
        experiment_id = experiment.experiment_id
    return directory, client, experiment_id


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
    commit = _git_output(
        repository=repository_path, arguments=["rev-parse", "HEAD"]
    )
    dirty = _git_output(
        repository=repository_path,
        arguments=["status", "--porcelain=v1", "--untracked-files=all"],
    )
    if dirty:
        raise ValueError(
            "Repository worktree must be clean to create a training attempt"
        )
    run = client.create_run(
        experiment_id=experiment_id,
        run_name=run_name,
        tags={
            "git_commit": commit,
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
            text=_canonical_json_bytes(payload=fingerprint.payload).decode(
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
