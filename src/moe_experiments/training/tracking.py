import subprocess
import sys
from pathlib import Path
from typing import override
from urllib.parse import quote, unquote, urlparse

from lightning.pytorch import Callback, LightningModule, Trainer
from lightning.pytorch.loggers import MLFlowLogger as NativeMLFlowLogger
from loguru import logger
from mlflow.entities import Run
from mlflow.tracking.client import MlflowClient

from moe_experiments.training.fingerprint import (
    FingerprintResult,
    _canonical_json_bytes,
)

type JsonValue = (
    str | int | float | bool | list[JsonValue] | dict[str, JsonValue] | None
)


def _sqlite_tracking_uri(*, database_path: Path) -> str:
    encoded_path = quote(string=database_path.as_posix(), safe="/")
    return f"sqlite:///{encoded_path}"


class MLFlowLogger(NativeMLFlowLogger):
    """Log through Lightning, distinguishing intentional training interruption.

    Constructor arguments are inherited from Lightning's native MLflow logger.
    """

    interrupted: bool = False

    @override
    def finalize(self, status: str = "success") -> None:
        """Upload retained checkpoints and terminate with the correct status.

        Args:
            status: Lightning's completion status; only an interrupted failure
                is translated to MLflow's KILLED status.
        """
        if self.interrupted and status == "failed":
            status = "KILLED"
        super().finalize(status=status)


def _local_training_run(
    *, tracking_directory: Path, run_id: str
) -> tuple[Path, MlflowClient, Run]:
    if (
        not run_id
        or run_id in (".", "..")
        or Path(run_id).name != run_id
        or "\\" in run_id
    ):
        raise ValueError("Run ID must be a single path component")
    directory = tracking_directory.resolve(strict=True)
    database = directory / "mlflow.db"
    artifacts = directory / "artifacts"
    if database.is_symlink() or artifacts.is_symlink():
        raise ValueError(
            "Tracking database and artifacts must not be symlinks"
        )
    if (
        not directory.is_dir()
        or not database.is_file()
        or not artifacts.is_dir()
    ):
        raise ValueError("Tracking directory lacks its database or artifacts")
    database_path = database.resolve(strict=True)
    artifact_root = artifacts.resolve(strict=True)
    if not database_path.is_relative_to(other=directory) or not (
        artifact_root.is_relative_to(other=directory)
    ):
        raise ValueError(
            "Tracking storage paths must stay inside the directory"
        )
    staging = directory / "staging"
    if staging.is_symlink():
        raise ValueError("Staging directory must not be a symlink")
    staging_root = staging.resolve()
    if (
        artifact_root.is_relative_to(other=staging_root)
        or staging_root.is_relative_to(other=artifact_root)
        or database_path.is_relative_to(other=staging_root)
    ):
        raise ValueError("Tracking storage must be separate from staging")
    client = MlflowClient(
        tracking_uri=_sqlite_tracking_uri(database_path=database_path)
    )
    run = client.get_run(run_id=run_id)
    if (
        run.info.lifecycle_stage != "active"
        or "source_run_id" in run.data.tags
        or "mlflow.parentRunId" in run.data.tags
    ):
        raise ValueError("Run must be an active training attempt")
    uri = urlparse(url=run.info.artifact_uri)
    if uri.scheme != "file" or uri.netloc not in ("", "localhost"):
        raise ValueError("Training artifacts must use local storage")
    artifact_directory = Path(unquote(string=uri.path)).resolve()
    # MLflow's local layout gives each run its own artifact directory.
    expected_artifact_directory = artifact_root / run_id / "artifacts"
    if artifact_directory != expected_artifact_directory:
        raise ValueError(
            "Training run artifact location does not match its isolated "
            "artifact directory"
        )
    return directory, client, run


class DeferredPublicationMLFlowLogger(MLFlowLogger):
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

    def __init__(self, *, tracking_directory: Path, run_id: str) -> None:
        directory, client, run = _local_training_run(
            tracking_directory=tracking_directory, run_id=run_id
        )
        if run.info.status != "RUNNING" or (
            "storage_protocol" in run.data.tags
            or "publication_state" in run.data.tags
        ):
            raise ValueError("Run is not a new running training attempt")
        super().__init__(
            tracking_uri=_sqlite_tracking_uri(
                database_path=directory / "mlflow.db"
            ),
            run_id=run_id,
            synchronous=True,
            log_model=False,
        )
        self.tracking_directory = directory
        try:
            client.set_tag(
                run_id=run_id, key="storage_protocol", value="staged-v1"
            )
            client.set_tag(
                run_id=run_id, key="publication_state", value="pending"
            )
        except Exception:
            try:
                client.set_terminated(run_id=run_id, status="FAILED")
            except Exception as cleanup_error:
                logger.exception(
                    "Failed to terminate MLflow run {} after logger "
                    "initialization error: {}",
                    run_id,
                    cleanup_error,
                )
            raise

    @override
    def finalize(self, status: str = "success") -> None:
        """Leave successful fit status to the verified publisher.

        Args:
            status: Lightning's completion status; failed and interrupted
                fits use the existing FAILED/KILLED mapping.

        Raises:
            MlflowException: If recording a failed or interrupted fit fails.
        """
        if status in ("success", "finished"):
            return
        # Detect Ctrl+C without requiring the optional interruption callback.
        if status == "failed" and isinstance(
            sys.exception(), KeyboardInterrupt
        ):
            self.interrupted = True
        # Lightning can fail before the native logger initializes on first use.
        run = self.experiment.get_run(run_id=self.run_id)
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
    directory = tracking_directory.resolve()
    directory.mkdir(parents=True, exist_ok=True)
    database_path = directory / "mlflow.db"
    artifact_root = directory / "artifacts"
    staging = directory / "staging"
    if database_path.is_symlink() or artifact_root.is_symlink():
        raise ValueError(
            "Tracking database and artifacts must not be symlinks"
        )
    if database_path.is_dir():
        raise IsADirectoryError(
            f"Tracking database path is a directory: {database_path}"
        )
    if staging.is_symlink() or (staging.exists() and not staging.is_dir()):
        raise ValueError("Staging path must be a local directory")
    artifact_root.mkdir(exist_ok=True)
    client = MlflowClient(
        tracking_uri=_sqlite_tracking_uri(database_path=database_path)
    )
    artifact_uri = artifact_root.resolve().as_uri()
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
        repository_path=repository_path, arguments=["rev-parse", "HEAD"]
    )
    dirty = _git_output(
        repository_path=repository_path,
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
    tracking_logger: DeferredPublicationMLFlowLogger | None = None
    try:
        tracking_logger = DeferredPublicationMLFlowLogger(
            tracking_directory=tracking_directory, run_id=run.info.run_id
        )
        client.log_dict(
            run_id=run.info.run_id,
            dictionary=resolved_config,
            artifact_file="config/resolved.json",
        )
        client.log_text(
            run_id=run.info.run_id,
            text=_canonical_json_bytes(payload=fingerprint.payload).decode(
                encoding="utf-8"
            ),
            artifact_file="fingerprint/inputs.json",
        )
    except BaseException as error:
        try:
            if tracking_logger is None:
                current = client.get_run(run_id=run.info.run_id)
                if current.info.status == "RUNNING":
                    client.set_terminated(
                        run_id=run.info.run_id,
                        status=(
                            "KILLED"
                            if isinstance(error, KeyboardInterrupt)
                            else "FAILED"
                        ),
                    )
            else:
                tracking_logger.finalize(status="failed")
        except Exception as cleanup_error:
            logger.exception(
                "Failed to terminate MLflow run {} after training-run "
                "initialization error: {}",
                run.info.run_id,
                cleanup_error,
            )
        raise
    return tracking_logger, run.info.run_id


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
            if isinstance(tracking_logger, MLFlowLogger):
                tracking_logger.interrupted = isinstance(
                    exception, KeyboardInterrupt
                )


def _git_output(*, repository_path: Path, arguments: list[str]) -> str:
    return subprocess.run(
        args=[
            "git",
            "--no-pager",
            "-C",
            str(object=repository_path),
            *arguments,
        ],
        check=True,
        capture_output=True,
        text=True,
    ).stdout.strip()


def build_mlflow_logger(
    *,
    database_path: Path,
    artifact_root: Path,
    experiment_name: str,
    run_name: str,
    repository_path: Path,
    resolved_config: dict[str, JsonValue],
    source_run_id: str | None = None,
) -> MLFlowLogger:
    """Start a local MLflow run with resolved configuration and git provenance.

    Initialization errors after run creation mark the run failed. If cleanup
    also fails, log that error without replacing the original exception.

    Args:
        database_path: Explicit SQLite metadata file. Relative paths resolve
            against the caller's working directory; parents are created.
        artifact_root: Explicit local experiment artifact directory, resolved
            against the caller's working directory and created as needed.
        experiment_name: Named experiment to create or reuse with the same
            artifact location.
        run_name: Descriptive label for a new run, not a path selector.
        repository_path: Repository directory for read-only commit and status
            queries. Untracked non-ignored files count as dirty.
        resolved_config: Complete JSON-compatible configuration payload to
            preserve as the run's `config/resolved.json` artifact.
        source_run_id: Successful training run to link and reserve for one
            final evaluation. None creates an ordinary training run.
            Evaluation does not upload additional checkpoints.

    Returns:
        Interruption-aware Lightning logger for the new run, with synchronous
        metric writes and, for training runs, retained checkpoint artifact
        upload during finalization.

    Raises:
        ValueError: If an existing experiment uses another artifact location,
            or the source run is unsuccessful, an evaluation child, reserved
            or in another experiment.
        IsADirectoryError: If database_path points to a directory.
        OSError: If storage paths cannot be created or git cannot be executed.
        subprocess.CalledProcessError: If git cannot resolve the repository,
            its HEAD commit or its status.
        MlflowException: If MLflow rejects experiment, run or artifact writes.
    """
    commit = _git_output(
        repository_path=repository_path, arguments=["rev-parse", "HEAD"]
    )
    dirty = bool(
        _git_output(
            repository_path=repository_path,
            arguments=["status", "--porcelain=v1", "--untracked-files=all"],
        )
    )
    database_path = database_path.resolve()
    artifact_root = artifact_root.resolve()
    if database_path.is_dir():
        raise IsADirectoryError(
            f"Database path is a directory: {database_path}"
        )
    database_path.parent.mkdir(parents=True, exist_ok=True)
    artifact_root.mkdir(parents=True, exist_ok=True)
    tracking_uri = _sqlite_tracking_uri(database_path=database_path)
    artifact_uri = artifact_root.as_uri()
    client = MlflowClient(tracking_uri=tracking_uri)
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
    tags = {
        "git_commit": commit,
        "git_dirty": "true" if dirty else "false",
    }
    if source_run_id is not None:
        source = client.get_run(run_id=source_run_id)
        if (
            source.info.status != "FINISHED"
            or "source_run_id" in source.data.tags
        ):
            raise ValueError(
                "Source must be a successful FINISHED training run"
            )
        if "evaluation_run_id" in source.data.tags:
            raise ValueError(
                "Source run already has an evaluation reservation"
            )
        if source.info.experiment_id != experiment_id:
            raise ValueError("Evaluation must use the source experiment")
        tags.update(
            {
                "mlflow.parentRunId": source_run_id,
                "source_run_id": source_run_id,
            }
        )
    run = client.create_run(
        experiment_id=experiment_id,
        run_name=run_name,
        tags=tags,
    )
    try:
        if source_run_id is not None:
            client.set_tag(
                run_id=source_run_id,
                key="evaluation_run_id",
                value=run.info.run_id,
            )
        client.log_dict(
            run_id=run.info.run_id,
            dictionary=resolved_config,
            artifact_file="config/resolved.json",
        )
        return MLFlowLogger(
            experiment_name=experiment_name,
            tracking_uri=tracking_uri,
            artifact_location=artifact_uri,
            run_id=run.info.run_id,
            synchronous=True,
            log_model=source_run_id is None,
        )
    except Exception:
        try:
            client.set_terminated(run_id=run.info.run_id, status="FAILED")
        except Exception as cleanup_error:
            logger.exception(
                "Failed to terminate MLflow run {} after initialization "
                "error: {}",
                run.info.run_id,
                cleanup_error,
            )
        raise
