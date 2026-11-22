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


def sqlite_tracking_uri(*, database_path: Path) -> str:
    """Build a percent-encoded SQLite tracking URI for a local database path.

    Args:
        database_path: Local path to the MLflow SQLite database file.

    Returns:
        SQLite tracking URI with reserved path characters encoded.
    """
    encoded_path = quote(string=database_path.as_posix(), safe="/")
    return f"sqlite:///{encoded_path}"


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


def _validate_run_id(*, run_id: str) -> None:
    if (
        not run_id
        or run_id in (".", "..")
        or Path(run_id).name != run_id
        or "\\" in run_id
    ):
        raise ValueError("Run ID must be a single path component")


def _local_store(
    *, tracking_directory: Path
) -> tuple[Path, MlflowClient, Path]:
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
        tracking_uri=sqlite_tracking_uri(database_path=database_path)
    )
    return directory, client, artifact_root


def _isolated_local_run(
    *, client: MlflowClient, artifact_root: Path, run_id: str
) -> Run:
    _validate_run_id(run_id=run_id)
    run = client.get_run(run_id=run_id)
    if run.info.lifecycle_stage != "active":
        raise ValueError("Run must be active")
    uri = urlparse(url=run.info.artifact_uri)
    if uri.scheme != "file" or uri.netloc not in ("", "localhost"):
        raise ValueError("Run artifacts must use local storage")
    artifact_directory = Path(unquote(string=uri.path)).resolve()
    # MLflow's local layout gives each run its own artifact directory.
    expected_artifact_directory = artifact_root / run_id / "artifacts"
    if artifact_directory != expected_artifact_directory:
        raise ValueError(
            "Run artifact location does not match its isolated "
            "artifact directory"
        )
    return run


def _local_training_run(
    *, tracking_directory: Path, run_id: str
) -> tuple[Path, MlflowClient, Run]:
    _validate_run_id(run_id=run_id)
    directory, client, artifact_root = _local_store(
        tracking_directory=tracking_directory
    )
    run = _isolated_local_run(
        client=client, artifact_root=artifact_root, run_id=run_id
    )
    if "source_run_id" in run.data.tags or "mlflow.parentRunId" in (
        run.data.tags
    ):
        raise ValueError("Run must be an active training attempt")
    return directory, client, run


def _mark_failed(
    *,
    client: MlflowClient,
    run_id: str,
    error: BaseException,
    known_running: bool = False,
) -> None:
    try:
        # A termination write can succeed even if MLflow reports an error.
        if not known_running and (
            client.get_run(run_id=run_id).info.status != "RUNNING"
        ):
            return
        status = "KILLED" if isinstance(error, KeyboardInterrupt) else "FAILED"
        client.set_terminated(run_id=run_id, status=status)
    except Exception as cleanup_error:
        logger.exception(
            "Could not record failure for run {}: {}", run_id, cleanup_error
        )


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
            tracking_uri=sqlite_tracking_uri(
                database_path=directory / "mlflow.db"
            ),
            run_id=run_id,
            synchronous=True,
            log_model=False,
        )
        self.tracking_directory = directory
        self._attached_run_id = run_id
        try:
            client.set_tag(
                run_id=run_id,
                key="storage_protocol",
                value="staged-v1",
                synchronous=True,
            )
            client.set_tag(
                run_id=run_id,
                key="publication_state",
                value="pending",
                synchronous=True,
            )
        except Exception as error:
            # Attachment checked RUNNING and has only attempted tag writes.
            _mark_failed(
                client=client, run_id=run_id, error=error, known_running=True
            )
            raise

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
        # Detect Ctrl+C without requiring the optional interruption callback.
        if status == "failed" and isinstance(
            sys.exception(), KeyboardInterrupt
        ):
            self.interrupted = True
        try:
            # Lightning can fail before the native logger first initializes.
            run = self.experiment.get_run(run_id=self._attached_run_id)
            if run.info.status == "RUNNING":
                super().finalize(status=status)
        except Exception as cleanup_error:
            if status != "failed":
                raise
            # Lightning calls this before reraising the original fit error.
            logger.exception(
                "Could not record failure for run {}: {}",
                self._attached_run_id,
                cleanup_error,
            )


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
        tracking_uri=sqlite_tracking_uri(database_path=database_path)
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
    run_id = run.info.run_id
    try:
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
    except BaseException as error:
        _mark_failed(client=client, run_id=run_id, error=error)
        raise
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
