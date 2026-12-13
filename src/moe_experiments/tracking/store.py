import shutil
import subprocess
from collections.abc import Iterable, Iterator, Sequence
from contextlib import contextmanager
from itertools import pairwise
from pathlib import Path
from urllib.parse import quote, unquote, urlparse

from loguru import logger
from mlflow.entities import Run, ViewType
from mlflow.tracking.client import MlflowClient

from moe_experiments.tracking.files import sync_directory


def validate_tracking_directory_for_repository(
    *, tracking_directory: Path, repository_path: Path
) -> None:
    """Reject an in-repository tracking directory that is not gitignored.

    Args:
        tracking_directory: Requested local MLflow storage directory.
        repository_path: Git repository used for code provenance.

    Raises:
        ValueError: If an in-repository tracking directory or required store
            entry is not gitignored.
        subprocess.CalledProcessError: If `git check-ignore` fails with an
            error.
        OSError: If path resolution or Git invocation fails.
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


def prepare_experiment_store(
    *, tracking_directory: Path, experiment_name: str
) -> tuple[Path, MlflowClient, str]:
    """Create a local MLflow store and resolve one experiment.

    Args:
        tracking_directory: Local directory for the database and artifacts.
        experiment_name: Experiment to create or reuse.

    Returns:
        Resolved directory, MLflow client and experiment identifier.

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


def sqlite_tracking_uri(*, database_path: Path) -> str:
    """Build the percent-encoded URI for a local SQLite MLflow store.

    Args:
        database_path: Local path to the MLflow SQLite database file.

    Returns:
        Percent-encoded SQLite tracking URI.
    """
    encoded_path = quote(string=database_path.as_posix(), safe="/")
    return f"sqlite:///{encoded_path}"


def validate_run_id(*, run_id: str) -> None:
    """Validate that a run ID is safe as one path component.

    Args:
        run_id: MLflow run identifier to validate.

    Raises:
        ValueError: If the identifier is empty or contains path navigation.
    """
    if (
        not run_id
        or run_id in (".", "..")
        or Path(run_id).name != run_id
        or "\\" in run_id
    ):
        raise ValueError("Run ID must be a single path component")


def staging_workspace(*, directory: Path, run_id: str) -> Path:
    """Return a safe per-run staging path without requiring an MLflow store.

    Args:
        directory: Tracking directory that may not contain MLflow files yet.
        run_id: MLflow run identifier used as one path component.

    Returns:
        The validated per-run staging path.

    Raises:
        ValueError: If the run ID or existing staging paths are unsafe.
    """
    validate_run_id(run_id=run_id)
    staging = directory / "staging"
    workspace = staging / run_id
    if staging.is_symlink() or workspace.is_symlink():
        raise ValueError("Staging directories must not be symlinks")
    if staging.exists() and not staging.is_dir():
        raise ValueError("Staging path must be a local directory")
    if workspace.exists() and not workspace.is_dir():
        raise ValueError("Run staging workspace must be a directory")
    return workspace


def create_staging_workspace(*, directory: Path, run_id: str) -> Path:
    """Create and durably record a new per-run staging workspace.

    Args:
        directory: Existing tracking directory receiving the workspace.
        run_id: MLflow run identifier used as one path component.

    Returns:
        The newly created workspace.

    Raises:
        FileExistsError: If the workspace already exists.
        OSError: If directories cannot be created or synced.
        ValueError: If the run ID or staging paths are unsafe.
    """
    workspace = staging_workspace(directory=directory, run_id=run_id)
    staging = workspace.parent
    staging.mkdir(exist_ok=True)
    sync_directory(path=directory)
    workspace.mkdir()
    sync_directory(path=staging)
    return workspace


class LocalStore:
    """Access one concrete local SQLite MLflow store.

    Args:
        directory: Directory containing or receiving `mlflow.db` and
            `artifacts/`.
        create: Whether missing store directories may be created.

    Raises:
        FileNotFoundError: If an existing store is requested but its directory
            is missing.
        IsADirectoryError: If the database path is a directory.
        OSError: If store paths cannot be resolved or created.
        ValueError: If the layout is unsafe or incomplete.
    """

    def __init__(self, *, directory: Path, create: bool = False) -> None:
        if create:
            resolved = directory.resolve()
            resolved.mkdir(parents=True, exist_ok=True)
        else:
            resolved = directory.resolve(strict=True)
        database_path = resolved / "mlflow.db"
        artifact_root = resolved / "artifacts"
        staging = resolved / "staging"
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
        if create:
            artifact_root.mkdir(exist_ok=True)
        if not resolved.is_dir() or not artifact_root.is_dir():
            raise ValueError(
                "Tracking directory lacks its artifacts directory"
            )
        if not create and not database_path.is_file():
            raise ValueError("Tracking directory lacks its database")

        artifact_root = artifact_root.resolve(strict=True)

        self._directory = resolved
        self._database_path = database_path
        self._artifact_root = artifact_root
        self._client = MlflowClient(
            tracking_uri=sqlite_tracking_uri(database_path=database_path)
        )

    @property
    def directory(self) -> Path:
        """Return the resolved tracking directory."""
        return self._directory

    @property
    def database_path(self) -> Path:
        """Return the local SQLite database path."""
        return self._database_path

    @property
    def artifact_root(self) -> Path:
        """Return the local artifact root."""
        return self._artifact_root

    @property
    def client(self) -> MlflowClient:
        """Return the client connected to the local store."""
        return self._client

    def isolated_run(self, *, run_id: str) -> Run:
        """Read and validate one run's isolated local artifact location.

        Args:
            run_id: Existing active MLflow run identifier.

        Returns:
            The validated active run.

        Raises:
            MlflowException: If MLflow cannot read the run.
            ValueError: If the run is inactive or uses another artifact root.
        """
        validate_run_id(run_id=run_id)
        run = self.client.get_run(run_id=run_id)
        if run.info.lifecycle_stage != "active":
            raise ValueError("Run must be active")
        uri = urlparse(url=run.info.artifact_uri)
        if uri.scheme != "file" or uri.netloc not in ("", "localhost"):
            raise ValueError("Run artifacts must use local storage")
        artifact_directory = Path(unquote(string=uri.path)).resolve()
        expected = self.artifact_root / run_id / "artifacts"
        if artifact_directory != expected:
            raise ValueError(
                "Run artifact location does not match its isolated artifact "
                "directory"
            )
        return run

    def search_runs(
        self,
        *,
        experiment_ids: Sequence[str],
        filter_string: str = "",
        run_view_type: int = ViewType.ACTIVE_ONLY,
        max_results: int = 1000,
        order_by: Sequence[str] | None = None,
    ) -> list[Run]:
        """Search every page in the selected experiments.

        Args:
            experiment_ids: MLflow experiments to search.
            filter_string: MLflow run filter expression.
            run_view_type: Active, deleted, or all run view.
            max_results: Requested page size for each search call.
            order_by: Optional MLflow ordering expressions.

        Returns:
            Every matching run across all returned pages.

        Raises:
            MlflowException: If MLflow cannot search the store.
        """
        runs: list[Run] = []
        page_token: str | None = None
        while True:
            page = self.client.search_runs(
                experiment_ids=list(experiment_ids),
                filter_string=filter_string,
                run_view_type=run_view_type,
                max_results=max_results,
                order_by=list(order_by) if order_by is not None else None,
                page_token=page_token,
            )
            runs.extend(page)
            page_token = page.token
            if page_token is None:
                return runs

    def workspace(self, *, run_id: str) -> Path:
        """Return a validated per-run staging path without creating it.

        Args:
            run_id: MLflow run identifier used as one path component.

        Returns:
            The per-run staging path.

        Raises:
            ValueError: If the run ID or staging paths are unsafe.
        """
        return staging_workspace(directory=self.directory, run_id=run_id)

    def create_workspace(self, *, run_id: str) -> Path:
        """Create and durably record a new per-run staging workspace.

        Args:
            run_id: MLflow run identifier used as one path component.

        Returns:
            The newly created workspace.

        Raises:
            FileExistsError: If the workspace already exists.
            OSError: If directories cannot be created or synced.
            ValueError: If the run ID or staging paths are unsafe.
        """
        return create_staging_workspace(
            directory=self.directory, run_id=run_id
        )

    def remove_workspace(self, *, run_id: str) -> None:
        """Remove a per-run staging workspace durably when it exists.

        Args:
            run_id: MLflow run identifier used as one path component.

        Raises:
            OSError: If workspace removal or directory sync fails.
            ValueError: If the run ID or staging paths are unsafe.
        """
        workspace = self.workspace(run_id=run_id)
        if workspace.exists():
            shutil.rmtree(path=workspace)
            sync_directory(path=workspace.parent)

    def validate_attempt_chain(
        self,
        *,
        attempts: Iterable[Run],
        attempt_tag: str,
        previous_tag: str,
    ) -> list[Run]:
        """Validate and return a linearly numbered attempt chain.

        Args:
            attempts: Runs belonging to one logical attempt history.
            attempt_tag: Tag containing each positive attempt number.
            previous_tag: Tag naming the immediately preceding run.

        Returns:
            Attempts sorted from one through the final attempt number.

        Raises:
            ValueError: If numbers, predecessor links, lifecycle stages or
                store isolation are invalid.
        """
        ordered = list(attempts)
        try:
            ordered.sort(key=lambda run: int(run.data.tags[attempt_tag]))
        except (KeyError, TypeError, ValueError) as error:
            raise ValueError(
                "Attempt chain has invalid attempt tags"
            ) from error
        for number, attempt in enumerate(ordered, start=1):
            if attempt.data.tags.get(attempt_tag) != str(object=number):
                raise ValueError("Attempt chain numbers are inconsistent")
            self.isolated_run(run_id=attempt.info.run_id)
        if ordered and previous_tag in ordered[0].data.tags:
            raise ValueError("First attempt chain entry has a predecessor")
        for previous, attempt in pairwise(ordered):
            if attempt.data.tags.get(previous_tag) != previous.info.run_id:
                raise ValueError("Attempt chain predecessor is inconsistent")
        return ordered


def record_run_failure(
    *,
    client: MlflowClient,
    run_id: str,
    interrupted: bool,
    known_running: bool = False,
) -> None:
    """Record failure without replacing a caller's original error.

    Args:
        client: Client connected to the run's local tracking store.
        run_id: MLflow run receiving the terminal status.
        interrupted: Whether the work ended through a keyboard interrupt.
        known_running: Whether the caller already established RUNNING status.
    """
    try:
        if not known_running and (
            client.get_run(run_id=run_id).info.status != "RUNNING"
        ):
            return
        status = "KILLED" if interrupted else "FAILED"
        client.set_terminated(run_id=run_id, status=status)
    except Exception as cleanup_error:
        logger.exception(
            "Could not record failure for run {}: {}", run_id, cleanup_error
        )


@contextmanager
def failure_guard(
    *, client: MlflowClient, run_id: str, known_running: bool = False
) -> Iterator[None]:
    """Record failed or interrupted work without replacing its exception.

    Args:
        client: Client connected to the run's local tracking store.
        run_id: Run that owns the guarded work.
        known_running: Whether the caller already established RUNNING status.

    Yields:
        Control to the guarded operation.

    Raises:
        BaseException: Reraises the operation's original exception unchanged.
    """
    try:
        yield
    except BaseException as error:
        record_run_failure(
            client=client,
            run_id=run_id,
            interrupted=isinstance(error, KeyboardInterrupt),
            known_running=known_running,
        )
        raise
