from collections.abc import Iterable, Iterator, Sequence
from contextlib import contextmanager
from pathlib import Path

from mlflow.entities import Run, ViewType
from mlflow.tracking.client import MlflowClient


class LocalStore:
    """Access one concrete local SQLite MLflow store.

    Args:
        directory: Directory containing or receiving `mlflow.db` and
            `artifacts/`.
        create: Whether missing store directories may be created.
    """

    def __init__(self, *, directory: Path, create: bool = False) -> None:
        raise NotImplementedError

    @property
    def directory(self) -> Path:
        """Return the resolved tracking directory."""
        raise NotImplementedError

    @property
    def database_path(self) -> Path:
        """Return the local SQLite database path."""
        raise NotImplementedError

    @property
    def artifact_root(self) -> Path:
        """Return the local artifact root."""
        raise NotImplementedError

    @property
    def client(self) -> MlflowClient:
        """Return the client connected to the local store."""
        raise NotImplementedError

    def isolated_run(self, *, run_id: str) -> Run:
        """Read and validate one run's isolated local artifact location."""
        raise NotImplementedError

    def search_runs(
        self,
        *,
        experiment_ids: Sequence[str],
        filter_string: str = "",
        run_view_type: int = ViewType.ACTIVE_ONLY,
        max_results: int = 1000,
        order_by: Sequence[str] | None = None,
    ) -> list[Run]:
        """Search every page in the selected experiments."""
        raise NotImplementedError

    def workspace(self, *, run_id: str) -> Path:
        """Return a validated per-run staging path without creating it."""
        raise NotImplementedError

    def create_workspace(self, *, run_id: str) -> Path:
        """Create and durably record a new per-run staging workspace."""
        raise NotImplementedError

    def remove_workspace(self, *, run_id: str) -> None:
        """Remove a per-run staging workspace durably when it exists."""
        raise NotImplementedError

    def validate_attempt_chain(
        self,
        *,
        attempts: Iterable[Run],
        attempt_tag: str,
        previous_tag: str,
    ) -> list[Run]:
        """Validate and return a linearly numbered attempt chain."""
        raise NotImplementedError


@contextmanager
def failure_guard(
    *, client: MlflowClient, run_id: str, known_running: bool = False
) -> Iterator[None]:
    """Record failed or interrupted work without replacing its exception."""
    raise NotImplementedError
