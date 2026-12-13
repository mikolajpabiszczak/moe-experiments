"""Public Git command and provenance helpers for tracking workflows."""

from dataclasses import dataclass
from pathlib import Path


@dataclass(frozen=True)
class GitProvenance:
    """Describe one repository's commit and worktree cleanliness.

    Args:
        commit: Full commit identifier for `HEAD`.
        dirty: Whether tracked or untracked worktree files differ from HEAD.
    """

    commit: str
    dirty: bool


def git_output(*, repository: Path, arguments: list[str]) -> str:
    """Run a Git command and return its stripped standard output.

    Args:
        repository: Git repository used as the command working tree.
        arguments: Git subcommand and arguments.

    Returns:
        Stripped standard output from Git.
    """
    raise NotImplementedError


def git_provenance(*, repository: Path) -> GitProvenance:
    """Read the HEAD commit and dirty status for one repository.

    Args:
        repository: Git repository to inspect.

    Returns:
        Commit and dirty worktree state.
    """
    raise NotImplementedError
