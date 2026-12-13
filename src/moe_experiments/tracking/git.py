"""Public Git command and provenance helpers for tracking workflows."""

import subprocess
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

    Raises:
        OSError: If Git cannot be started.
        subprocess.CalledProcessError: If the Git command fails.
    """
    result = subprocess.run(
        args=["git", "--no-pager", "-C", str(object=repository), *arguments],
        check=True,
        capture_output=True,
        text=True,
    )
    return result.stdout.strip()


def git_provenance(*, repository: Path) -> GitProvenance:
    """Read the HEAD commit and dirty status for one repository.

    Args:
        repository: Git repository to inspect.

    Returns:
        Commit and dirty worktree state.

    Raises:
        OSError: If Git cannot be started.
        subprocess.CalledProcessError: If a Git command fails.
    """
    commit = git_output(repository=repository, arguments=["rev-parse", "HEAD"])
    dirty = bool(
        git_output(
            repository=repository,
            arguments=[
                "status",
                "--porcelain=v1",
                "--untracked-files=all",
            ],
        )
    )
    return GitProvenance(commit=commit, dirty=dirty)
