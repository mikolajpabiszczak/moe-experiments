"""Command interface for synthetic component benchmarks."""

from pathlib import Path
from typing import Annotated

import typer


def benchmark_components(
    *,
    config: Annotated[
        Path, typer.Option(help="Component benchmark YAML configuration.")
    ],
    output: Annotated[
        Path, typer.Option(help="New JSON benchmark report path.")
    ],
    repository: Annotated[
        Path, typer.Option(help="Git provenance repository.")
    ],
) -> None:
    """Expose the scaffold for synthetic component benchmarks.

    Args:
        config: Benchmark YAML path, relative to the caller when not absolute.
        output: New report path, relative to the caller when not absolute.
        repository: Directory used for read-only Git provenance.

    Raises:
        NotImplementedError: Until component benchmarking is implemented.
    """
    raise NotImplementedError(
        "S11.1 interface scaffold: component benchmarking is not implemented."
    )
