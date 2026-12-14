"""Package command-line interface."""

from pathlib import Path
from typing import Annotated, Literal

import typer

from moe_experiments.data.download import download_dataset, verify_dataset
from moe_experiments.data.split import write_split
from moe_experiments.evaluation.staged import evaluate, recover_evaluation
from moe_experiments.routing.capture import capture_routing
from moe_experiments.routing.visualize import analyze_routing
from moe_experiments.training.entrypoint import train
from moe_experiments.training.publication import recover_publish

app: typer.Typer = typer.Typer(
    help="Run CIFAR-100 training and evaluation experiments.",
    no_args_is_help=True,
)
data_app: typer.Typer = typer.Typer(
    help="Prepare and verify CIFAR-100 data.",
    no_args_is_help=True,
)
recover_app: typer.Typer = typer.Typer(
    help="Recover completed experiment work.",
    no_args_is_help=True,
)


@app.command(name="train")
def train_command(
    *,
    config: Annotated[Path, typer.Option(help="Experiment YAML recipe.")],
    root: Annotated[Path, typer.Option(help="Prepared CIFAR-100 root.")],
    split: Annotated[Path, typer.Option(help="Persisted split JSON input.")],
    tracking_directory: Annotated[
        Path,
        typer.Option(
            "--tracking-dir", help="Local MLflow tracking directory."
        ),
    ],
    experiment_name: Annotated[
        str, typer.Option(help="MLflow experiment label.")
    ],
    repository: Annotated[
        Path, typer.Option(help="Git provenance repository.")
    ],
    new_attempt: Annotated[
        bool,
        typer.Option(
            "--new-attempt", help="Repeat a verified successful match."
        ),
    ] = False,
) -> None:
    """Fit a dense, top-k or soft MoE ViT using MLflow-owned storage.

    Material inputs are validated and fingerprinted before a tracking run is
    created. A verified matching run is skipped unless a new attempt is asked
    for explicitly.

    Args:
        config: Experiment YAML path; numerical settings come only from YAML.
        root: Prepared dataset root; this command never downloads data.
        split: Existing persisted train/validation partition.
        tracking_directory: Local directory containing `mlflow.db` and
            `artifacts/`.
        experiment_name: Descriptive MLflow experiment name.
        repository: Clean Git repository used for provenance and
            fingerprinting.
        new_attempt: Whether to repeat a verified successful matching job.

    Raises:
        ValueError: If soft routing requests an unsupported auxiliary loss, an
            input is invalid, the repository is dirty, or a matching attempt
            requires inspection.
        RuntimeError: If the requested device is unavailable or training,
            checkpoint staging or publication fails.
        OSError: If configuration, data, split or tracking paths cannot be
            accessed.
        pydantic.ValidationError: If the experiment configuration is invalid.
        subprocess.CalledProcessError: If Git provenance cannot be read.
        MlflowException: If MLflow tracking operations fail.
    """
    train(
        config=config,
        root=root,
        split=split,
        tracking_directory=tracking_directory,
        experiment_name=experiment_name,
        repository=repository,
        new_attempt=new_attempt,
    )


@app.command(name="evaluate")
def evaluate_command(
    *,
    tracking_directory: Annotated[
        Path, typer.Option("--tracking-dir", help="Local tracking directory.")
    ],
    run_id: Annotated[
        str, typer.Option("--run-id", help="Successful staged training run.")
    ],
    root: Annotated[Path, typer.Option(help="Prepared CIFAR-100 root.")],
    repository: Annotated[
        Path, typer.Option(help="Git provenance repository.")
    ],
) -> None:
    """Evaluate a training run's Best weights once on the full test set.

    Args:
        tracking_directory: Local directory containing the tracking store.
        run_id: FINISHED staged-v1 training run to evaluate.
        root: Prepared official dataset root, never downloaded.
        repository: Directory used for read-only Git provenance.

    Raises:
        ValueError: If the source, publication, reservation, or results are
            invalid.
        RuntimeError: If device setup, inference, or publication fails.
        OSError: If storage, data, or repository paths cannot be accessed.
    """
    evaluate(
        tracking_directory=tracking_directory,
        run_id=run_id,
        root=root,
        repository=repository,
    )


@app.command(name="capture-routing")
def capture_routing_command(
    *,
    tracking_directory: Annotated[
        Path, typer.Option("--tracking-dir", help="Local tracking directory.")
    ],
    run_id: Annotated[
        str, typer.Option("--run-id", help="Successful staged training run.")
    ],
    root: Annotated[Path, typer.Option(help="Prepared CIFAR-100 root.")],
    confirm_not_running: Annotated[
        bool, typer.Option(help="Confirm the previous attempt is inactive.")
    ] = False,
    retry_inference: Annotated[
        bool, typer.Option(help="Explicitly repeat an incomplete capture.")
    ] = False,
) -> None:
    """Capture routing from a training run's Best checkpoint.

    Args:
        tracking_directory: Local directory containing the tracking store.
        run_id: Successful staged training run ID.
        root: Prepared dataset root.
        confirm_not_running: Owner confirmation that the attempt is inactive.
        retry_inference: Request a new pass when no complete trace survives.

    Raises:
        ValueError: If the source, evidence or retry request is invalid.
        OSError: If data, tracking or staging files cannot be accessed.
        RuntimeError: If execution, checkpoint loading or publication fails.
        MlflowException: If tracking or artifact operations fail.
    """
    capture_routing(
        tracking_directory=tracking_directory,
        run_id=run_id,
        root=root,
        confirm_not_running=confirm_not_running,
        retry_inference=retry_inference,
    )


@app.command(name="analyze-routing")
def analyze_routing_command(
    *,
    tracking_directory: Annotated[
        Path, typer.Option("--tracking-dir", help="Local tracking directory.")
    ],
    run_id: Annotated[
        str, typer.Option("--run-id", help="Verified routing capture run ID.")
    ],
    output_dir: Annotated[
        Path,
        typer.Option("--output-dir", help="Directory for offline HTML plots."),
    ],
    token_scope: Annotated[
        Literal["cls", "patches"],
        typer.Option(help="Token subset: cls or patches."),
    ] = "patches",
    choice_scope: Annotated[
        Literal["first", "all"],
        typer.Option(help="Router choices: first or all."),
    ] = "all",
    assignment_scope: Annotated[
        Literal["requested", "executed"],
        typer.Option(help="Assignments: requested or capacity-executed."),
    ] = "requested",
    denominator: Annotated[
        Literal["requested_assignments", "tokens", "executed_assignments"],
        typer.Option(help="Usage share denominator."),
    ] = "requested_assignments",
    pair_denominator: Annotated[
        Literal["tokens", "executed_pairs"],
        typer.Option(help="Top-2 pair share denominator."),
    ] = "tokens",
    weighting: Annotated[
        Literal["count", "gate"],
        typer.Option(help="Usage weighting: count or gate."),
    ] = "count",
    classes: Annotated[
        str | None,
        typer.Option(help="Comma-separated true class IDs for rank plots."),
    ] = None,
    ranks: Annotated[
        str | None,
        typer.Option(help="Comma-separated patch-usage ranks (0 = winner)."),
    ] = None,
) -> None:
    """Visualize a verified routing capture without inference or mutation.

    Args:
        tracking_directory: Local MLflow tracking directory.
        run_id: Verified FINISHED routing capture run ID.
        output_dir: Directory receiving self-contained Plotly HTML files.
        token_scope: CLS or patch-token usage view.
        choice_scope: First or all requested router choices.
        assignment_scope: Requested or capacity-retained assignments.
        denominator: Expert usage share denominator.
        pair_denominator: Top-2 pair share denominator.
        weighting: Count or raw-gate usage weighting.
        classes: Optional comma-separated class IDs; defaults to all classes.
        ranks: Optional comma-separated ranks; defaults to winner rank zero.

    Raises:
        ValueError: If selectors or the published capture are invalid.
        OSError: If tracking artifacts or output files cannot be accessed.
    """
    analyze_routing(
        tracking_directory=tracking_directory,
        capture_run_id=run_id,
        output_dir=output_dir,
        token_scope=token_scope,
        choice_scope=choice_scope,
        assignment_scope=assignment_scope,
        denominator=denominator,
        pair_denominator=pair_denominator,
        weighting=weighting,
        class_ids=_parse_indices(value=classes, label="class"),
        ranks=_parse_indices(value=ranks, label="rank"),
    )


def _parse_indices(*, value: str | None, label: str) -> tuple[int, ...] | None:
    if value is None:
        return None
    try:
        return tuple(
            int(item.strip()) for item in value.split(",") if item.strip()
        )
    except ValueError as error:
        raise ValueError(
            f"{label} selection must be comma-separated integers"
        ) from error


@recover_app.command(name="publish")
def recover_publish_command(
    *,
    tracking_directory: Annotated[
        Path, typer.Option("--tracking-dir", help="Local tracking directory.")
    ],
    run_id: Annotated[
        str, typer.Option("--run-id", help="Training attempt identifier.")
    ],
    confirm_not_running: Annotated[
        bool,
        typer.Option(
            "--confirm-not-running",
            help="Confirm that no process is writing the attempt.",
        ),
    ],
) -> None:
    """Recover a completed training publication without retraining.

    Args:
        tracking_directory: Local directory containing the tracking store.
        run_id: Completed staged training attempt identifier.
        confirm_not_running: Owner confirmation that no process is writing.

    Raises:
        ValueError: If confirmation is absent or recovery evidence is invalid.
        OSError: If local files or storage operations fail.
        RuntimeError: If checkpoint loading or publication verification fails.
        MlflowException: If a tracking or artifact operation fails.
    """
    recover_publish(
        tracking_directory=tracking_directory,
        run_id=run_id,
        confirm_not_running=confirm_not_running,
    )


@recover_app.command(name="evaluation")
def recover_evaluation_command(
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
        ValueError: If confirmation, attempt history, or recovery evidence
            is invalid.
        RuntimeError: If device setup, inference, or publication fails.
        OSError: If storage, data, or repository paths cannot be accessed.
    """
    recover_evaluation(
        tracking_directory=tracking_directory,
        run_id=run_id,
        confirm_not_running=confirm_not_running,
        retry_inference=retry_inference,
        root=root,
        repository=repository,
    )


data_app.command(name="download")(download_dataset)
data_app.command(name="verify")(verify_dataset)
data_app.command(name="split")(write_split)
app.add_typer(typer_instance=data_app, name="data")
app.add_typer(typer_instance=recover_app, name="recover")
