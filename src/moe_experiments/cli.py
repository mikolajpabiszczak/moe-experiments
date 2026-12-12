"""Package command-line interface."""

import typer

from moe_experiments.data.download import download_dataset, verify_dataset
from moe_experiments.data.split import write_split
from moe_experiments.training.entrypoint import train
from moe_experiments.training.publication_cli import recover_publish_command
from moe_experiments.training.routing_capture_cli import (
    capture_routing_command,
)
from moe_experiments.training.staged_evaluation_cli import (
    evaluate_command,
    recover_evaluation_command,
)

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

data_app.command(name="download")(download_dataset)
data_app.command(name="verify")(verify_dataset)
data_app.command(name="split")(write_split)
app.add_typer(typer_instance=data_app, name="data")
recover_app.command(name="publish")(recover_publish_command)
recover_app.command(name="evaluation")(recover_evaluation_command)
app.add_typer(typer_instance=recover_app, name="recover")
app.command(name="train")(train)
app.command(name="evaluate")(evaluate_command)
app.command(name="capture-routing")(capture_routing_command)
