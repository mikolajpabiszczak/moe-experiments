from pathlib import Path
from typing import Annotated

import torch
import typer
from lightning.pytorch import Trainer, seed_everything
from lightning.pytorch.callbacks import LearningRateMonitor, ModelCheckpoint
from loguru import logger

from moe_experiments.config.loader import load_config
from moe_experiments.data.datamodule import CIFAR100DataModule
from moe_experiments.training.build import build_classification_module
from moe_experiments.training.tracking import (
    MLFlowInterruptCallback,
    build_mlflow_logger,
)


def _require_tracking_directory(value: Path | None) -> Path:
    if value is None:
        raise typer.BadParameter("--tracking-dir is required")
    return value


def train(
    *,
    config: Annotated[Path, typer.Option(help="Experiment YAML recipe.")],
    root: Annotated[Path, typer.Option(help="Prepared CIFAR-100 root.")],
    split: Annotated[Path, typer.Option(help="Persisted split JSON input.")],
    tracking_directory: Annotated[
        Path | None,
        typer.Option(
            "--tracking-dir",
            callback=_require_tracking_directory,
            help="Local MLflow tracking directory.",
        ),
    ] = None,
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
    checkpoint: Annotated[
        Path | None,
        typer.Option(help="Legacy best-validation checkpoint output."),
    ] = None,
    tracking_database: Annotated[
        Path | None, typer.Option(help="Legacy SQLite metadata file.")
    ] = None,
    artifact_root: Annotated[
        Path | None, typer.Option(help="Legacy MLflow artifact directory.")
    ] = None,
) -> None:
    """Expose the S12.5 training interface before lifecycle integration.

    Relative paths resolve against the caller's working directory. The
    tracking-directory lifecycle is not implemented in this scaffold.

    Args:
        config: Experiment YAML path; numerical settings come only from YAML.
        root: Already prepared dataset root; never downloaded by this command.
        split: Existing persisted train/validation partition.
        tracking_directory: Local directory containing tracking storage.
        experiment_name: Descriptive MLflow experiment name.
        repository: Directory used for read-only git provenance.
        new_attempt: Whether to request another verified successful attempt.
        checkpoint: Legacy best-validation-accuracy `.ckpt` output.
        tracking_database: Legacy SQLite metadata file.
        artifact_root: Legacy experiment artifact directory.

    Raises:
        NotImplementedError: If the new tracking-directory interface is used
            before its lifecycle is integrated.
        ValueError: If the legacy checkpoint filename is invalid or soft_moe
            requests an unsupported auxiliary loss.
        FileExistsError: If the legacy checkpoint already exists or is a
            symlink.
        RuntimeError: If the requested device is unavailable, data is corrupt,
            or PyTorch/Lightning cannot train or save the checkpoint.
        OSError: If config, data, split or output paths cannot be accessed.
        yaml.YAMLError: If recipe YAML is invalid.
        pydantic.ValidationError: If recipe or split contents are invalid.
        subprocess.CalledProcessError: If git provenance cannot be read.
        MlflowException: If tracking operations fail.
    """
    experiment = load_config(path=config)
    moe = experiment.model.moe
    if (
        moe is not None
        and moe.routing_mode == "soft_moe"
        and moe.aux_loss_weight != 0.0
    ):
        raise ValueError("soft_moe requires aux_loss_weight=0.0")
    if (
        checkpoint is None
        or tracking_database is None
        or artifact_root is None
    ):
        raise NotImplementedError(
            "S12.5 tracking-directory lifecycle is not implemented yet"
        )
    if checkpoint.exists() or checkpoint.is_symlink():
        raise FileExistsError(
            f"Checkpoint output already exists: {checkpoint}"
        )
    if checkpoint.suffix != ".ckpt" or any(
        brace in checkpoint.stem for brace in ("{", "}")
    ):
        raise ValueError(
            "Checkpoint must end in .ckpt without template braces"
        )
    device = experiment.runtime.device
    if device == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("Requested CUDA device is unavailable")
    if device == "mps" and not torch.backends.mps.is_available():
        raise RuntimeError("Requested MPS device is unavailable")
    checkpoint = checkpoint.resolve()
    checkpoint.parent.mkdir(parents=True, exist_ok=True)
    seed_everything(seed=experiment.seed, workers=True)
    data = experiment.data
    model_settings = experiment.model
    data_module = CIFAR100DataModule(
        root=root.resolve(),
        split_path=split.resolve(),
        seed=experiment.seed,
        image_size=model_settings.image_size,
        in_channels=model_settings.in_channels,
        num_classes=model_settings.num_classes,
        dataset=data.dataset,
        train_size=data.train_size,
        val_size=data.val_size,
        split_seed=data.split_seed,
        crop_padding=data.crop_padding,
        horizontal_flip_prob=data.horizontal_flip_prob,
        autoaugment=data.autoaugment,
        batch_size=data.batch_size,
        num_workers=data.num_workers,
        pin_memory=data.pin_memory,
        train_drop_last=data.train_drop_last,
    )
    data_module.prepare_data()
    data_module.setup(stage="fit")
    module = build_classification_module(config=experiment)
    optim = experiment.optim
    tracking_logger = build_mlflow_logger(
        database_path=tracking_database,
        artifact_root=artifact_root,
        experiment_name=experiment_name,
        run_name=experiment.name,
        repository_path=repository,
        resolved_config=experiment.model_dump(mode="json"),
    )
    trainer = Trainer(
        accelerator=device,
        devices=1,
        precision=experiment.runtime.precision,
        deterministic="warn",
        benchmark=False,
        default_root_dir=checkpoint.parent,
        max_epochs=optim.epochs,
        accumulate_grad_batches=optim.accumulate_grad_batches,
        gradient_clip_val=optim.gradient_clip_val,
        gradient_clip_algorithm="norm",
        limit_train_batches=experiment.runtime.limit_train_batches,
        limit_val_batches=experiment.runtime.limit_val_batches,
        log_every_n_steps=experiment.runtime.log_every_n_steps,
        num_sanity_val_steps=0,
        logger=tracking_logger,
        callbacks=[
            MLFlowInterruptCallback(),
            LearningRateMonitor(logging_interval="step"),
            ModelCheckpoint(
                dirpath=checkpoint.parent,
                filename=checkpoint.stem,
                monitor="val_accuracy",
                mode="max",
                save_top_k=1,
                save_last=False,
                save_weights_only=False,
                every_n_epochs=1,
                save_on_train_epoch_end=False,
                enable_version_counter=False,
                auto_insert_metric_name=False,
            ),
        ],
        enable_progress_bar=True,
        enable_model_summary=True,
    )
    trainer.fit(model=module, datamodule=data_module)
    logger.info(
        "Saved best-validation checkpoint to {}; MLflow run {}",
        checkpoint,
        tracking_logger.run_id,
    )
