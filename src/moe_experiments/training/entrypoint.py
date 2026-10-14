from pathlib import Path
from typing import Annotated

import torch
import typer
from lightning.pytorch import Trainer, seed_everything
from lightning.pytorch.callbacks import LearningRateMonitor, ModelCheckpoint
from loguru import logger

from moe_experiments.config.loader import load_config
from moe_experiments.data.datamodule import CIFAR100DataModule
from moe_experiments.models.vit import ViT
from moe_experiments.training.module import ClassificationModule
from moe_experiments.training.tracking import (
    MLFlowInterruptCallback,
    build_mlflow_logger,
)

app: typer.Typer = typer.Typer()


@app.command()
def train(
    *,
    config: Annotated[Path, typer.Option(help="Experiment YAML recipe.")],
    root: Annotated[Path, typer.Option(help="Prepared CIFAR-100 root.")],
    split: Annotated[Path, typer.Option(help="Persisted split JSON input.")],
    checkpoint: Annotated[
        Path, typer.Option(help="New best-validation-accuracy .ckpt output.")
    ],
    tracking_database: Annotated[
        Path, typer.Option(help="SQLite metadata file.")
    ],
    artifact_root: Annotated[
        Path, typer.Option(help="MLflow artifact directory.")
    ],
    experiment_name: Annotated[
        str, typer.Option(help="MLflow experiment label.")
    ],
    repository: Annotated[
        Path, typer.Option(help="Git provenance repository.")
    ],
) -> None:
    """Fit a dense, top-k or soft MoE ViT with explicit inputs and outputs.

    Relative paths resolve against the caller's working directory.

    Args:
        config: Experiment YAML path; numerical settings come only from YAML.
        root: Already prepared dataset root; never downloaded by this command.
        split: Existing persisted train/validation partition.
        checkpoint: New best-validation-accuracy `.ckpt` path without
            filename template braces.
        tracking_database: Explicit SQLite metadata file.
        artifact_root: Explicit experiment artifact directory.
        experiment_name: Descriptive MLflow experiment name.
        repository: Directory used for read-only git provenance.

    Raises:
        ValueError: If the checkpoint filename is invalid or soft_moe requests
            an unsupported auxiliary loss.
        FileExistsError: If the checkpoint already exists or is a symlink.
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
    with torch.device(device=device):
        model = ViT(
            image_size=model_settings.image_size,
            patch_size=model_settings.patch_size,
            in_channels=model_settings.in_channels,
            num_classes=model_settings.num_classes,
            d_model=model_settings.d_model,
            num_layers=model_settings.num_layers,
            num_heads=model_settings.num_heads,
            ffn_hidden_dim=model_settings.ffn_hidden_dim,
            dropout=model_settings.dropout,
            attention_dropout=model_settings.attention_dropout,
            cls_init_std=model_settings.cls_init_std,
            num_experts=moe.num_experts if moe is not None else None,
            expert_hidden_dim=moe.expert_hidden_dim
            if moe is not None
            else None,
            capacity_factor=moe.capacity_factor if moe is not None else None,
            top_k=moe.top_k if moe is not None else 1,
            k_target=moe.k_target if moe is not None else None,
            learn_k=moe.learn_k if moe is not None else False,
            tau=moe.tau if moe is not None else None,
            hard_threshold_coeff=moe.hard_threshold_coeff
            if moe is not None
            else None,
        )
    optim = experiment.optim
    module = ClassificationModule(
        model=model,
        lr=optim.optimizer.lr,
        weight_decay=optim.optimizer.weight_decay,
        betas=optim.optimizer.betas,
        eps=optim.optimizer.eps,
        warmup_epochs=optim.warmup_epochs,
        min_lr=optim.min_lr,
        label_smoothing=optim.label_smoothing,
        alpha_start=moe.alpha_start if moe is not None else None,
        alpha_end=moe.alpha_end if moe is not None else None,
        aux_loss_weight=moe.aux_loss_weight if moe is not None else 0.0,
    )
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


if __name__ == "__main__":
    app()
