from pathlib import Path
from typing import Annotated

import torch
import typer
from lightning.pytorch import Trainer, seed_everything
from lightning.pytorch.callbacks import LearningRateMonitor
from loguru import logger
from mlflow.entities import Run
from mlflow.tracking.client import MlflowClient

from moe_experiments.config.loader import load_config
from moe_experiments.data.datamodule import CIFAR100DataModule
from moe_experiments.data.split import load_split
from moe_experiments.training.build import build_classification_module
from moe_experiments.training.fingerprint import (
    FingerprintResult,
    compute_fingerprint,
)
from moe_experiments.training.publication import (
    publish_training,
    record_training_completion,
)
from moe_experiments.training.staging import EpochBoundaryCheckpoint
from moe_experiments.training.tracking import (
    MLFlowInterruptCallback,
    create_deferred_training_run,
    prepare_training_store,
    validate_tracking_directory_for_repository,
)


def _matching_runs(
    *, client: MlflowClient, experiment_id: str, fingerprint: FingerprintResult
) -> list[Run]:
    matches: list[Run] = []
    page_token: str | None = None
    while True:
        # Inspect every page so an older unresolved attempt cannot be hidden.
        page = client.search_runs(
            experiment_ids=[experiment_id],
            filter_string=f"tags.fingerprint = '{fingerprint.digest}'",
            max_results=1000,
            page_token=page_token,
        )
        matches.extend(page)
        page_token = page.token
        if page_token is None:
            return matches


def train(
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
    experiment = load_config(path=config)
    moe = experiment.model.moe
    if (
        moe is not None
        and moe.routing_mode == "soft_moe"
        and moe.aux_loss_weight != 0.0
    ):
        raise ValueError("soft_moe requires aux_loss_weight=0.0")

    device = experiment.runtime.device
    if device == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("Requested CUDA device is unavailable")
    if device == "mps" and not torch.backends.mps.is_available():
        raise RuntimeError("Requested MPS device is unavailable")

    root_path = root.resolve()
    split_path = split.resolve()
    data = experiment.data
    model_settings = experiment.model
    data_module = CIFAR100DataModule(
        root=root_path,
        split_path=split_path,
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
    persisted_split = load_split(path=split_path)
    data_module.setup(stage="fit")
    fingerprint = compute_fingerprint(
        config=experiment,
        split=persisted_split,
        data_root=root_path,
        repository=repository.resolve(),
    )

    validate_tracking_directory_for_repository(
        tracking_directory=tracking_directory,
        repository_path=repository,
    )
    tracking_directory, client, experiment_id = prepare_training_store(
        tracking_directory=tracking_directory,
        experiment_name=experiment_name,
    )
    matching = _matching_runs(
        client=client,
        experiment_id=experiment_id,
        fingerprint=fingerprint,
    )
    successful = [run for run in matching if run.info.status == "FINISHED"]
    if successful:
        selected = max(
            successful,
            key=lambda run: (
                run.info.end_time if run.info.end_time is not None else -1,
                run.info.run_id,
            ),
        )
        if new_attempt:
            if any(run.info.status != "FINISHED" for run in matching):
                raise ValueError(
                    "Cannot create a new attempt while matching runs are "
                    "incomplete, failed or interrupted"
                )
            publish_training(
                tracking_directory=tracking_directory,
                run_id=selected.info.run_id,
            )
            for run in successful:
                if run.info.run_id != selected.info.run_id:
                    publish_training(
                        tracking_directory=tracking_directory,
                        run_id=run.info.run_id,
                    )
        else:
            publish_training(
                tracking_directory=tracking_directory,
                run_id=selected.info.run_id,
            )
            logger.info(
                "Skipping verified MLflow run {} with fingerprint {}",
                selected.info.run_id,
                fingerprint.digest,
            )
            return
    elif matching:
        raise ValueError(
            "Fingerprint has an incomplete, failed, interrupted or "
            "unpublished attempt; inspect it before training"
        )

    seed_everything(seed=experiment.seed, workers=True)
    module = build_classification_module(config=experiment)
    tracking_logger, run_id = create_deferred_training_run(
        client=client,
        experiment_id=experiment_id,
        tracking_directory=tracking_directory,
        run_name=experiment.name,
        repository_path=repository.resolve(),
        resolved_config=experiment.model_dump(mode="json"),
        fingerprint=fingerprint,
    )
    optim = experiment.optim
    try:
        trainer = Trainer(
            accelerator=device,
            devices=1,
            precision=experiment.runtime.precision,
            deterministic="warn",
            benchmark=False,
            default_root_dir=tracking_directory,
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
                EpochBoundaryCheckpoint(
                    tracking_directory=tracking_directory,
                    run_id=run_id,
                    fingerprint=fingerprint,
                ),
            ],
            # The custom callback prevents Lightning's default checkpoint.
            enable_checkpointing=True,
            enable_progress_bar=True,
            enable_model_summary=True,
        )
        trainer.fit(model=module, datamodule=data_module)
    except BaseException:
        try:
            tracking_logger.finalize(status="failed")
        except Exception as cleanup_error:
            logger.exception(
                "Could not finalize training run {} after fit error: {}",
                run_id,
                cleanup_error,
            )
        raise
    try:
        record_training_completion(
            trainer=trainer,
            tracking_directory=tracking_directory,
            run_id=run_id,
        )
        publish_training(
            tracking_directory=tracking_directory,
            run_id=run_id,
        )
    except BaseException:
        try:
            tracking_logger.finalize(status="failed")
        except Exception as cleanup_error:
            logger.exception(
                "Could not finalize training run {} after completion "
                "error: {}",
                run_id,
                cleanup_error,
            )
        raise
    logger.info(
        "Published verified MLflow run {} with fingerprint {}",
        run_id,
        fingerprint.digest,
    )
