import hashlib
import json
import math
import sys
from collections.abc import Mapping, Sequence
from itertools import pairwise
from pathlib import Path, PurePosixPath
from tempfile import TemporaryDirectory
from typing import Annotated, override
from urllib.parse import unquote, urlparse

import torch
import typer
import yaml
from lightning.pytorch import (
    Callback,
    LightningModule,
    Trainer,
    seed_everything,
)
from loguru import logger
from mlflow.entities import Metric
from mlflow.tracking.client import MlflowClient
from torch import Tensor

from moe_experiments.config.experiment import ExperimentConfig
from moe_experiments.data.datamodule import CIFAR100DataModule
from moe_experiments.models.vit import ViT
from moe_experiments.training.module import ClassificationModule
from moe_experiments.training.tracking import JsonValue, build_mlflow_logger

app: typer.Typer = typer.Typer()


class _TestSamples(Callback):
    def __init__(self) -> None:
        self.count = 0

    @override
    def on_test_batch_end(
        self,
        trainer: Trainer,
        pl_module: LightningModule,
        outputs: Tensor | Mapping[str, object] | None,
        batch: Sequence[Tensor],
        batch_idx: int,
        dataloader_idx: int = 0,
    ) -> None:
        self.count += batch[0].shape[0]


def _selected_state(
    *,
    checkpoint: Path,
    metadata: Path,
    history: list[Metric],
    epochs: int,
) -> tuple[dict[str, Tensor], int, int, Path]:
    with metadata.open(encoding="utf-8") as stream:
        details = yaml.safe_load(stream=stream)
    required = {
        "monitor": "val_accuracy",
        "mode": "max",
        "save_last": False,
        "save_top_k": 1,
        "save_weights_only": False,
        "_every_n_train_steps": 0,
    }
    if (
        not isinstance(details, dict)
        or details.get("original_filename") != checkpoint.name
        or not isinstance(details.get("Checkpoint"), dict)
        or any(
            details["Checkpoint"].get(key) != value
            for key, value in required.items()
        )
    ):
        raise ValueError("Artifact metadata is not best-validation selection")
    history = sorted(history, key=lambda metric: metric.step)
    if (
        len(history) != epochs
        or any(
            not math.isfinite(metric.value) or not 0.0 <= metric.value <= 1.0
            for metric in history
        )
        or any(
            previous.step >= current.step
            for previous, current in pairwise(history)
        )
    ):
        raise ValueError("Source run lacks complete valid validation history")
    selected_epoch = max(
        range(len(history)), key=lambda epoch: history[epoch].value
    )
    selected = history[selected_epoch]
    saved = torch.load(f=checkpoint, map_location="cpu", weights_only=True)
    if (
        not isinstance(saved, dict)
        or saved.get("epoch") != selected_epoch
        or saved.get("global_step") != selected.step + 1
        or not isinstance(saved.get("optimizer_states"), list)
        or len(saved["optimizer_states"]) != 1
        or not isinstance(saved.get("lr_schedulers"), list)
        or len(saved["lr_schedulers"]) != 1
        or not isinstance(saved.get("callbacks"), dict)
    ):
        raise ValueError("Checkpoint is not the selected full training state")
    callbacks = [
        state
        for state in saved["callbacks"].values()
        if isinstance(state, dict) and state.get("monitor") == "val_accuracy"
    ]
    if len(callbacks) != 1:
        raise ValueError("Checkpoint lacks unique validation selection state")
    callback = callbacks[0]
    best_path = callback.get("best_model_path")
    score = callback.get("best_model_score")
    if (
        not isinstance(best_path, str)
        or Path(best_path).name != checkpoint.name
        or not isinstance(score, Tensor)
        or score.numel() != 1
        or score.item() != selected.value
        or details.get("score") != selected.value
        or not isinstance(callback.get("best_k_models"), dict)
        or list(callback["best_k_models"]) != [best_path]
    ):
        raise ValueError("Checkpoint and artifact selection scores disagree")
    state = saved.get("state_dict")
    if not isinstance(state, dict) or not all(
        isinstance(key, str) and isinstance(value, Tensor)
        for key, value in state.items()
    ):
        raise ValueError("Checkpoint has an invalid model state dictionary")
    return state, selected_epoch, selected.step + 1, Path(best_path)


def resolve_output(
    *,
    tracking_database: Path,
    run_id: str,
    checkpoint_artifact: str,
    repository: Path,
    output: Path | None,
    directory: Path | None,
) -> Path:
    """Resolve the result destination without writes or run reservation.

    Args:
        tracking_database: Existing local SQLite metadata file.
        run_id: Explicit successful training run.
        checkpoint_artifact: Native best-checkpoint artifact path.
        repository: Current repository containing models.
        output: Explicit output override, taking precedence over directory.
        directory: Explicit directory override for test.json.

    Returns:
        Explicit output or original checkpoint directory plus test.json.

    Raises:
        FileNotFoundError: If the database or artifacts are missing.
        ValueError: If selection or the inferred repository path is invalid.
        OSError: If database, artifact or repository paths cannot be accessed.
        UnicodeDecodeError: If config or metadata is not valid UTF-8.
        yaml.YAMLError: If checkpoint metadata cannot be parsed.
        pydantic.ValidationError: If the source configuration is invalid.
        RuntimeError: If checkpoint tensors cannot be loaded.
        MlflowException: If source tracking queries fail.
    """
    if output is not None:
        return output
    if directory is not None:
        return directory / "test.json"
    database = tracking_database.resolve()
    if not database.is_file():
        raise FileNotFoundError(
            f"Tracking database does not exist: {database}"
        )
    artifact = PurePosixPath(checkpoint_artifact)
    if (
        len(artifact.parts) != 2
        or artifact.parts[0] != artifact.stem
        or artifact.suffix != ".ckpt"
        or str(object=artifact) != checkpoint_artifact
        or "\\" in checkpoint_artifact
    ):
        raise ValueError("Expected native <stem>/<stem>.ckpt artifact path")
    client = MlflowClient(tracking_uri=f"sqlite:///{database}")
    source = client.get_run(run_id=run_id)
    if source.info.status != "FINISHED" or "source_run_id" in source.data.tags:
        raise ValueError("Source must be a successful FINISHED training run")
    location = urlparse(url=source.info.artifact_uri)
    if location.scheme != "file" or location.netloc not in ("", "localhost"):
        raise ValueError("Evaluation requires local file artifact storage")
    artifacts = Path(unquote(string=location.path))
    experiment = ExperimentConfig.model_validate_json(
        json_data=(artifacts / "config/resolved.json").read_text(
            encoding="utf-8"
        )
    )
    _, _, _, original = _selected_state(
        checkpoint=artifacts / checkpoint_artifact,
        metadata=artifacts / artifact.parent / "metadata.yaml",
        history=client.get_metric_history(run_id=run_id, key="val_accuracy"),
        epochs=experiment.optim.epochs,
    )
    models = repository.absolute() / "models"
    destination = original.parent / "test.json"
    # Check ownership and symlinks without requiring the checkpoint.
    if (
        not original.is_absolute()
        or not destination.is_relative_to(models)
        or not destination.resolve().is_relative_to(
            repository.resolve() / "models"
        )
    ):
        raise ValueError(
            "Original checkpoint is outside current repository/models; "
            "provide an explicit --output or --dir override"
        )
    return destination


@app.command()
def evaluate(
    *,
    tracking_database: Annotated[
        Path, typer.Option(help="Existing local MLflow SQLite database.")
    ],
    run_id: Annotated[
        str, typer.Option(help="Successful source training run.")
    ],
    checkpoint_artifact: Annotated[
        str,
        typer.Option(help="Explicit native best-checkpoint artifact path."),
    ],
    root: Annotated[Path, typer.Option(help="Prepared CIFAR-100 root.")],
    repository: Annotated[
        Path, typer.Option(help="Git provenance repository.")
    ],
    output: Annotated[
        Path | None, typer.Option(help="New final-test .json output override.")
    ] = None,
    directory: Annotated[
        Path | None, typer.Option("--dir", help="Directory for test.json.")
    ] = None,
    resolve_output_only: Annotated[
        bool,
        typer.Option("--resolve-output", help="Print destination read-only."),
    ] = False,
) -> None:
    """Evaluate a training run's selected weights once over the full test set.

    Relative paths resolve against the caller's working directory. Preflight
    failures do not reserve the source run. After reservation, failures mark
    the evaluation failed and prevent automatic retries.

    Args:
        tracking_database: Existing source SQLite metadata file.
        run_id: Successful training run with resolved config and checkpoints.
        checkpoint_artifact: Native `<stem>/<stem>.ckpt` artifact to verify.
        root: Prepared official dataset root, never downloaded.
        output: New JSON result override, never overwritten.
        repository: Directory used for read-only evaluation git provenance.
        directory: Output directory override, unless output is supplied.
        resolve_output_only: Print destination without reserving or evaluating.

    Raises:
        FileNotFoundError: If the tracking database does not exist.
        FileExistsError: If output exists or is a symlink.
        ValueError: If output/artifact paths, run selection, dataset size,
            validation history, metadata or metrics are invalid, or the
            source run has already been reserved for evaluation, or soft_moe
            requests an auxiliary loss or has invalid saved temperature.
        RuntimeError: If the device is unavailable, weights do not match
            the source configuration, or data/inference operations fail.
        OSError: If storage, data or repository paths cannot be accessed.
        UnicodeDecodeError: If run config or metadata is not valid UTF-8.
        yaml.YAMLError: If checkpoint metadata cannot be parsed.
        pydantic.ValidationError: If the source configuration is invalid.
        subprocess.CalledProcessError: If git provenance cannot be read.
        MlflowException: If tracking or artifact operations fail.
    """
    output = resolve_output(
        tracking_database=tracking_database,
        run_id=run_id,
        checkpoint_artifact=checkpoint_artifact,
        repository=repository,
        output=output,
        directory=directory,
    )
    if resolve_output_only:
        sys.stdout.write(str(object=output) + "\n")
        return
    if output.exists() or output.is_symlink():
        raise FileExistsError(f"Evaluation output already exists: {output}")
    if output.suffix != ".json":
        raise ValueError("Evaluation output must end in .json")
    tracking_database = tracking_database.resolve()
    if not tracking_database.is_file():
        raise FileNotFoundError(
            f"Tracking database does not exist: {tracking_database}"
        )
    artifact = PurePosixPath(checkpoint_artifact)
    if (
        len(artifact.parts) != 2
        or artifact.parts[0] != artifact.stem
        or artifact.suffix != ".ckpt"
        or str(object=artifact) != checkpoint_artifact
        or "\\" in checkpoint_artifact
    ):
        raise ValueError("Expected native <stem>/<stem>.ckpt artifact path")
    client = MlflowClient(tracking_uri=f"sqlite:///{tracking_database}")
    source = client.get_run(run_id=run_id)
    if source.info.status != "FINISHED" or "source_run_id" in source.data.tags:
        raise ValueError("Source must be a successful FINISHED training run")
    if "evaluation_run_id" in source.data.tags:
        raise ValueError("Source run already has an evaluation reservation")
    source_experiment = client.get_experiment(
        experiment_id=source.info.experiment_id
    )
    if source_experiment is None:
        raise ValueError("Source experiment does not exist")
    location = urlparse(url=source_experiment.artifact_location)
    if location.scheme != "file" or location.netloc not in ("", "localhost"):
        raise ValueError("Evaluation requires local file artifact storage")
    artifact_root = Path(unquote(string=location.path))
    with TemporaryDirectory(prefix="moe-evaluation-") as download_directory:
        downloaded_config = client.download_artifacts(
            run_id=run_id,
            path="config/resolved.json",
            dst_path=download_directory,
        )
        experiment = ExperimentConfig.model_validate_json(
            json_data=Path(downloaded_config).read_text(encoding="utf-8")
        )
        if (
            experiment.model.moe is not None
            and experiment.model.moe.routing_mode == "soft_moe"
            and experiment.model.moe.aux_loss_weight != 0.0
        ):
            raise ValueError("soft_moe requires aux_loss_weight=0.0")
        checkpoint = Path(
            client.download_artifacts(
                run_id=run_id,
                path=checkpoint_artifact,
                dst_path=download_directory,
            )
        )
        metadata = Path(
            client.download_artifacts(
                run_id=run_id,
                path=f"{artifact.parent}/metadata.yaml",
                dst_path=download_directory,
            )
        )
        state, epoch, step, _ = _selected_state(
            checkpoint=checkpoint,
            metadata=metadata,
            history=client.get_metric_history(
                run_id=run_id, key="val_accuracy"
            ),
            epochs=experiment.optim.epochs,
        )
        with checkpoint.open(mode="rb") as stream:
            digest = hashlib.file_digest(stream, "sha256")
        device = experiment.runtime.device
        if device == "cuda" and not torch.cuda.is_available():
            raise RuntimeError("Requested CUDA device is unavailable")
        if device == "mps" and not torch.backends.mps.is_available():
            raise RuntimeError("Requested MPS device is unavailable")
        seed_everything(seed=experiment.seed, workers=True)
        settings = experiment.model
        moe = settings.moe
        with torch.device(device=device):
            model = ViT(
                image_size=settings.image_size,
                patch_size=settings.patch_size,
                in_channels=settings.in_channels,
                num_classes=settings.num_classes,
                d_model=settings.d_model,
                num_layers=settings.num_layers,
                num_heads=settings.num_heads,
                ffn_hidden_dim=settings.ffn_hidden_dim,
                dropout=settings.dropout,
                attention_dropout=settings.attention_dropout,
                cls_init_std=settings.cls_init_std,
                num_experts=moe.num_experts if moe is not None else None,
                expert_hidden_dim=moe.expert_hidden_dim
                if moe is not None
                else None,
                capacity_factor=moe.capacity_factor
                if moe is not None
                else None,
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
        module.load_state_dict(state_dict=state, strict=True)
        if module.soft_alpha is not None and (
            not torch.isfinite(input=module.soft_alpha).item()
            or module.soft_alpha.item() <= 0.0
        ):
            raise ValueError(
                "Selected soft temperature must be finite and positive"
            )
        data = experiment.data
        data_module = CIFAR100DataModule(
            root=root.resolve(),
            split_path=None,
            seed=experiment.seed,
            image_size=settings.image_size,
            in_channels=settings.in_channels,
            num_classes=settings.num_classes,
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
        data_module.setup(stage="test")
        output = output.absolute()
        output.parent.mkdir(parents=True, exist_ok=True)
        tracking_logger = build_mlflow_logger(
            database_path=tracking_database,
            artifact_root=artifact_root,
            experiment_name=source_experiment.name,
            run_name=f"{experiment.name}-test",
            repository_path=repository,
            resolved_config=experiment.model_dump(mode="json"),
            source_run_id=run_id,
        )
        evaluation_id: str | None = None
        try:
            evaluation_id = tracking_logger.run_id
            if not isinstance(evaluation_id, str):
                raise RuntimeError("Evaluation logger did not create a run ID")
            samples = _TestSamples()
            trainer = Trainer(
                accelerator=device,
                devices=1,
                precision=experiment.runtime.precision,
                deterministic="warn",
                benchmark=False,
                default_root_dir=download_directory,
                limit_test_batches=1.0,
                logger=False,
                callbacks=[samples],
                enable_checkpointing=False,
                enable_progress_bar=False,
                enable_model_summary=False,
            )
            # Keep the tracking run open until both result writes succeed.
            results = trainer.test(
                model=module, datamodule=data_module, verbose=False
            )
            if samples.count != 10000 or len(results) != 1:
                raise ValueError(
                    "Evaluation must cover exactly 10000 examples"
                )
            metrics = results[0]
            if (
                "test_loss" not in metrics
                or "test_accuracy" not in metrics
                or any(
                    not name.startswith("test_")
                    or not isinstance(value, (int, float))
                    or not math.isfinite(value)
                    for name, value in metrics.items()
                )
            ):
                raise ValueError("Evaluation returned invalid test metrics")
            payload: dict[str, JsonValue] = {
                "source_run_id": run_id,
                "evaluation_run_id": evaluation_id,
                "checkpoint_artifact": checkpoint_artifact,
                "checkpoint_sha256": digest.hexdigest(),
                "selected_epoch": epoch,
                "selected_global_step": step,
                "sample_count": samples.count,
                "metrics": dict[str, JsonValue](metrics),
            }
            serialized = json.dumps(obj=payload, indent=2, allow_nan=False)
            tracking_logger.log_metrics(metrics=metrics, step=step)
            client.log_dict(
                run_id=evaluation_id,
                dictionary=payload,
                artifact_file="evaluation/results.json",
            )
            with output.open(mode="x", encoding="utf-8") as stream:
                stream.write(serialized + "\n")
            tracking_logger.finalize(status="success")
        except Exception:
            try:
                tracking_logger.finalize(status="failed")
            except Exception as cleanup_error:
                logger.exception(
                    "Failed to terminate evaluation run {}: {}",
                    evaluation_id,
                    cleanup_error,
                )
            raise
    logger.info(
        "Saved final-test evaluation to {}; MLflow run {} (source {})",
        output,
        evaluation_id,
        run_id,
    )


if __name__ == "__main__":
    app()
