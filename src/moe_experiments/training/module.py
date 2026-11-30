from collections.abc import Sequence
from dataclasses import dataclass
from typing import Literal, override

import torch
from jaxtyping import Float
from lightning.pytorch import LightningModule
from lightning.pytorch.utilities.types import OptimizerLRSchedulerConfig
from torch import Tensor
from torch.nn import functional as F
from torch.optim import AdamW
from torchmetrics.classification import MulticlassAccuracy

from moe_experiments.metrics.routing import RoutingMetrics, SoftRoutingMetrics
from moe_experiments.models.moe.ffn import MoEFFN
from moe_experiments.models.transformer_block import TransformerBlock
from moe_experiments.models.vit import ViT
from moe_experiments.training._epoch_metrics import (
    TRAIN_AUX_LOSS,
    TRAIN_CLASSIFICATION_LOSS,
    accuracy_name,
    loss_name,
    routing_count_names,
    routing_mean_names,
)
from moe_experiments.training.schedule import (
    build_lr_scheduler,
    cosine_temperature,
)


@dataclass
class _LayerRoutingAccumulator:
    """Accumulate per-layer weighted routing means and rejection sums."""

    mean_names: tuple[str, ...]
    mean_sum: Tensor
    tokens_dropped: Tensor
    capacity_overflow: Tensor
    token_count: int


class ClassificationModule(LightningModule):
    """Run classification steps and sample-weighted epoch metrics for a ViT.

    Lightning computes and resets the logged, stage-specific accuracy objects
    at epoch boundaries. Loss uses batch-size-weighted tensor logging.
    MoE diagnostics use token-weighted means or sums for rejection counts.
    Soft temperature advances per optimizer update and is checkpointed at
    validation; dense/top-k state dictionaries contain no temperature key.

    Args:
        model: Explicitly constructed ViT returning raw classification logits.
        lr: Positive finite base learning rate from validated configuration.
        weight_decay: Finite nonnegative AdamW weight decay applied to all
            model parameters, including biases and normalization parameters.
        betas: Validated AdamW moment decay rates, each in [0, 1).
        eps: Positive finite AdamW denominator constant.
        warmup_epochs: Nonnegative number of initial warmup epochs; the
            configured training duration must leave a cosine-decay phase.
        min_lr: Finite nonnegative final learning rate, no greater than lr.
        label_smoothing: Validated uniform-mixture weight in [0, 1], used
            during training only. Validation and test use zero.
        alpha_start: Positive soft temperature endpoint from configuration,
            or None for dense/top-k models.
        alpha_end: Positive soft temperature endpoint from configuration,
            or None for dense/top-k models.
        aux_loss_weight: Finite nonnegative auxiliary weight from validated
            configuration. Positive values add the weighted mean MoE loss
            during training only; zero keeps classification-only training
            while still computing routing diagnostics. Soft models require
            zero because no soft balancing loss is defined.

    Raises:
        ValueError: If temperature settings do not match the model's routing
            mode or soft training requests an auxiliary loss.
    """

    soft_alpha: Tensor | None

    def __init__(
        self,
        *,
        model: ViT,
        lr: float,
        weight_decay: float,
        betas: tuple[float, float],
        eps: float,
        warmup_epochs: int,
        min_lr: float,
        label_smoothing: float,
        alpha_start: float | None,
        alpha_end: float | None,
        aux_loss_weight: float = 0.0,
    ) -> None:
        super().__init__()
        self.model = model
        self._lr = lr
        self._weight_decay = weight_decay
        self._betas = betas
        self._eps = eps
        self._warmup_epochs = warmup_epochs
        self._min_lr = min_lr
        self._label_smoothing = label_smoothing
        self._aux_loss_weight = aux_loss_weight
        self._alpha_start = alpha_start
        self._alpha_end = alpha_end
        if model.k_target is not None:
            if alpha_start is None or alpha_end is None:
                raise ValueError("Soft models require both alpha endpoints")
            if aux_loss_weight != 0.0:
                raise ValueError("soft_moe requires aux_loss_weight=0.0")
        elif alpha_start is not None or alpha_end is not None:
            raise ValueError("Alpha endpoints require a soft model")
        self._total_steps: int = 0
        self._routing_accumulators: dict[
            Literal["train", "val", "test"],
            dict[int, _LayerRoutingAccumulator],
        ] = {
            "train": {},
            "val": {},
            "test": {},
        }
        self.register_buffer(
            name="soft_alpha",
            tensor=torch.tensor(data=alpha_start)
            if alpha_start is not None
            else None,
        )
        # Class inference preserves valid one-class models.
        self.train_accuracy = MulticlassAccuracy(average="micro", top_k=1)
        self.val_accuracy = MulticlassAccuracy(average="micro", top_k=1)
        self.test_accuracy = MulticlassAccuracy(average="micro", top_k=1)

    @override
    def configure_optimizers(self) -> OptimizerLRSchedulerConfig:
        """Build AdamW and an update-indexed schedule for the attached Trainer.

        Returns:
            AdamW over all model parameters and a warmup/cosine scheduler
            advanced after each optimizer update. Counts use the Trainer's
            actual batches, accumulation and configured training duration.

        Raises:
            RuntimeError: If no Trainer is attached.
            ValueError: If training does not have finite positive update and
                batch counts or warmup leaves no decay updates.
        """
        total_steps = self.trainer.estimated_stepping_batches
        training_batches = self.trainer.num_training_batches
        if not isinstance(total_steps, int) or total_steps <= 0:
            raise ValueError(
                "Training requires a finite positive optimizer-update count"
            )
        if not isinstance(training_batches, int) or training_batches <= 0:
            raise ValueError(
                "Training requires a finite positive training-batch count"
            )
        accumulation = self.trainer.accumulate_grad_batches
        # The final incomplete accumulation group still produces an update.
        updates_per_epoch = (
            training_batches + accumulation - 1
        ) // accumulation
        self._total_steps = total_steps
        optimizer = AdamW(
            params=self.model.parameters(),
            lr=self._lr,
            weight_decay=self._weight_decay,
            betas=self._betas,
            eps=self._eps,
        )
        scheduler = build_lr_scheduler(
            optimizer=optimizer,
            total_steps=total_steps,
            warmup_steps=updates_per_epoch * self._warmup_epochs,
            min_lr=self._min_lr,
        )
        return {
            "optimizer": optimizer,
            "lr_scheduler": {
                "scheduler": scheduler,
                "interval": "step",
                "frequency": 1,
            },
        }

    @override
    def on_train_batch_start(
        self, batch: Sequence[Tensor], batch_idx: int
    ) -> None:
        """Set soft temperature for the upcoming optimizer update.

        Args:
            batch: Training images and labels, unused by the temperature clock.
            batch_idx: Minibatch index, unused because accumulation shares
                alpha.

        Raises:
            ValueError: If the attached fit lacks a positive update count.
        """
        if self.soft_alpha is not None:
            assert self._alpha_start is not None
            assert self._alpha_end is not None
            # global_step stays fixed throughout an accumulation group.
            self.soft_alpha.fill_(
                value=cosine_temperature(
                    alpha_start=self._alpha_start,
                    alpha_end=self._alpha_end,
                    step=self.global_step,
                    total_steps=self._total_steps,
                )
            )

    @override
    def forward(self, x: Float[Tensor, "B C IH IW"]) -> Float[Tensor, "B N"]:
        """Return the wrapped model's raw classification logits.

        Args:
            x: Floating-point images shaped (B, C, IH, IW), with channels
                and spatial dimensions matching the wrapped ViT.

        Returns:
            Raw logits shaped (B, N), where N is the model's class count.

        Raises:
            ValueError: If channels or spatial dimensions do not match the ViT
                or soft temperature is invalid.
        """
        if self.soft_alpha is not None:
            return self.model.forward_with_soft_routing(
                x=x, alpha=self.soft_alpha
            )
        return self.model(x=x)

    def _log_routing_metrics(
        self,
        *,
        stage: Literal["train", "val", "test"],
        layer_metrics: dict[int, RoutingMetrics],
    ) -> None:
        for layer, metrics in layer_metrics.items():
            mean_names = routing_mean_names(
                stage=stage,
                layer=layer,
                routing_mode="top_k",
                num_experts=metrics.expert_fraction.numel(),
            )
            mean_values = torch.cat(
                tensors=(
                    metrics.router_entropy.unsqueeze(dim=0),
                    metrics.aux_loss.unsqueeze(dim=0),
                    metrics.expert_fraction,
                    metrics.mean_router_prob,
                )
            )
            self._accumulate_layer_values(
                stage=stage,
                layer=layer,
                mean_names=mean_names,
                mean_values=mean_values,
                tokens_dropped=metrics.tokens_dropped,
                capacity_overflow=metrics.capacity_overflow,
                token_count=metrics.token_count,
                dtype=metrics.router_entropy.dtype,
            )

    def log_soft_routing_metrics(
        self,
        *,
        stage: Literal["train", "val", "test"],
        layer_metrics: dict[int, SoftRoutingMetrics],
    ) -> None:
        """Accumulate supplied soft diagnostics for epoch-end logging.

        Args:
            stage: Independent training, validation or test metric namespace.
            layer_metrics: Detached diagnostics keyed by original block index.
                Means are token-weighted and rejection counts are summed
                across steps, then logged by the stage's epoch-end hook.
        """
        for layer, metrics in layer_metrics.items():
            mean_names = routing_mean_names(
                stage=stage,
                layer=layer,
                routing_mode="soft_moe",
                num_experts=metrics.capacity_overflow.numel(),
            )
            mean_values = torch.stack(
                tensors=(
                    metrics.mean_active_experts,
                    metrics.k,
                    metrics.router_entropy,
                )
            )
            self._accumulate_layer_values(
                stage=stage,
                layer=layer,
                mean_names=mean_names,
                mean_values=mean_values,
                tokens_dropped=metrics.tokens_dropped,
                capacity_overflow=metrics.capacity_overflow,
                token_count=metrics.token_count,
                dtype=metrics.router_entropy.dtype,
            )

    def _accumulate_layer_values(
        self,
        *,
        stage: Literal["train", "val", "test"],
        layer: int,
        mean_names: tuple[str, ...],
        mean_values: Tensor,
        tokens_dropped: Tensor,
        capacity_overflow: Tensor,
        token_count: int,
        dtype: torch.dtype,
    ) -> None:
        # Lightning reductions require floating-point counts.
        weighted_means = mean_values.detach().to(dtype=dtype) * token_count
        dropped = tokens_dropped.detach().to(dtype=dtype)
        overflow = capacity_overflow.detach().to(dtype=dtype)
        stage_layers = self._routing_accumulators[stage]
        accumulator = stage_layers.get(layer)
        if accumulator is None:
            stage_layers[layer] = _LayerRoutingAccumulator(
                mean_names=mean_names,
                mean_sum=weighted_means,
                tokens_dropped=dropped,
                capacity_overflow=overflow,
                token_count=token_count,
            )
            return
        accumulator.mean_sum = accumulator.mean_sum + weighted_means
        accumulator.tokens_dropped = accumulator.tokens_dropped + dropped
        accumulator.capacity_overflow = (
            accumulator.capacity_overflow + overflow
        )
        accumulator.token_count += token_count

    def _flush_routing_metrics(
        self, *, stage: Literal["train", "val", "test"]
    ) -> None:
        stage_layers = self._routing_accumulators[stage]
        if not stage_layers:
            return
        try:
            for layer, accumulator in stage_layers.items():
                means = accumulator.mean_sum / accumulator.token_count
                for index, name in enumerate(accumulator.mean_names):
                    self.log(
                        name=name,
                        value=means[index],
                        on_step=False,
                        on_epoch=True,
                        reduce_fx="mean",
                        batch_size=accumulator.token_count,
                    )
                dropped_name, overflow_names = routing_count_names(
                    stage=stage,
                    layer=layer,
                    num_experts=accumulator.capacity_overflow.numel(),
                )
                self.log(
                    name=dropped_name,
                    value=accumulator.tokens_dropped,
                    on_step=False,
                    on_epoch=True,
                    reduce_fx="sum",
                    batch_size=accumulator.token_count,
                )
                for expert, name in enumerate(overflow_names):
                    self.log(
                        name=name,
                        value=accumulator.capacity_overflow[expert],
                        on_step=False,
                        on_epoch=True,
                        reduce_fx="sum",
                        batch_size=accumulator.token_count,
                    )
        finally:
            stage_layers.clear()

    @override
    def on_train_epoch_start(self) -> None:
        """Reset training routing accumulators at the start of an epoch."""
        self._routing_accumulators["train"].clear()

    @override
    def on_validation_epoch_start(self) -> None:
        """Reset validation routing accumulators at the start of an epoch."""
        self._routing_accumulators["val"].clear()

    @override
    def on_test_epoch_start(self) -> None:
        """Reset test routing accumulators at the start of an epoch."""
        self._routing_accumulators["test"].clear()

    @override
    def on_train_epoch_end(self) -> None:
        """Log accumulated training routing diagnostics for the epoch."""
        self._flush_routing_metrics(stage="train")

    @override
    def on_validation_epoch_end(self) -> None:
        """Log accumulated validation routing diagnostics for the epoch."""
        self._flush_routing_metrics(stage="val")

    @override
    def on_test_epoch_end(self) -> None:
        """Log accumulated test routing diagnostics for the epoch."""
        self._flush_routing_metrics(stage="test")

    def _step(
        self,
        *,
        batch: Sequence[Tensor],
        stage: Literal["train", "val", "test"],
        accuracy: MulticlassAccuracy,
    ) -> Float[Tensor, ""]:
        images, targets = batch
        auxiliary: Tensor | None = None
        if self.soft_alpha is not None:
            logits, soft_metrics = self.model.forward_with_soft_metrics(
                x=images, alpha=self.soft_alpha
            )
            self.log_soft_routing_metrics(
                stage=stage, layer_metrics=soft_metrics
            )
        elif any(
            isinstance(block, TransformerBlock)
            and isinstance(block.ffn, MoEFFN)
            for block in self.model.blocks
        ):
            logits, auxiliary, layer_metrics = self.model.forward_with_metrics(
                x=images
            )
            self._log_routing_metrics(stage=stage, layer_metrics=layer_metrics)
        else:
            logits = self(x=images)  # (B, N)
        classification = F.cross_entropy(
            input=logits,
            target=targets,
            reduction="mean",
            label_smoothing=self._label_smoothing if stage == "train" else 0.0,
        )  # scalar
        loss = classification
        if (
            stage == "train"
            and self._aux_loss_weight > 0.0
            and auxiliary is not None
        ):
            loss = classification + self._aux_loss_weight * auxiliary
            for name, value in (
                (TRAIN_CLASSIFICATION_LOSS, classification),
                (TRAIN_AUX_LOSS, auxiliary),
            ):
                self.log(
                    name=name,
                    value=value,
                    on_step=False,
                    on_epoch=True,
                    reduce_fx="mean",
                    batch_size=images.shape[0],
                )
        self.log(
            name=loss_name(stage=stage),
            value=loss,
            on_step=False,
            on_epoch=True,
            reduce_fx="mean",
            batch_size=images.shape[0],
        )
        accuracy.update(  # ty: ignore[missing-argument]
            preds=logits, target=targets
        )
        self.log(
            name=accuracy_name(stage=stage),
            value=accuracy,
            on_step=False,
            on_epoch=True,
        )
        return loss

    @override
    def training_step(
        self, batch: Sequence[Tensor], batch_idx: int
    ) -> Float[Tensor, ""]:
        """Return the training objective and log its epoch metrics.

        Args:
            batch: Images (B, C, IH, IW) and int64 class indices (B,), as a
                tuple or default-collated list.
            batch_idx: Lightning's zero-based batch index, unused here.

        Returns:
            Scalar batch-mean cross-entropy plus the weighted mean MoE loss
            when enabled, retaining the model's gradients. Dense models and
            zero auxiliary weight use classification cross-entropy only.

        Raises:
            ValueError: If images do not match the ViT's input dimensions or
                an auxiliary-loss input is empty.
            IndexError: If a target class index is outside the supported range.
            RuntimeError: If PyTorch rejects the tensor shapes or dtypes.
        """
        return self._step(
            batch=batch, stage="train", accuracy=self.train_accuracy
        )

    @override
    def validation_step(
        self, batch: Sequence[Tensor], batch_idx: int
    ) -> Float[Tensor, ""]:
        """Return classification loss and log validation epoch metrics.

        Args:
            batch: Images (B, C, IH, IW) and int64 class indices (B,), as a
                tuple or default-collated list.
            batch_idx: Lightning's zero-based batch index, unused here.

        Returns:
            Scalar batch-mean classification cross-entropy.

        Raises:
            ValueError: If images do not match the ViT's input dimensions.
            IndexError: If a target class index is outside the supported range.
            RuntimeError: If PyTorch rejects the tensor shapes or dtypes.
        """
        return self._step(batch=batch, stage="val", accuracy=self.val_accuracy)

    @override
    def test_step(
        self, batch: Sequence[Tensor], batch_idx: int
    ) -> Float[Tensor, ""]:
        """Return classification loss and log test epoch metrics.

        Args:
            batch: Images (B, C, IH, IW) and int64 class indices (B,), as a
                tuple or default-collated list.
            batch_idx: Lightning's zero-based batch index, unused here.

        Returns:
            Scalar batch-mean classification cross-entropy.

        Raises:
            ValueError: If images do not match the ViT's input dimensions.
            IndexError: If a target class index is outside the supported range.
            RuntimeError: If PyTorch rejects the tensor shapes or dtypes.
        """
        return self._step(
            batch=batch, stage="test", accuracy=self.test_accuracy
        )
