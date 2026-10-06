from collections.abc import Sequence
from typing import Literal, override

from jaxtyping import Float
from lightning.pytorch import LightningModule
from torch import Tensor
from torchmetrics.classification import MulticlassAccuracy

from moe_experiments.models.vit import ViT
from moe_experiments.training.loss import classification_loss


class ClassificationModule(LightningModule):
    """Run classification steps and sample-weighted epoch metrics for a ViT.

    Lightning computes and resets the logged, stage-specific accuracy objects
    at epoch boundaries. Loss uses batch-size-weighted tensor logging.

    Args:
        model: Explicitly constructed ViT returning raw classification logits.
            Optimizer construction is separate from this step.
    """

    def __init__(self, *, model: ViT) -> None:
        super().__init__()
        self.model = model
        # Class inference preserves valid one-class models.
        self.train_accuracy = MulticlassAccuracy(average="micro", top_k=1)
        self.val_accuracy = MulticlassAccuracy(average="micro", top_k=1)
        self.test_accuracy = MulticlassAccuracy(average="micro", top_k=1)

    @override
    def forward(self, x: Float[Tensor, "B C IH IW"]) -> Float[Tensor, "B N"]:
        """Return the wrapped model's raw classification logits.

        Args:
            x: Floating-point images shaped (B, C, IH, IW), with channels
                and spatial dimensions matching the wrapped ViT.

        Returns:
            Raw logits shaped (B, N), where N is the model's class count.

        Raises:
            ValueError: If channels or spatial dimensions do not match the ViT.
        """
        return self.model(x=x)

    def _step(
        self,
        *,
        batch: Sequence[Tensor],
        stage: Literal["train", "val", "test"],
        accuracy: MulticlassAccuracy,
    ) -> Float[Tensor, ""]:
        images, targets = batch
        logits = self(x=images)  # (B, N)
        loss = classification_loss(logits=logits, targets=targets)
        self.log(
            name=f"{stage}_loss",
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
            name=f"{stage}_accuracy",
            value=accuracy,
            on_step=False,
            on_epoch=True,
        )
        return loss

    @override
    def training_step(
        self, batch: Sequence[Tensor], batch_idx: int
    ) -> Float[Tensor, ""]:
        """Return differentiable classification loss and log training metrics.

        Args:
            batch: Images (B, C, IH, IW) and int64 class indices (B,), as a
                tuple or default-collated list.
            batch_idx: Lightning's zero-based batch index, unused here.

        Returns:
            Scalar batch-mean cross-entropy retaining the model's gradients.

        Raises:
            ValueError: If images do not match the ViT's input dimensions.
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
