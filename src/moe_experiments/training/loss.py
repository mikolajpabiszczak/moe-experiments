from typing import Final

from jaxtyping import Float, Int
from torch import Tensor
from torch.nn import functional as F

_TARGET_SHAPE: Final[str] = "B"


def classification_loss(
    *,
    logits: Float[Tensor, "B N"],
    targets: Int[Tensor, _TARGET_SHAPE],
    label_smoothing: float,
) -> Float[Tensor, ""]:
    """Compute mean cross-entropy from raw classification logits.

    Args:
        logits: Floating-point raw logits shaped (B, N), where B is the
            nonempty batch size and N is the number of classes.
        targets: Integer class indices shaped (B,), with values in [0, N).
            Use int64 tensors as required by PyTorch cross-entropy.
        label_smoothing: Validated finite uniform-mixture weight in [0, 1].
            Zero preserves ordinary cross-entropy.

    Returns:
        Scalar batch-mean cross-entropy, preserving gradients through logits.

    Raises:
        IndexError: If a target class index is outside the supported range.
        RuntimeError: If PyTorch rejects the tensor shapes or dtypes.
    """
    return F.cross_entropy(
        input=logits,
        target=targets,
        reduction="mean",
        label_smoothing=label_smoothing,
    )
