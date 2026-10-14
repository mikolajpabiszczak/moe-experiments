from typing import Final

import torch
from jaxtyping import Shaped
from torch import Tensor

# Ruff otherwise treats the shape string as a quoted Python ellipsis.
_ANY_SHAPE: Final[str] = "..."


def share_float_dtype_and_device(
    *,
    reference: Shaped[Tensor, _ANY_SHAPE],
    others: tuple[Shaped[Tensor, _ANY_SHAPE], ...],
) -> bool:
    """Check whether tensors share a supported floating dtype and device.

    Args:
        reference: Tensor of any shape; only float32 and float64 are supported.
        others: Tensors of any shapes whose dtype and device must match the
            reference. Shapes and tensor values are not checked.

    Returns:
        True if the reference uses float32 or float64 and every other tensor
        matches its dtype and device; False otherwise.
    """
    return reference.dtype in (torch.float32, torch.float64) and all(
        tensor.dtype == reference.dtype and tensor.device == reference.device
        for tensor in others
    )
