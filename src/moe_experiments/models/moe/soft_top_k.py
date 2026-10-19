from typing import override

import torch
from jaxtyping import Float
from torch import Tensor
from torch.autograd import Function
from torch.autograd.function import (
    BackwardCFunction,
    FunctionCtx,
    once_differentiable,
)

from moe_experiments.models.moe.tensor_validation import (
    share_float_dtype_and_device,
)


class SoftTopK(Function):
    """Compute continuous LapSum gates with an analytical first-order backward.

    Use soft_top_k for the validated, keyword-only public interface.
    """

    @staticmethod
    @override
    def forward(
        ctx: FunctionCtx, logits: Tensor, k: Tensor, alpha: Tensor
    ) -> Tensor:
        """Solve each row's LapSum threshold and return gates.

        Args:
            ctx: Autograd context for saved derivative tensors.
            logits: Validated logits shaped (T, E).
            k: Shared scalar selection budget.
            alpha: Shared positive scalar Laplace scale.

        Returns:
            Continuous gates shaped (T, E), in original expert order.
        """
        # Centering avoids cancellation from a common large logit offset.
        scaled = (logits - logits.max(dim=-1, keepdim=True).values) / alpha
        scores = scaled.sort(dim=-1).values
        prefix = torch.logcumsumexp(input=scores, dim=-1) - scores
        suffix = (
            torch.logcumsumexp(input=-scores.flip(dims=(-1,)), dim=-1).flip(
                dims=(-1,)
            )
            + scores
        )
        experts = logits.shape[-1]
        positions = torch.arange(
            end=experts, device=logits.device, dtype=logits.dtype
        )
        # Twice the sum of F(b-r) at each sorted logit.
        knots = suffix.exp() - prefix.exp() + 2 * positions + 1
        target = experts - k
        interval = torch.searchsorted(
            sorted_sequence=knots.contiguous(),
            input=(2 * target).expand(size=(logits.shape[0], 1)).contiguous(),
        )  # (T, 1)
        lower = (interval - 1).clamp(min=0, max=experts - 1)
        upper = interval.clamp(min=0, max=experts - 1)
        s = scores.gather(dim=-1, index=lower)  # (T, 1)
        t = scores.gather(dim=-1, index=upper)  # (T, 1)
        log_a = torch.where(
            condition=interval < experts,
            input=suffix.gather(dim=-1, index=upper),
            other=-torch.inf,
        )
        log_b = torch.where(
            condition=interval > 0,
            input=prefix.gather(dim=-1, index=lower),
            other=-torch.inf,
        )
        residual = target - interval
        log_abs = residual.abs().log()
        # Log-space quadratic solving remains finite in saturated gaps.
        log_root = torch.logaddexp(
            input=log_abs,
            other=0.5
            * torch.logaddexp(input=2 * log_abs, other=log_a + log_b + s - t),
        )
        shift = torch.where(
            condition=residual > 0,
            input=t + log_root - log_a,
            other=s - log_root + log_b,
        )
        z = scaled - shift  # (T, E), original expert order
        tail = 0.5 * (-z.abs()).exp()
        gates = torch.where(condition=z > 0, input=1 - tail, other=tail)
        density = tail / alpha
        # Normalized densities stay defined even when all tails underflow.
        weights = (-z.abs()).softmax(dim=-1)
        ctx.save_for_backward(z, density, weights)
        return gates

    @staticmethod
    @override
    @once_differentiable
    def backward(
        ctx: BackwardCFunction, grad_output: Tensor
    ) -> tuple[Tensor, Tensor, Tensor]:
        """Return first-order derivatives for logits, budget and scale.

        Args:
            ctx: Context containing immutable saved derivative tensors.
            grad_output: Upstream gate derivatives shaped (T, E).

        Returns:
            Logit derivatives (T, E) and scalar budget/scale derivatives.
        """
        z, density, weights = iter(ctx.saved_tensors)
        mean_gradient = (weights * grad_output).sum(dim=-1, keepdim=True)
        # Implicit threshold differentiation removes the row's weighted mean.
        grad_logits = density * (grad_output - mean_gradient)
        grad_k = mean_gradient.sum()
        grad_alpha = -(grad_logits * z).sum()
        return grad_logits, grad_k, grad_alpha


def soft_top_k(
    *,
    logits: Float[Tensor, "T E"],
    k: Float[Tensor, ""],
    alpha: Float[Tensor, ""],
) -> Float[Tensor, "T E"]:
    """Return continuous largest-logit gates with row mass k.

    Args:
        logits: Finite, nonempty float32/float64 logits shaped (T, E).
        k: Scalar tensor budget in (0, E), shared across token rows.
        alpha: Positive scalar tensor temperature; smaller means sharper.
            Both scalars must match the logits' dtype and device.

    Returns:
        Gates shaped (T, E), preserving dtype, device and expert order.
        First-order gradients cover all inputs; higher-order derivatives
        are unsupported. No hard truncation or renormalization is applied.

    Raises:
        ValueError: If input shapes, dtypes, devices or values are invalid.
    """
    if logits.ndim != 2 or 0 in logits.shape or k.ndim != 0 or alpha.ndim != 0:
        raise ValueError("Expected nonempty (T, E) logits and scalar k/alpha")
    if not share_float_dtype_and_device(reference=logits, others=(k, alpha)):
        raise ValueError("Inputs must share float32/float64 dtype and device")
    # Combine finiteness and range checks into one device-to-host scalar read.
    if not (
        torch.isfinite(input=logits).all()
        & (k > 0)
        & (k < logits.shape[-1])
        & torch.isfinite(input=alpha)
        & (alpha > 0)
    ).item():
        raise ValueError("Require finite inputs with 0 < k < E and alpha > 0")
    return SoftTopK.apply(logits, k, alpha)
