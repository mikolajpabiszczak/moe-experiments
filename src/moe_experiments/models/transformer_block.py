from typing import override

from jaxtyping import Float
from torch import Tensor, nn

from moe_experiments.metrics.routing import RoutingMetrics, SoftRoutingMetrics
from moe_experiments.models.attention import MultiHeadSelfAttention
from moe_experiments.models.moe.ffn import MoEFFN


class TransformerBlock(nn.Module):
    """Apply pre-norm attention and an injected FFN with residual connections.

    Args:
        d_model: Positive embedding width from validated configuration,
            divisible by num_heads.
        num_heads: Positive attention head count from validated configuration.
        dropout: Attention-output dropout probability in [0, 1] from
            validated configuration. Does not set the supplied FFN's dropout.
        attention_dropout: Attention-probability dropout in [0, 1] from
            validated configuration.
        ffn: Token-to-token module accepting x as a keyword argument and
            returning a tensor of the same (B, L, D) shape. The module owns
            its dropout and is registered as a child of this block.
    """

    def __init__(
        self,
        *,
        d_model: int,
        num_heads: int,
        dropout: float,
        attention_dropout: float,
        ffn: nn.Module,
    ) -> None:
        super().__init__()
        self.d_model = d_model
        self.norm1 = nn.LayerNorm(normalized_shape=d_model)
        self.attention = MultiHeadSelfAttention(
            d_model=d_model,
            num_heads=num_heads,
            dropout=dropout,
            attention_dropout=attention_dropout,
        )
        self.norm2 = nn.LayerNorm(normalized_shape=d_model)
        self.ffn = ffn

    @override
    def forward(self, x: Float[Tensor, "B L D"]) -> Float[Tensor, "B L D"]:
        """Return tokens after the two pre-norm residual updates.

        Args:
            x: Floating-point tokens shaped (B, L, D), where B is batch size,
                L is token count and D equals the configured d_model.

        Returns:
            Tokens shaped (B, L, D), after attention and FFN residual updates,
            without a final normalization.

        Raises:
            ValueError: If the input embedding width differs from d_model.
        """
        output, _, _ = self._forward(
            x=x, with_aux_loss=False, with_metrics=False
        )
        return output

    def forward_with_aux_loss(
        self, x: Float[Tensor, "B L D"]
    ) -> tuple[Float[Tensor, "B L D"], Float[Tensor, ""] | None]:
        """Return residual-updated tokens and the FFN's auxiliary loss.

        Args:
            x: Tokens shaped (B, L, D), with D=d_model.

        Returns:
            Tokens shaped (B, L, D) and the unweighted scalar balancing loss
            for a MoE FFN, or None for a dense FFN.

        Raises:
            ValueError: If embedding width differs from d_model or a MoE
                input is empty.
            RuntimeError: If PyTorch rejects routing dtypes or devices.
        """
        output, auxiliary, _ = self._forward(
            x=x, with_aux_loss=True, with_metrics=False
        )
        return output, auxiliary

    def forward_with_metrics(
        self, x: Float[Tensor, "B L D"]
    ) -> tuple[
        Float[Tensor, "B L D"], Float[Tensor, ""] | None, RoutingMetrics | None
    ]:
        """Return residual-updated tokens, auxiliary loss and FFN metrics.

        Args:
            x: Tokens shaped (B, L, D), with D=d_model.

        Returns:
            Tokens shaped (B, L, D), the differentiable unweighted scalar
            balancing loss and detached routing metrics. Both latter values
            are None for dense FFNs.

        Raises:
            ValueError: If embedding width differs from d_model or a MoE
                input is empty.
            RuntimeError: If PyTorch rejects routing dtypes or devices.
        """
        return self._forward(x=x, with_aux_loss=True, with_metrics=True)

    def _forward(
        self,
        *,
        x: Float[Tensor, "B L D"],
        with_aux_loss: bool,
        with_metrics: bool,
    ) -> tuple[
        Float[Tensor, "B L D"], Float[Tensor, ""] | None, RoutingMetrics | None
    ]:
        if x.shape[-1] != self.d_model:
            raise ValueError(
                f"Expected embedding width {self.d_model}, got {x.shape[-1]}"
            )

        x = self._attention_residual(x=x)
        normalized = self.norm2(input=x)
        if with_metrics and isinstance(self.ffn, MoEFFN):
            transformed, auxiliary, metrics = self.ffn.forward_with_metrics(
                x=normalized
            )
            return x + transformed, auxiliary, metrics
        if with_aux_loss and isinstance(self.ffn, MoEFFN):
            transformed, auxiliary = self.ffn.forward_with_aux_loss(
                x=normalized
            )
            return x + transformed, auxiliary, None
        return x + self.ffn(x=normalized), None, None

    def forward_with_soft_routing(
        self,
        x: Float[Tensor, "B L D"],
        *,
        k: Float[Tensor, ""],
        alpha: Float[Tensor, ""],
    ) -> Float[Tensor, "B L D"]:
        """Apply pre-norm residual updates with explicit soft routing.

        Args:
            x: Tokens shaped (B, L, D).
            k: Scalar layer budget matching token dtype and device.
            alpha: Positive scalar temperature matching token dtype/device.

        Returns:
            Residual-updated tokens shaped (B, L, D).

        Raises:
            ValueError: If width is wrong, the FFN is not soft, or routing
                inputs violate the FFN tensor contract.
        """
        output, _ = self._forward_soft(
            x=x, k=k, alpha=alpha, with_metrics=False
        )
        return output

    def forward_with_soft_metrics(
        self,
        x: Float[Tensor, "B L D"],
        *,
        k: Float[Tensor, ""],
        alpha: Float[Tensor, ""],
    ) -> tuple[Float[Tensor, "B L D"], SoftRoutingMetrics]:
        """Return soft residual updates and detached FFN diagnostics.

        Args:
            x: Tokens shaped (B, L, D).
            k: Scalar layer budget matching token dtype/device.
            alpha: Positive scalar temperature matching token dtype/device.

        Returns:
            Residual-updated tokens shaped (B, L, D) and soft routing metrics.

        Raises:
            ValueError: If width, FFN kind or routing inputs are invalid.
        """
        output, metrics = self._forward_soft(
            x=x, k=k, alpha=alpha, with_metrics=True
        )
        assert metrics is not None
        return output, metrics

    def _forward_soft(
        self,
        *,
        x: Float[Tensor, "B L D"],
        k: Float[Tensor, ""],
        alpha: Float[Tensor, ""],
        with_metrics: bool,
        host_budget: float | None = None,
    ) -> tuple[Float[Tensor, "B L D"], SoftRoutingMetrics | None]:
        if x.shape[-1] != self.d_model or not isinstance(self.ffn, MoEFFN):
            raise ValueError("Soft routing requires matching MoE tokens")
        x = self._attention_residual(x=x)
        normalized = self.norm2(input=x)
        if host_budget is not None:
            transformed, metrics = self.ffn._forward_soft(
                x=normalized,
                k=k,
                alpha=alpha,
                with_metrics=with_metrics,
                host_budget=host_budget,
            )
            return x + transformed, metrics
        if with_metrics:
            transformed, metrics = self.ffn.forward_with_soft_metrics(
                x=normalized, k=k, alpha=alpha
            )
            return x + transformed, metrics
        return x + self.ffn.forward_with_soft_routing(
            x=normalized, k=k, alpha=alpha
        ), None

    def _attention_residual(
        self, *, x: Float[Tensor, "B L D"]
    ) -> Float[Tensor, "B L D"]:
        return x + self.attention(x=self.norm1(input=x))
