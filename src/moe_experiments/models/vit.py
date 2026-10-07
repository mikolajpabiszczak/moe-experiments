from typing import override

import torch
from jaxtyping import Float
from torch import Tensor, nn

from moe_experiments.metrics.routing import RoutingMetrics
from moe_experiments.models.embedding import ViTEmbedding
from moe_experiments.models.ffn import DenseFFN
from moe_experiments.models.moe import MoEFFN
from moe_experiments.models.transformer_block import TransformerBlock


class ViT(nn.Module):
    """Classify fixed-size images with a locally assembled dense or MoE ViT.

    Args:
        image_size: Positive square image side length from validated
            configuration, divisible by patch_size.
        patch_size: Positive square patch side length from validated
            configuration.
        in_channels: Positive image channel count from validated configuration.
        num_classes: Positive number of output classes from validated
            configuration.
        d_model: Positive embedding width from validated configuration,
            divisible by num_heads.
        num_layers: Positive number of independently constructed Transformer
            blocks from validated configuration.
        num_heads: Positive attention head count from validated configuration.
        ffn_hidden_dim: Positive dense FFN hidden width from validated
            configuration.
        dropout: Probability in [0, 1] from validated configuration for
            embedding, attention-output and FFN dropout during training.
        attention_dropout: Attention-probability dropout in [0, 1] from
            validated configuration.
        cls_init_std: Positive finite standard deviation from validated
            configuration for mean-zero normal CLS initialization.
        num_experts: Positive expert count from validated configuration.
            None selects dense FFNs when the other MoE settings are also None.
        expert_hidden_dim: Positive expert hidden width from validated
            configuration. Required with num_experts; replaces ffn_hidden_dim
            for MoE experts, not the dense-reference width.
        capacity_factor: Positive finite expert-capacity multiplier from
            validated configuration. Required with num_experts and applied
            in both training and evaluation.
        top_k: Expert selection count in [1, num_experts] from validated
            configuration; used only for MoE FFNs.

    Raises:
        ValueError: If only some of the three MoE settings are supplied.
    """

    def __init__(
        self,
        *,
        image_size: int,
        patch_size: int,
        in_channels: int,
        num_classes: int,
        d_model: int,
        num_layers: int,
        num_heads: int,
        ffn_hidden_dim: int,
        dropout: float,
        attention_dropout: float,
        cls_init_std: float,
        num_experts: int | None = None,
        expert_hidden_dim: int | None = None,
        capacity_factor: float | None = None,
        top_k: int = 1,
    ) -> None:
        super().__init__()
        if (
            num_experts is None
            or expert_hidden_dim is None
            or capacity_factor is None
        ) and (
            num_experts is not None
            or expert_hidden_dim is not None
            or capacity_factor is not None
        ):
            raise ValueError(
                "Supply num_experts, expert_hidden_dim and capacity_factor "
                "together, or leave all three as None for dense FFNs"
            )
        self.embedding = ViTEmbedding(
            image_size=image_size,
            patch_size=patch_size,
            in_channels=in_channels,
            d_model=d_model,
            dropout=dropout,
            cls_init_std=cls_init_std,
        )
        self.blocks = nn.ModuleList(
            modules=[
                TransformerBlock(
                    d_model=d_model,
                    num_heads=num_heads,
                    dropout=dropout,
                    attention_dropout=attention_dropout,
                    ffn=(
                        MoEFFN(
                            d_model=d_model,
                            num_experts=num_experts,
                            expert_hidden_dim=expert_hidden_dim,
                            dropout=dropout,
                            capacity_factor=capacity_factor,
                            top_k=top_k,
                        )
                        if num_experts is not None
                        and expert_hidden_dim is not None
                        and capacity_factor is not None
                        else DenseFFN(
                            d_model=d_model,
                            ffn_hidden_dim=ffn_hidden_dim,
                            dropout=dropout,
                        )
                    ),
                )
                for _ in range(num_layers)
            ]
        )
        self.norm = nn.LayerNorm(normalized_shape=d_model)
        self.head = nn.Linear(
            in_features=d_model, out_features=num_classes, bias=True
        )

    @override
    def forward(self, x: Float[Tensor, "B C IH IW"]) -> Float[Tensor, "B N"]:
        """Return classification logits from the normalized CLS token.

        Args:
            x: Floating-point images shaped (B, C, IH, IW), where B is batch
                size and the channel count and spatial dimensions match the
                constructor's fixed image settings.

        Returns:
            Raw logits shaped (B, N), where N equals num_classes. No softmax
            is applied.

        Raises:
            ValueError: If input channels or spatial dimensions do not match
                the configured embedding input.
        """
        logits, _, _ = self._forward(
            x=x, with_aux_loss=False, with_metrics=False
        )
        return logits

    def forward_with_aux_loss(
        self, x: Float[Tensor, "B C IH IW"]
    ) -> tuple[Float[Tensor, "B N"], Float[Tensor, ""] | None]:
        """Return classification logits and mean MoE load-balancing loss.

        Args:
            x: Images shaped (B, C, IH, IW), matching the configured input.

        Returns:
            Raw logits shaped (B, N) and the unweighted scalar mean of
            MoE-layer balancing losses, or None for a dense model.
            No auxiliary loss is detached, cached or added to logits.

        Raises:
            ValueError: If channels or spatial dimensions do not match the
                configured input, or a MoE input is empty.
            RuntimeError: If PyTorch rejects routing dtypes or devices.
        """
        logits, auxiliary, _ = self._forward(
            x=x, with_aux_loss=True, with_metrics=False
        )
        return logits, auxiliary

    def forward_with_metrics(
        self, x: Float[Tensor, "B C IH IW"]
    ) -> tuple[
        Float[Tensor, "B N"],
        Float[Tensor, ""] | None,
        dict[int, RoutingMetrics],
    ]:
        """Return logits, mean auxiliary loss and per-MoE-block metrics.

        Args:
            x: Images shaped (B, C, IH, IW), matching the configured input.

        Returns:
            Raw logits shaped (B, N), the differentiable unweighted mean
            auxiliary loss and detached metrics keyed by zero-based block
            index. Dense models return None for the loss and an empty mapping.
            Routing and backbone execution happen once, without cached state.

        Raises:
            ValueError: If channels or spatial dimensions do not match the
                configured input, or a MoE input is empty.
            RuntimeError: If PyTorch rejects routing dtypes or devices.
        """
        return self._forward(x=x, with_aux_loss=True, with_metrics=True)

    def _forward(
        self,
        *,
        x: Float[Tensor, "B C IH IW"],
        with_aux_loss: bool,
        with_metrics: bool,
    ) -> tuple[
        Float[Tensor, "B N"],
        Float[Tensor, ""] | None,
        dict[int, RoutingMetrics],
    ]:
        tokens = self.embedding(x=x)  # (B, L, D)
        layer_losses: list[Tensor] = []
        layer_metrics: dict[int, RoutingMetrics] = {}
        for index, block in enumerate(self.blocks):
            if with_metrics:
                assert isinstance(block, TransformerBlock)
                tokens, auxiliary, metrics = block.forward_with_metrics(
                    x=tokens
                )
                if auxiliary is not None:
                    layer_losses.append(auxiliary)
                if metrics is not None:
                    layer_metrics[index] = metrics
            elif with_aux_loss:
                assert isinstance(block, TransformerBlock)
                tokens, auxiliary = block.forward_with_aux_loss(x=tokens)
                if auxiliary is not None:
                    layer_losses.append(auxiliary)
            else:
                tokens = block(x=tokens)
        tokens = self.norm(input=tokens)
        cls = tokens[:, 0, :]  # (B, D)
        logits = self.head(input=cls)  # (B, N)
        auxiliary = (
            torch.stack(tensors=layer_losses).mean() if layer_losses else None
        )
        return logits, auxiliary, layer_metrics
