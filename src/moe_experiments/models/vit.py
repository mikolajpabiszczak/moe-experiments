from typing import override

from jaxtyping import Float
from torch import Tensor, nn

from moe_experiments.models.embedding import ViTEmbedding
from moe_experiments.models.ffn import DenseFFN
from moe_experiments.models.transformer_block import TransformerBlock


class ViT(nn.Module):
    """Classify fixed-size images with a locally assembled dense ViT.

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
    ) -> None:
        super().__init__()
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
                    ffn=DenseFFN(
                        d_model=d_model,
                        ffn_hidden_dim=ffn_hidden_dim,
                        dropout=dropout,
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
        tokens = self.embedding(x=x)  # (B, L, D)
        for block in self.blocks:
            tokens = block(x=tokens)
        tokens = self.norm(input=tokens)
        cls = tokens[:, 0, :]  # (B, D)
        return self.head(input=cls)  # (B, N)
