from typing import override

import torch
from jaxtyping import Float
from torch import Tensor, nn


class PatchEmbedding(nn.Module):
    """Project non-overlapping image patches into row-major token embeddings.

    Args:
        image_size: Positive square image side length from validated
            configuration, divisible by patch_size.
        patch_size: Positive square patch side length from validated
            configuration.
        in_channels: Positive image channel count from validated configuration.
        d_model: Positive token embedding width from validated configuration.
    """

    def __init__(
        self,
        *,
        image_size: int,
        patch_size: int,
        in_channels: int,
        d_model: int,
    ) -> None:
        super().__init__()
        self.image_size = image_size
        self.patch_size = patch_size
        self.in_channels = in_channels
        self.proj = nn.Conv2d(
            in_channels=in_channels,
            out_channels=d_model,
            kernel_size=patch_size,
            stride=patch_size,
            bias=True,
        )

    @override
    def forward(self, x: Float[Tensor, "B C IH IW"]) -> Float[Tensor, "B P D"]:
        """Return projected patches ordered left to right, then top to bottom.

        Args:
            x: Floating-point images shaped (B, C, IH, IW), where B is batch
                size, C equals in_channels and IH and IW equal image_size.

        Returns:
            Patch tokens shaped (B, P, D), where
            P = (image_size / patch_size)^2 and D equals d_model.

        Raises:
            ValueError: If channels or spatial dimensions differ from the
                configured input dimensions.
        """
        if x.shape[1] != self.in_channels:
            raise ValueError(
                f"Expected channels {self.in_channels}, got {x.shape[1]}"
            )
        if x.shape[2:] != (self.image_size, self.image_size):
            raise ValueError(
                f"Expected spatial size "
                f"({self.image_size}, {self.image_size}), "
                f"got {tuple(x.shape[2:])}"
            )

        # Convolution preserves the row-major patch grid.
        patches = self.proj(input=x)  # (B, D, IH/patch_size, IW/patch_size)
        patches = patches.flatten(start_dim=2)  # (B, D, P), row-major grid
        return patches.transpose(dim0=1, dim1=2)  # (B, P, D)


class ViTEmbedding(nn.Module):
    """Assemble image patches, a learnable CLS token and positional embeddings.

    Args:
        image_size: Positive square image side length from validated
            configuration, divisible by patch_size.
        patch_size: Positive square patch side length from validated
            configuration.
        in_channels: Positive image channel count from validated configuration.
        d_model: Positive token embedding width from validated configuration.
        dropout: Probability in [0, 1] from validated configuration, applied
            after positional addition during training.
        cls_init_std: Positive finite standard deviation from validated
            configuration for mean-zero normal CLS initialization.
    """

    def __init__(
        self,
        *,
        image_size: int,
        patch_size: int,
        in_channels: int,
        d_model: int,
        dropout: float,
        cls_init_std: float,
    ) -> None:
        super().__init__()
        self.patch_embedding = PatchEmbedding(
            image_size=image_size,
            patch_size=patch_size,
            in_channels=in_channels,
            d_model=d_model,
        )
        num_patches = (image_size // patch_size) ** 2
        self.cls_token = nn.Parameter(data=torch.empty(size=(1, 1, d_model)))
        nn.init.normal_(tensor=self.cls_token, mean=0.0, std=cls_init_std)
        self.position_embedding = nn.Parameter(
            data=torch.zeros(size=(1, num_patches + 1, d_model))
        )
        self.dropout = nn.Dropout(p=dropout)

    @override
    def forward(self, x: Float[Tensor, "B C IH IW"]) -> Float[Tensor, "B L D"]:
        """Return CLS-first image tokens with positions added.

        Args:
            x: Floating-point images shaped (B, C, IH, IW), with the channel
                count and fixed square size supplied to the constructor.

        Returns:
            Tokens shaped (B, L, D), where
            L = (image_size / patch_size)^2 + 1 and D equals d_model.
            The first token is CLS; remaining tokens are row-major patches.
            All tokens include positional addition and configured dropout.

        Raises:
            ValueError: If channels or spatial dimensions differ from the
                configured input dimensions.
        """
        patches = self.patch_embedding(x=x)  # (B, P, D)
        cls = self.cls_token.expand(
            size=(x.shape[0], 1, patches.shape[-1])
        )  # (B, 1, D); expansion shares the learnable token across images
        tokens = torch.cat(tensors=(cls, patches), dim=1)  # (B, L, D)
        return self.dropout(input=tokens + self.position_embedding)
