from typing import override

from jaxtyping import Float
from torch import Tensor, nn
from torch.nn import functional as F


class MultiHeadSelfAttention(nn.Module):
    """Mix tokens with noncausal attention and configurable dropout.

    Args:
        d_model: Positive embedding width from validated configuration,
            divisible by num_heads.
        num_heads: Positive head count from validated configuration. Each
            head has width d_model / num_heads.
        dropout: Attention-output dropout probability in [0, 1] from
            validated configuration, applied during training.
        attention_dropout: Attention-probability dropout in [0, 1] from
            validated configuration, applied during training.
    """

    def __init__(
        self,
        *,
        d_model: int,
        num_heads: int,
        dropout: float,
        attention_dropout: float,
    ) -> None:
        super().__init__()
        self.d_model = d_model
        self.num_heads = num_heads
        self.head_dim = d_model // num_heads
        self.attention_dropout = attention_dropout
        self.qkv = nn.Linear(
            in_features=d_model,
            out_features=3 * d_model,
            bias=True,
        )
        self.proj = nn.Linear(
            in_features=d_model, out_features=d_model, bias=True
        )
        self.output_dropout = nn.Dropout(p=dropout)

    @override
    def forward(self, x: Float[Tensor, "B L D"]) -> Float[Tensor, "B L D"]:
        """Return attended tokens with the same shape as the input.

        Args:
            x: Floating-point tokens shaped (B, L, D), where B is batch size,
                L is token count and D equals the configured d_model.

        Returns:
            Attended tokens shaped (B, L, D), after output projection and
            dropout, without a residual connection or normalization.

        Raises:
            ValueError: If the input embedding width differs from d_model.
        """
        if x.shape[-1] != self.d_model:
            raise ValueError(
                f"Expected embedding width {self.d_model}, got {x.shape[-1]}"
            )

        batch_size, num_tokens, _ = x.shape
        qkv = self.qkv(input=x)  # (B, L, 3 * D)
        qkv = qkv.reshape(
            shape=(batch_size, num_tokens, 3, self.num_heads, self.head_dim)
        )  # (B, L, 3, H, Dh)
        q, k, v = qkv.permute(dims=(2, 0, 3, 1, 4)).unbind(
            dim=0
        )  # each (B, H, L, Dh)
        attended = F.scaled_dot_product_attention(
            query=q,
            key=k,
            value=v,
            # SDPA applies dropout even in eval unless explicitly disabled.
            dropout_p=self.attention_dropout if self.training else 0.0,
            is_causal=False,
        )
        attended = attended.transpose(dim0=1, dim1=2).reshape(
            shape=(batch_size, num_tokens, self.d_model)
        )  # (B, L, D)
        return self.output_dropout(input=self.proj(input=attended))
