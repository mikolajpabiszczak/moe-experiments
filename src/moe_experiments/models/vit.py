import math
from typing import Final, override

import torch
from jaxtyping import Float
from torch import Tensor, nn

from moe_experiments.metrics.routing import RoutingMetrics, SoftRoutingMetrics
from moe_experiments.models.embedding import ViTEmbedding
from moe_experiments.models.ffn import DenseFFN
from moe_experiments.models.moe.ffn import MoEFFN
from moe_experiments.models.moe.router import SoftTopKRouter
from moe_experiments.models.transformer_block import TransformerBlock

_LAYER_SHAPE: Final[str] = "M"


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
        k_target: Continuous soft budget, or None for legacy routing.
        learn_k: Whether soft layers learn a conserved allocation.
        tau: Required threshold coefficient for soft routing.
        hard_threshold_coeff: Required cap coefficient for soft routing.

    Raises:
        ValueError: If MoE/soft settings are incomplete or budgets invalid.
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
        k_target: float | None = None,
        learn_k: bool = False,
        tau: float | None = None,
        hard_threshold_coeff: float | None = None,
    ) -> None:
        super().__init__()
        self._validate_moe_settings(
            num_experts=num_experts,
            expert_hidden_dim=expert_hidden_dim,
            capacity_factor=capacity_factor,
        )
        self._validate_soft_settings(
            num_experts=num_experts,
            num_layers=num_layers,
            k_target=k_target,
            learn_k=learn_k,
            tau=tau,
            hard_threshold_coeff=hard_threshold_coeff,
        )
        self.k_target = k_target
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
                    ffn=self._make_ffn(
                        d_model=d_model,
                        ffn_hidden_dim=ffn_hidden_dim,
                        dropout=dropout,
                        num_experts=num_experts,
                        expert_hidden_dim=expert_hidden_dim,
                        capacity_factor=capacity_factor,
                        top_k=top_k,
                        k_target=k_target,
                        learn_k=learn_k,
                        tau=tau,
                        hard_threshold_coeff=hard_threshold_coeff,
                    ),
                )
                for _ in range(num_layers)
            ]
        )
        self.norm = nn.LayerNorm(normalized_shape=d_model)
        self.head = nn.Linear(
            in_features=d_model, out_features=num_classes, bias=True
        )

    @staticmethod
    def _validate_moe_settings(
        *,
        num_experts: int | None,
        expert_hidden_dim: int | None,
        capacity_factor: float | None,
    ) -> None:
        """Require all MoE constructor settings together or all absent.

        Raises:
            ValueError: If only some MoE settings are supplied.
        """
        provided = (
            num_experts is not None,
            expert_hidden_dim is not None,
            capacity_factor is not None,
        )
        if any(provided) and not all(provided):
            raise ValueError(
                "Supply num_experts, expert_hidden_dim and capacity_factor "
                "together, or leave all three as None for dense FFNs"
            )

    @staticmethod
    def _validate_soft_settings(
        *,
        num_experts: int | None,
        num_layers: int,
        k_target: float | None,
        learn_k: bool,
        tau: float | None,
        hard_threshold_coeff: float | None,
    ) -> None:
        """Require complete soft settings and a feasible expert budget.

        Raises:
            ValueError: If soft settings are incomplete or budgets invalid.
        """
        if k_target is None:
            if learn_k or tau is not None or hard_threshold_coeff is not None:
                raise ValueError("Soft settings require k_target")
            return
        if num_experts is None or tau is None or hard_threshold_coeff is None:
            raise ValueError("Incomplete soft settings or invalid budget")
        if not math.isfinite(k_target) or not 0 < k_target < num_experts:
            raise ValueError("Incomplete soft settings or invalid budget")
        if learn_k and not 1 <= k_target < 1 + (num_experts - 1) / num_layers:
            raise ValueError("Incomplete soft settings or invalid budget")

    @classmethod
    def _make_ffn(
        cls,
        *,
        d_model: int,
        ffn_hidden_dim: int,
        dropout: float,
        num_experts: int | None,
        expert_hidden_dim: int | None,
        capacity_factor: float | None,
        top_k: int,
        k_target: float | None,
        learn_k: bool,
        tau: float | None,
        hard_threshold_coeff: float | None,
    ) -> DenseFFN | MoEFFN:
        """Build one block's FFN from the validated constructor settings.

        Returns:
            A fresh dense or MoE FFN.
        """
        if (
            num_experts is None
            or expert_hidden_dim is None
            or capacity_factor is None
        ):
            return DenseFFN(
                d_model=d_model,
                ffn_hidden_dim=ffn_hidden_dim,
                dropout=dropout,
            )
        return MoEFFN(
            d_model=d_model,
            num_experts=num_experts,
            expert_hidden_dim=expert_hidden_dim,
            dropout=dropout,
            capacity_factor=capacity_factor,
            top_k=top_k,
            soft_router=cls._make_soft_router(
                d_model=d_model,
                num_experts=num_experts,
                k_target=k_target,
                learn_k=learn_k,
                tau=tau,
                hard_threshold_coeff=hard_threshold_coeff,
            ),
        )

    @staticmethod
    def _make_soft_router(
        *,
        d_model: int,
        num_experts: int,
        k_target: float | None,
        learn_k: bool,
        tau: float | None,
        hard_threshold_coeff: float | None,
    ) -> SoftTopKRouter | None:
        """Build the optional soft router from validated constructor settings.

        Returns:
            A fresh soft router, or None for discrete routing.
        """
        if k_target is None or tau is None or hard_threshold_coeff is None:
            return None
        return SoftTopKRouter(
            d_model=d_model,
            num_experts=num_experts,
            tau=tau,
            hard_threshold_coeff=hard_threshold_coeff,
            learn_k=learn_k,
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
        if self.k_target is not None:
            raise ValueError("Use forward_with_soft_routing for a soft ViT")
        tokens = self.embedding(x=x)  # (B, L, D)
        layer_losses: list[Tensor] = []
        layer_metrics: dict[int, RoutingMetrics] = {}
        for index, block in enumerate(self.blocks):
            tokens, auxiliary, metrics = self._forward_block(
                block=block,
                x=tokens,
                with_aux_loss=with_aux_loss,
                with_metrics=with_metrics,
            )
            if auxiliary is not None:
                layer_losses.append(auxiliary)
            if metrics is not None:
                layer_metrics[index] = metrics
        tokens = self.norm(input=tokens)
        cls = tokens[:, 0, :]  # (B, D)
        logits = self.head(input=cls)  # (B, N)
        auxiliary = (
            torch.stack(tensors=layer_losses).mean() if layer_losses else None
        )
        return logits, auxiliary, layer_metrics

    @staticmethod
    def _forward_block(
        *,
        block: nn.Module,
        x: Float[Tensor, "B L D"],
        with_aux_loss: bool,
        with_metrics: bool,
    ) -> tuple[
        Float[Tensor, "B L D"],
        Float[Tensor, ""] | None,
        RoutingMetrics | None,
    ]:
        """Execute one block API and normalize its optional diagnostic outputs.

        Returns:
            Tokens shaped (B, L, D), an optional scalar balancing loss and
            optional routing metrics. Unrequested diagnostics are None.
        """
        if with_metrics:
            assert isinstance(block, TransformerBlock)
            return block.forward_with_metrics(x=x)
        if with_aux_loss:
            assert isinstance(block, TransformerBlock)
            tokens, auxiliary = block.forward_with_aux_loss(x=x)
            return tokens, auxiliary, None
        return block(x=x), None, None

    def layer_expert_budgets(self) -> Float[Tensor, _LAYER_SHAPE]:
        """Return continuous budgets in soft block order.

        Returns:
            Budgets shaped (M,), conserving M times the target budget.

        Raises:
            ValueError: If the model is not soft, its participating layers
                are invalid, allocation modes differ, or computed budgets
                are invalid.
        """
        routers = self._soft_routers()
        budgets = self._compute_layer_budgets(routers=routers)  # (M,)
        upper = (
            routers[0].num_experts
            if all(
                router.num_experts == routers[0].num_experts
                for router in routers
            )
            else budgets.new_tensor(
                data=[router.num_experts for router in routers]
            )
        )
        # Strict IEEE-754 bounds also reject NaN and infinities in one read.
        if not ((budgets > 0) & (budgets < upper)).all().item():
            raise ValueError("Computed budgets must be finite and in (0, E)")
        return budgets

    def _compute_layer_budgets(
        self, *, routers: list[SoftTopKRouter]
    ) -> Float[Tensor, _LAYER_SHAPE]:
        parameters: list[Tensor] = [
            router.eta for router in routers if router.eta is not None
        ]
        if parameters and len(parameters) != len(routers):
            raise ValueError("Allocation mode must match across layers")
        assert self.k_target is not None
        if parameters:
            eta = torch.stack(
                tensors=parameters
            )  # (M,), preserving each registered scalar's gradient
            return 1 + len(routers) * (self.k_target - 1) * eta.softmax(dim=0)
        return routers[0].proj.weight.new_full(
            size=(len(routers),), fill_value=self.k_target
        )  # (M,)

    def _soft_routers(self) -> list[SoftTopKRouter]:
        """Collect participating soft routers in block order.

        Returns:
            A nonempty list of soft routers.

        Raises:
            ValueError: If this model is not soft, a block is not a soft MoE
                block, or no layers participate.
        """
        if self.k_target is None:
            raise ValueError("Layer budgets require a soft model")
        routers: list[SoftTopKRouter] = []
        for block in self.blocks:
            if (
                not isinstance(block, TransformerBlock)
                or not isinstance(block.ffn, MoEFFN)
                or not isinstance(block.ffn.router, SoftTopKRouter)
            ):
                raise ValueError("All soft model blocks must use soft routers")
            routers.append(block.ffn.router)
        if not routers:
            raise ValueError("Soft models require participating layers")
        return routers

    def forward_with_soft_routing(
        self,
        x: Float[Tensor, "B C IH IW"],
        *,
        alpha: Float[Tensor, ""],
    ) -> Float[Tensor, "B N"]:
        """Classify images using explicit soft routing and layer budgets.

        Args:
            x: Images shaped (B, C, IH, IW), matching embedding settings.
            alpha: Positive scalar temperature matching model dtype/device.

        Returns:
            Raw classification logits shaped (B, N).

        Raises:
            ValueError: If model composition, budgets or inputs are invalid.
        """
        logits, _ = self._forward_soft(x=x, alpha=alpha, with_metrics=False)
        return logits

    def forward_with_soft_metrics(
        self,
        x: Float[Tensor, "B C IH IW"],
        *,
        alpha: Float[Tensor, ""],
    ) -> tuple[Float[Tensor, "B N"], dict[int, SoftRoutingMetrics]]:
        """Return soft logits and detached metrics by original block index.

        Args:
            x: Images shaped (B, C, IH, IW), matching embedding settings.
            alpha: Positive scalar temperature matching model dtype/device.

        Returns:
            Logits shaped (B, N) and per-block diagnostics from one forward,
            without an auxiliary loss.

        Raises:
            ValueError: If model composition, budgets or inputs are invalid.
        """
        return self._forward_soft(x=x, alpha=alpha, with_metrics=True)

    def _forward_soft(
        self,
        *,
        x: Float[Tensor, "B C IH IW"],
        alpha: Float[Tensor, ""],
        with_metrics: bool,
    ) -> tuple[Float[Tensor, "B N"], dict[int, SoftRoutingMetrics]]:
        routers = self._soft_routers()
        budgets = self._compute_layer_budgets(routers=routers)  # (M,)
        # Read once for validation and discrete cap/capacity decisions; the
        # solver still gets the original tensor so gradients reach allocation.
        budget_values: list[float] = budgets.detach().tolist()
        if not all(
            0 < budget < router.num_experts
            for budget, router in zip(budget_values, routers, strict=True)
        ):
            raise ValueError("Computed budgets must be finite and in (0, E)")
        tokens = self.embedding(x=x)  # (B, L, D)
        layer_metrics: dict[int, SoftRoutingMetrics] = {}
        for index, (block, host_budget) in enumerate(
            iterable=zip(self.blocks, budget_values, strict=True)
        ):
            assert isinstance(block, TransformerBlock)
            tokens, metrics = block._forward_soft(
                x=tokens,
                k=budgets[index],  # (), differentiable in learned mode
                alpha=alpha,
                with_metrics=with_metrics,
                host_budget=host_budget,
            )
            if metrics is not None:
                layer_metrics[index] = metrics
        logits = self.head(input=self.norm(input=tokens)[:, 0, :])  # (B, N)
        return logits, layer_metrics
