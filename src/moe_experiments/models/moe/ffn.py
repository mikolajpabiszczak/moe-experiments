import math
from typing import Final, override

import torch
from jaxtyping import Float, Int
from torch import Tensor, nn

from moe_experiments.metrics.routing import RoutingMetrics, SoftRoutingMetrics
from moe_experiments.models.moe.experts import ExpertBank
from moe_experiments.models.moe.load_balancing import (
    load_balancing_loss,
    load_balancing_stats,
)
from moe_experiments.models.moe.router import SoftTopKRouter, TopKRouter
from moe_experiments.models.moe.tensor_validation import (
    share_float_dtype_and_device,
)

_EXPERT_SHAPE: Final[str] = "E"
_ASSIGNMENT_SHAPE: Final[str] = "A"


class MoEFFN(nn.Module):
    """Transform tokens with raw-gated top-k experts and per-expert capacity.

    Args:
        d_model: Positive input and output embedding width from validated
            configuration.
        num_experts: Positive number of independent experts from validated
            configuration.
        expert_hidden_dim: Positive hidden width of each expert from validated
            configuration.
        dropout: Probability in [0, 1] from validated configuration, applied
            by each expert after GELU and after its output linear map.
        capacity_factor: Positive finite multiplier from validated
            configuration for capacity
            ceil(top_k * B * L / num_experts * factor), applied in both
            training and evaluation.
        top_k: Expert selection count in [1, num_experts] from validated
            configuration.
        soft_router: Optional registered soft router replacing discrete
            routing. Its width and expert count must match this FFN.

    Raises:
        ValueError: If the supplied router dimensions do not match.
    """

    def __init__(
        self,
        *,
        d_model: int,
        num_experts: int,
        expert_hidden_dim: int,
        dropout: float,
        capacity_factor: float,
        top_k: int = 1,
        soft_router: SoftTopKRouter | None = None,
    ) -> None:
        super().__init__()
        self.capacity_factor = capacity_factor
        self.top_k = top_k
        if soft_router is not None and (
            soft_router.d_model != d_model
            or soft_router.num_experts != num_experts
        ):
            raise ValueError("Soft router dimensions must match the FFN")
        self.router = (
            soft_router
            if soft_router is not None
            else TopKRouter(
                d_model=d_model, num_experts=num_experts, top_k=top_k
            )
        )
        self.experts = ExpertBank(
            d_model=d_model,
            num_experts=num_experts,
            expert_hidden_dim=expert_hidden_dim,
            dropout=dropout,
        )

    @override
    def forward(self, x: Float[Tensor, "B L D"]) -> Float[Tensor, "B L D"]:
        """Return the sum of retained expert outputs weighted by raw gates.

        Args:
            x: Already-normalized floating-point tokens shaped (B, L, D),
                where B is batch size, L is token count and D equals d_model.

        Returns:
            Transformed tokens shaped (B, L, D) in original token order.
            Each expert retains at most ceil(top_k * B * L / num_experts *
            capacity_factor) assignments, prioritizing highest raw gates
            across all choices and then earliest token positions on ties.
            Rejected assignments contribute zero, without rerouting.
            No normalization, residual or auxiliary loss is added.

        Raises:
            ValueError: If the input embedding width differs from d_model.
        """
        if isinstance(self.router, SoftTopKRouter):
            raise ValueError("Use forward_with_soft_routing for a soft FFN")
        _, indices, gates = self.router(x=x)
        output, _, _, _ = self._dispatch(
            x=x, expert_indices=indices, gates=gates, with_metrics=False
        )
        return output

    def forward_with_aux_loss(
        self, x: Float[Tensor, "B L D"]
    ) -> tuple[Float[Tensor, "B L D"], Float[Tensor, ""]]:
        """Return transformed tokens and pre-capacity load-balancing loss.

        Args:
            x: Already-normalized tokens shaped (B, L, D), with D=d_model.

        Returns:
            Tokens shaped (B, L, D) and an unweighted scalar balancing loss.
            Both use the same router execution; overflow remains in the loss.
            Gradients through the loss flow through router probabilities.

        Raises:
            ValueError: If embedding width differs from d_model or input is
                empty.
            RuntimeError: If PyTorch rejects routing dtypes or devices.
        """
        if isinstance(self.router, SoftTopKRouter):
            raise ValueError("Soft auxiliary loss is not implemented")
        probabilities, indices, gates = self.router(x=x)
        output, _, _, _ = self._dispatch(
            x=x, expert_indices=indices, gates=gates, with_metrics=False
        )
        auxiliary = load_balancing_loss(
            router_probabilities=probabilities, expert_indices=indices
        )
        return output, auxiliary

    def forward_with_metrics(
        self, x: Float[Tensor, "B L D"]
    ) -> tuple[Float[Tensor, "B L D"], Float[Tensor, ""], RoutingMetrics]:
        """Return tokens, differentiable auxiliary loss and routing metrics.

        Args:
            x: Already-normalized tokens shaped (B, L, D), with D=d_model.

        Returns:
            Tokens shaped (B, L, D), the unweighted scalar balancing loss
            and detached metrics from the same router and dispatch execution.
            Fractions, probabilities, entropy and loss include overflow;
            rejection counts come from actual capacity filtering.

        Raises:
            ValueError: If embedding width differs from d_model or input is
                empty.
            RuntimeError: If PyTorch rejects routing dtypes or devices.
        """
        if isinstance(self.router, SoftTopKRouter):
            raise ValueError("Soft routing metrics are not implemented")
        probabilities, indices, gates = self.router(x=x)
        auxiliary, fractions, mean_probabilities = load_balancing_stats(
            router_probabilities=probabilities, expert_indices=indices
        )
        output, capacity, overflow, dropped = self._dispatch(
            x=x, expert_indices=indices, gates=gates, with_metrics=True
        )
        assert overflow is not None
        assert dropped is not None
        probabilities = probabilities.detach()
        # Replace only log(0)'s input: zero probabilities contribute zero.
        log_probabilities = torch.where(
            condition=probabilities > 0, input=probabilities, other=1.0
        ).log()
        entropy = -(probabilities * log_probabilities).sum(dim=-1).mean()
        metrics = RoutingMetrics(
            expert_fraction=fractions,
            mean_router_prob=mean_probabilities,  # (E,)
            router_entropy=entropy,
            tokens_dropped=dropped,
            capacity_overflow=overflow,
            aux_loss=auxiliary.detach(),
            token_count=x.shape[0] * x.shape[1],
            capacity=capacity,
        )
        return output, auxiliary, metrics

    def forward_with_soft_routing(
        self,
        x: Float[Tensor, "B L D"],
        *,
        k: Float[Tensor, ""],
        alpha: Float[Tensor, ""],
    ) -> Float[Tensor, "B L D"]:
        """Route and dispatch tokens using a differentiable scalar budget.

        Args:
            x: Normalized tokens shaped (B, L, D).
            k: Scalar budget in (0, E), matching token dtype and device.
            alpha: Positive scalar temperature matching token dtype/device.

        Returns:
            Raw-gated retained expert outputs shaped (B, L, D).

        Raises:
            ValueError: If this FFN is discrete or tensor contracts
                are invalid.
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
        """Return soft-routed tokens and detached routing diagnostics.

        Args:
            x: Normalized tokens shaped (B, L, D).
            k: Scalar budget in (0, E), matching token dtype/device.
            alpha: Positive scalar temperature matching token dtype/device.

        Returns:
            Tokens shaped (B, L, D) and metrics from the same routing and
            dispatch execution, without an auxiliary loss.

        Raises:
            ValueError: If the FFN is discrete or routing inputs are invalid.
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
        if not isinstance(self.router, SoftTopKRouter):
            raise ValueError("Soft routing requires a soft router")
        if x.ndim != 3:
            raise ValueError("Invalid token, gate or budget shape")
        if host_budget is None:
            continuous, gates = self.router(x=x, k=k, alpha=alpha)
        else:
            continuous, gates = self.router(
                x=x, k=k, alpha=alpha, _host_budget=host_budget
            )
        # Finite router inputs can still overflow the soft gate computation.
        if not (torch.isfinite(input=gates) & (gates >= 0)).all().item():
            raise ValueError("Gates contain invalid values")
        output, capacity, overflow, dropped = self._dispatch_sparse_gates(
            x=x,
            gates=gates,
            budget=k.detach().item() if host_budget is None else host_budget,
            with_metrics=with_metrics,
        )
        if not with_metrics:
            return output, None
        assert overflow is not None
        assert dropped is not None
        probabilities = continuous.detach()
        probabilities = probabilities / probabilities.sum(
            dim=-1, keepdim=True
        )  # (B, L, E), normalized before thresholding or capacity
        # A zero gate contributes zero without evaluating log(0).
        log_probabilities = torch.where(
            condition=probabilities > 0, input=probabilities, other=1.0
        ).log()
        metrics = SoftRoutingMetrics(
            mean_active_experts=(gates.detach() > 0)
            .to(dtype=x.dtype)
            .sum(dim=-1)
            .mean(),
            k=k.detach().clone(),
            router_entropy=-(probabilities * log_probabilities)
            .sum(dim=-1)
            .mean(),
            tokens_dropped=dropped,
            capacity_overflow=overflow,
            token_count=x.shape[0] * x.shape[1],
            capacity=capacity,
        )
        return output, metrics

    def _dispatch(
        self,
        *,
        x: Float[Tensor, "B L D"],
        expert_indices: Int[Tensor, "B L K"],
        gates: Float[Tensor, "B L K"],
        with_metrics: bool,
    ) -> tuple[
        Float[Tensor, "B L D"],
        int,
        Int[Tensor, _EXPERT_SHAPE] | None,
        Int[Tensor, ""] | None,
    ]:
        tokens = x.reshape(shape=(-1, x.shape[-1]))  # (T, D), T = B * L
        indices = expert_indices.reshape(shape=(-1, self.top_k))  # (T, K)
        flat_gates = gates.reshape(shape=(-1, self.top_k))  # (T, K)
        capacity = math.ceil(
            self.top_k
            * tokens.shape[0]
            / len(self.experts)
            * self.capacity_factor
        )
        positions = (
            torch.arange(end=tokens.shape[0], device=x.device)
            .unsqueeze(dim=1)
            .expand_as(other=indices)
            .reshape(shape=(-1,))
        )
        return self._dispatch_assignments(
            x=x,
            token_indices=positions,
            expert_indices=indices.reshape(shape=(-1,)),
            gates=flat_gates.reshape(shape=(-1,)),
            capacity=capacity,
            with_metrics=with_metrics,
        )

    def forward_with_gates(
        self,
        x: Float[Tensor, "B L D"],
        *,
        gates: Float[Tensor, "B L E"],
        k: Float[Tensor, ""],
    ) -> Float[Tensor, "B L D"]:
        """Transform tokens using supplied sparse gates instead of the router.

        Args:
            x: Nonempty normalized tokens shaped (B, L, D).
            gates: Finite nonnegative raw weights shaped (B, L, E);
                zero means unselected. Must match x dtype and device.
            k: Finite scalar budget in (0, E), matching x dtype/device.

        Returns:
            Weighted retained expert outputs shaped (B, L, D).

        Raises:
            ValueError: If shapes, values, dtypes or devices are incompatible.
        """
        output, _, _, _ = self._forward_gates(
            x=x, gates=gates, k=k, with_metrics=False
        )
        return output

    def _forward_gates(
        self,
        *,
        x: Float[Tensor, "B L D"],
        gates: Float[Tensor, "B L E"],
        k: Float[Tensor, ""],
        with_metrics: bool,
    ) -> tuple[
        Float[Tensor, "B L D"],
        int,
        Int[Tensor, _EXPERT_SHAPE] | None,
        Int[Tensor, ""] | None,
    ]:
        if (
            x.ndim != 3
            or x.numel() == 0
            or x.shape[-1] != self.router.d_model
            or gates.shape != (*x.shape[:2], len(self.experts))
            or k.ndim != 0
        ):
            raise ValueError("Invalid token, gate or budget shape")
        if not share_float_dtype_and_device(reference=x, others=(gates, k)):
            raise ValueError(
                "Tokens, gates and budget must match dtype/device"
            )
        budget = k.detach().item()
        if (
            not 0 < budget < len(self.experts)
            or not (torch.isfinite(input=gates) & (gates >= 0)).all().item()
        ):
            raise ValueError("Gates or budget contain invalid values")
        return self._dispatch_sparse_gates(
            x=x, gates=gates, budget=budget, with_metrics=with_metrics
        )

    def _dispatch_sparse_gates(
        self,
        *,
        x: Float[Tensor, "B L D"],
        gates: Float[Tensor, "B L E"],
        budget: float,
        with_metrics: bool,
    ) -> tuple[
        Float[Tensor, "B L D"],
        int,
        Int[Tensor, _EXPERT_SHAPE] | None,
        Int[Tensor, ""] | None,
    ]:
        flat_gates = gates.reshape(shape=(-1, len(self.experts)))  # (T, E)
        positions, indices = (flat_gates != 0).nonzero(as_tuple=True)
        return self._dispatch_assignments(
            x=x,
            token_indices=positions,
            expert_indices=indices,
            gates=flat_gates[positions, indices],  # (A,)
            capacity=math.ceil(
                budget
                * flat_gates.shape[0]
                / len(self.experts)
                * self.capacity_factor
            ),
            with_metrics=with_metrics,
        )

    def _dispatch_assignments(
        self,
        *,
        x: Float[Tensor, "B L D"],
        token_indices: Int[Tensor, _ASSIGNMENT_SHAPE],
        expert_indices: Int[Tensor, _ASSIGNMENT_SHAPE],
        gates: Float[Tensor, _ASSIGNMENT_SHAPE],
        capacity: int,
        with_metrics: bool,
    ) -> tuple[
        Float[Tensor, "B L D"],
        int,
        Int[Tensor, _EXPERT_SHAPE] | None,
        Int[Tensor, ""] | None,
    ]:
        tokens = x.reshape(shape=(-1, x.shape[-1]))  # (T, D)
        # Empty sums preserve zero gradients without reading rejected values.
        output = (
            torch.zeros_like(input=tokens) + tokens[:0].sum() + gates[:0].sum()
        )
        overflow = (
            torch.zeros(
                size=(len(self.experts),), dtype=torch.int64, device=x.device
            )
            if with_metrics
            else None
        )
        accepted = (
            torch.zeros(
                size=(tokens.shape[0],), dtype=torch.bool, device=x.device
            )
            if with_metrics
            else None
        )

        for index, expert in enumerate(self.experts):
            # Distinct choices give at most one assignment per token/expert.
            requests = (expert_indices == index).nonzero(as_tuple=True)[0]
            positions = token_indices.index_select(dim=0, index=requests)
            if positions.numel() == 0:
                continue
            selected_gates = gates.index_select(
                dim=0, index=requests
            )  # (requested_tokens,)
            if positions.numel() > capacity:
                if overflow is not None:
                    overflow[index] = positions.numel() - capacity
                # Stable sorting preserves original positions on equal gates.
                ranking = torch.argsort(
                    input=selected_gates,
                    dim=0,
                    descending=True,
                    stable=True,
                )
                positions = positions.index_select(
                    dim=0, index=ranking[:capacity]
                )
                selected_gates = selected_gates.index_select(
                    dim=0, index=ranking[:capacity]
                )

            if accepted is not None:
                accepted.index_fill_(dim=0, index=positions, value=True)

            selected = tokens.index_select(
                dim=0, index=positions
            )  # (selected_tokens, D)
            selected = selected.unsqueeze(dim=0)  # (1, selected_tokens, D)
            transformed = expert(x=selected).squeeze(
                dim=0
            )  # (selected_tokens, D)
            weights = selected_gates.unsqueeze(dim=-1)  # (selected_tokens, 1)
            # This forward owns the buffer; no full-output copy is needed.
            output.index_add_(
                dim=0, index=positions, source=weights * transformed
            )

        dropped = (~accepted).sum() if accepted is not None else None  # scalar
        return (
            output.reshape(shape=x.shape),
            capacity,
            overflow,
            dropped,
        )  # (B, L, D)
