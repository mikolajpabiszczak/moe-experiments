import math
from typing import Final, override

import torch
from jaxtyping import Float, Int
from torch import Tensor, nn

from moe_experiments.metrics.routing import RoutingMetrics
from moe_experiments.models.experts import ExpertBank
from moe_experiments.models.load_balancing import load_balancing_loss
from moe_experiments.models.router import Top1Router

_EXPERT_SHAPE: Final[str] = "E"


class MoEFFN(nn.Module):
    """Transform tokens with raw-gated top-1 experts and per-expert capacity.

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
            configuration for capacity ceil(B * L / num_experts * factor).
            Applied in both training and evaluation.
    """

    def __init__(
        self,
        *,
        d_model: int,
        num_experts: int,
        expert_hidden_dim: int,
        dropout: float,
        capacity_factor: float,
    ) -> None:
        super().__init__()
        self.capacity_factor = capacity_factor
        self.router = Top1Router(d_model=d_model, num_experts=num_experts)
        self.experts = ExpertBank(
            d_model=d_model,
            num_experts=num_experts,
            expert_hidden_dim=expert_hidden_dim,
            dropout=dropout,
        )

    @override
    def forward(self, x: Float[Tensor, "B L D"]) -> Float[Tensor, "B L D"]:
        """Return each selected expert's output weighted by its raw gate.

        Args:
            x: Already-normalized floating-point tokens shaped (B, L, D),
                where B is batch size, L is token count and D equals d_model.

        Returns:
            Transformed tokens shaped (B, L, D) in original token order.
            Each expert retains at most ceil(B * L / num_experts *
            capacity_factor) tokens, prioritizing highest raw gates and then
            earliest token positions on exact ties. Overflow returns zero.
            No normalization, residual or auxiliary loss is added.

        Raises:
            ValueError: If the input embedding width differs from d_model.
        """
        _, indices, gates = self.router(x=x)
        output, _, _ = self._dispatch(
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
        probabilities, indices, gates = self.router(x=x)
        output, _, _ = self._dispatch(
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
        probabilities, indices, gates = self.router(x=x)
        auxiliary = load_balancing_loss(
            router_probabilities=probabilities, expert_indices=indices
        )
        output, capacity, overflow = self._dispatch(
            x=x, expert_indices=indices, gates=gates, with_metrics=True
        )
        assert overflow is not None
        probabilities = probabilities.detach()
        fractions = torch.stack(
            tensors=[
                (indices == index).to(dtype=probabilities.dtype).mean()
                for index in range(len(self.experts))
            ]
        )  # (E,)
        # Replace only log(0)'s input: zero probabilities contribute zero.
        log_probabilities = torch.where(
            condition=probabilities > 0, input=probabilities, other=1.0
        ).log()
        entropy = -(probabilities * log_probabilities).sum(dim=-1).mean()
        metrics = RoutingMetrics(
            expert_fraction=fractions,
            mean_router_prob=probabilities.mean(dim=(0, 1)),  # (E,)
            router_entropy=entropy,
            tokens_dropped=overflow.sum(),  # scalar
            capacity_overflow=overflow,
            aux_loss=auxiliary.detach(),
            token_count=indices.numel(),
            capacity=capacity,
        )
        return output, auxiliary, metrics

    def _dispatch(
        self,
        *,
        x: Float[Tensor, "B L D"],
        expert_indices: Int[Tensor, "B L"],
        gates: Float[Tensor, "B L"],
        with_metrics: bool,
    ) -> tuple[Float[Tensor, "B L D"], int, Int[Tensor, _EXPERT_SHAPE] | None]:
        tokens = x.reshape(shape=(-1, x.shape[-1]))  # (T, D), T = B * L
        indices = expert_indices.reshape(shape=(-1,))  # (T,)
        gates = gates.reshape(shape=(-1,))  # (T,)
        output = torch.zeros_like(input=tokens)
        capacity = math.ceil(
            tokens.shape[0] / len(self.experts) * self.capacity_factor
        )
        overflow = (
            torch.zeros(
                size=(len(self.experts),), dtype=torch.int64, device=x.device
            )
            if with_metrics
            else None
        )

        for index, expert in enumerate(self.experts):
            positions = (indices == index).nonzero(as_tuple=True)[0]
            if positions.numel() == 0:
                continue
            if positions.numel() > capacity:
                if overflow is not None:
                    overflow[index] = positions.numel() - capacity
                # Stable sorting preserves original positions on equal gates.
                ranking = torch.argsort(
                    input=gates.index_select(dim=0, index=positions),
                    dim=0,
                    descending=True,
                    stable=True,
                )
                positions = positions.index_select(
                    dim=0, index=ranking[:capacity]
                )

            selected = tokens.index_select(
                dim=0, index=positions
            )  # (selected_tokens, D)
            selected = selected.unsqueeze(dim=0)  # (1, selected_tokens, D)
            transformed = expert(x=selected).squeeze(
                dim=0
            )  # (selected_tokens, D)
            weights = gates.index_select(dim=0, index=positions).unsqueeze(
                dim=-1
            )  # (selected_tokens, 1)
            # Only retained positions receive outputs; overflow stays zero.
            output = output.index_add(
                dim=0, index=positions, source=weights * transformed
            )

        return output.reshape(shape=x.shape), capacity, overflow  # (B, L, D)
