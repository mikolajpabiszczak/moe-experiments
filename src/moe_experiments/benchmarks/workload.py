"""Synthetic component benchmark workload validation and construction."""

import math
from collections.abc import Callable
from dataclasses import dataclass

import torch
from jaxtyping import Float
from torch import Tensor, nn

from moe_experiments.config.benchmark import BenchmarkCase
from moe_experiments.config.experiment import ExperimentConfig
from moe_experiments.config.model import ModelConfig
from moe_experiments.config.moe import MoEConfig
from moe_experiments.metrics.routing import RoutingMetrics, SoftRoutingMetrics
from moe_experiments.models.ffn import DenseFFN
from moe_experiments.models.moe.ffn import MoEFFN
from moe_experiments.models.moe.router import SoftTopKRouter, TopKRouter
from moe_experiments.models.moe.soft_top_k import soft_top_k
from moe_experiments.models.vit import ViT

type JsonValue = (
    str | int | float | bool | list[JsonValue] | dict[str, JsonValue] | None
)
type WorkloadResult = tuple[
    Float[Tensor, "*output"],
    Float[Tensor, ""] | None,
    RoutingMetrics | SoftRoutingMetrics | None,
]


@dataclass
class Workload:
    """Prepared component benchmark callable, inputs and gradient expectations.

    Args:
        forward: Zero-argument callable executing the component forward path.
        model: Optional module owning parameters and training/evaluation state.
        leaves: Input and scalar leaf tensors participating in autograd.
        gradient_groups: Named tensor groups that must receive gradients.
        zero_gradient_groups: Groups allowed to have identically zero
            gradients.
        weights: Nonuniform objective weights matching the output shape.
        dispatch: Expected requested/retained/overflow dispatch counts.
    """

    forward: Callable[[], WorkloadResult]
    model: nn.Module | None
    leaves: tuple[Tensor, ...]
    gradient_groups: dict[str, tuple[Tensor, ...]]
    zero_gradient_groups: frozenset[str]
    weights: Float[Tensor, "*output"]
    dispatch: dict[str, JsonValue] | None


def validate_recipe(*, case: BenchmarkCase, recipe: ExperimentConfig) -> None:
    """Validate compatibility between a benchmark case and experiment recipe.

    Args:
        case: Benchmark case definition.
        recipe: Resolved experiment configuration referenced by the case.

    Raises:
        ValueError: If the component, routing mode or options are incompatible.
    """
    moe = recipe.model.moe
    soft = moe is not None and moe.routing_mode == "soft_moe"
    if case.component == "dense_ffn":
        if moe is not None:
            raise ValueError(f"{case.name}: dense_ffn requires a dense recipe")
    elif moe is None:
        raise ValueError(f"{case.name}: component requires a MoE recipe")
    if case.component in ("soft_top_k", "budgets") and not soft:
        raise ValueError(f"{case.name}: component requires a soft recipe")
    if case.temperature == "end" and not soft:
        raise ValueError(f"{case.name}: end temperature requires soft routing")
    if soft and case.diagnostics == "aux":
        raise ValueError(f"{case.name}: soft FFNs have no auxiliary loss")
    if (
        case.component == "budgets"
        and moe is not None
        and not moe.learn_k
        and "forward_backward" in case.modes
    ):
        raise ValueError(f"{case.name}: fixed allocation has no backward")
    if (
        case.component == "dispatch"
        and moe is not None
        and not soft
        and moe.top_k == moe.num_experts
    ):
        raise ValueError(
            f"{case.name}: supplied-gate dispatch requires a budget below E"
        )


def controlled_gates(
    *,
    batch_size: int,
    tokens_per_image: int,
    num_experts: int,
    budget: float,
    capacity_factor: float,
    scenario: str,
    device: str,
    backward: bool,
) -> tuple[Float[Tensor, "B L E"], dict[str, JsonValue]]:
    """Build deterministic sparse gates for balanced or overloaded dispatch.

    Args:
        batch_size: Number of images in the synthetic batch (B).
        tokens_per_image: Sequence length per image including CLS (L).
        num_experts: Number of experts in the layer (E).
        budget: Runtime float32 expert budget per token.
        capacity_factor: Multiplier determining per-expert token capacity.
        scenario: Either ``"balanced"`` or ``"overloaded"``.
        device: Target PyTorch device name.
        backward: Whether the returned gate tensor requires gradients.

    Returns:
        Tuple of sparse gate tensor shaped ``(B, L, E)`` and expected
        ``requested``, ``retained`` and ``overflow`` assignment counts.
    """
    tokens = batch_size * tokens_per_image
    choices = math.ceil(budget)
    if scenario == "overloaded":
        indices = torch.arange(end=choices).expand(
            size=(tokens, choices)
        )  # (T, K), the same distinct experts for every token
    else:
        # Cycling assignments distributes requests evenly, without duplicates
        # within a token; equal gates exercise stable capacity tie handling.
        indices = (
            torch.arange(end=tokens * choices).reshape(shape=(tokens, choices))
            % num_experts
        )  # (T, K)
    gates = torch.zeros(size=(tokens, num_experts), dtype=torch.float32)
    gates.scatter_(dim=1, index=indices, value=1.0 / choices)
    requests = torch.bincount(
        input=indices.reshape(shape=(-1,)), minlength=num_experts
    )  # (E,)
    capacity = math.ceil(budget * tokens / num_experts * capacity_factor)
    requested = tokens * choices
    retained = int(requests.clamp(max=capacity).sum().item())
    gates = gates.reshape(
        shape=(batch_size, tokens_per_image, num_experts)
    ).to(device=device)  # (B, L, E)
    gates.requires_grad = backward
    return (
        gates,
        {
            "requested": requested,
            "retained": retained,
            "overflow": requested - retained,
        },
    )


def _prepare_budgets(
    *, model: ModelConfig, moe: MoEConfig
) -> tuple[
    Callable[[], WorkloadResult],
    nn.Module,
    dict[str, tuple[Tensor, ...]],
    set[str],
    tuple[int, ...],
]:
    vit = ViT(
        image_size=model.image_size,
        patch_size=model.patch_size,
        in_channels=model.in_channels,
        num_classes=model.num_classes,
        d_model=model.d_model,
        num_layers=model.num_layers,
        num_heads=model.num_heads,
        ffn_hidden_dim=model.ffn_hidden_dim,
        dropout=model.dropout,
        attention_dropout=model.attention_dropout,
        cls_init_std=model.cls_init_std,
        num_experts=moe.num_experts,
        expert_hidden_dim=moe.expert_hidden_dim,
        capacity_factor=moe.capacity_factor,
        top_k=moe.top_k,
        k_target=moe.k_target,
        learn_k=moe.learn_k,
        tau=moe.tau,
        hard_threshold_coeff=moe.hard_threshold_coeff,
    )
    groups: dict[str, tuple[Tensor, ...]] = {}
    zero_groups: set[str] = set()
    if moe.learn_k:
        groups["eta"] = tuple(
            router.eta
            for router in vit.modules()
            if isinstance(router, SoftTopKRouter) and router.eta is not None
        )
        if moe.k_target == 1.0 or model.num_layers == 1:
            zero_groups.add("eta")

    def forward() -> WorkloadResult:
        return vit.layer_expert_budgets(), None, None

    return forward, vit, groups, zero_groups, (model.num_layers,)


def _prepare_router(
    *,
    x: Float[Tensor, "B L D"],
    shape: tuple[int, int, int],
    model: ModelConfig,
    moe: MoEConfig,
    soft_router: SoftTopKRouter | None,
    k: Float[Tensor, ""],
    alpha: Float[Tensor, ""] | None,
    zero_groups: set[str],
) -> tuple[Callable[[], WorkloadResult], nn.Module, tuple[int, ...]]:
    if moe.num_experts == 1:
        # A single gate equals 1 or k, constant in logits.
        zero_groups.update(("input", "parameters"))
    if soft_router is not None:
        assert alpha is not None

        def forward() -> WorkloadResult:
            return soft_router(x=x, k=k, alpha=alpha)[1], None, None

        return forward, soft_router, (*shape[:2], moe.num_experts)

    router = TopKRouter(
        d_model=model.d_model,
        num_experts=moe.num_experts,
        top_k=moe.top_k,
    )

    def forward() -> WorkloadResult:
        return router(x=x)[2], None, None

    return forward, router, (*shape[:2], moe.top_k)


def _prepare_moe_ffn(
    *,
    case: BenchmarkCase,
    x: Float[Tensor, "B L D"],
    shape: tuple[int, int, int],
    model: ModelConfig,
    moe: MoEConfig,
    soft: bool,
    soft_router: SoftTopKRouter | None,
    k: Float[Tensor, ""],
    alpha: Float[Tensor, ""] | None,
    device: str,
    backward: bool,
    leaves: tuple[Tensor, ...],
    groups: dict[str, tuple[Tensor, ...]],
    zero_groups: set[str],
) -> tuple[
    Callable[[], WorkloadResult],
    nn.Module,
    tuple[Tensor, ...],
    dict[str, JsonValue] | None,
]:
    ffn = MoEFFN(
        d_model=model.d_model,
        num_experts=moe.num_experts,
        expert_hidden_dim=moe.expert_hidden_dim,
        dropout=model.dropout,
        capacity_factor=moe.capacity_factor,
        top_k=moe.top_k,
        soft_router=soft_router,
    )
    groups["experts"] = tuple(ffn.experts.parameters())
    dispatch: dict[str, JsonValue] | None = None
    if case.component == "dispatch":
        gates, dispatch = controlled_gates(
            batch_size=shape[0],
            tokens_per_image=shape[1],
            num_experts=moe.num_experts,
            budget=k.item(),
            capacity_factor=moe.capacity_factor,
            scenario=case.scenario,
            device=device,
            backward=backward,
        )
        leaves += (gates,)
        groups["supplied gates"] = (gates,)

        def forward() -> WorkloadResult:
            return ffn.forward_with_gates(x=x, gates=gates, k=k), None, None

    elif soft:
        assert alpha is not None
        if case.diagnostics == "metrics":

            def forward() -> WorkloadResult:
                output, metrics = ffn.forward_with_soft_metrics(
                    x=x, k=k, alpha=alpha
                )
                return output, None, metrics

        else:

            def forward() -> WorkloadResult:
                return (
                    ffn.forward_with_soft_routing(x=x, k=k, alpha=alpha),
                    None,
                    None,
                )

    elif case.diagnostics == "metrics":

        def forward() -> WorkloadResult:
            return ffn.forward_with_metrics(x=x)

    elif case.diagnostics == "aux":

        def forward() -> WorkloadResult:
            output, auxiliary = ffn.forward_with_aux_loss(x=x)
            return output, auxiliary, None

    else:

        def forward() -> WorkloadResult:
            return ffn(x=x), None, None

    if case.component != "dispatch":
        groups["router"] = tuple(ffn.router.proj.parameters())
        if moe.num_experts == 1:
            zero_groups.add("router")
    return forward, ffn, leaves, dispatch


def prepare_workload(
    *,
    case: BenchmarkCase,
    recipe: ExperimentConfig,
    device: str,
    backward: bool,
) -> Workload:
    """Instantiate the target component, inputs and objective weights.

    Args:
        case: Benchmark case specification.
        recipe: Experiment configuration supplying dimensions and MoE settings.
        device: Target PyTorch device name.
        backward: Whether to enable training mode and gradients.

    Returns:
        Prepared ``Workload`` ready for verification, timing and profiling.
    """
    model = recipe.model
    moe = model.moe
    tokens_per_image = (model.image_size // model.patch_size) ** 2 + 1
    shape = (recipe.data.batch_size, tokens_per_image, model.d_model)
    module: nn.Module | None = None
    leaves: tuple[Tensor, ...] = ()
    groups: dict[str, tuple[Tensor, ...]] = {}
    zero_groups: set[str] = set()
    dispatch: dict[str, JsonValue] | None = None
    if case.component == "budgets":
        assert moe is not None
        forward, module, groups, zero_groups, output_shape = _prepare_budgets(
            model=model, moe=moe
        )
    else:
        input_shape = (
            (shape[0] * shape[1], moe.num_experts)
            if case.component == "soft_top_k" and moe is not None
            else shape
        )
        x = torch.randn(size=input_shape, dtype=torch.float32).to(
            device=device
        )
        x.requires_grad = backward
        leaves = (x,)
        groups["input"] = (x,)
        output_shape: tuple[int, ...] = shape
        if case.component == "dense_ffn":
            dense = DenseFFN(
                d_model=model.d_model,
                ffn_hidden_dim=model.ffn_hidden_dim,
                dropout=model.dropout,
            )
            module = dense

            def forward() -> WorkloadResult:
                return dense(x=x), None, None

        else:
            assert moe is not None
            soft = moe.routing_mode == "soft_moe"
            budget = moe.k_target if soft else float(moe.top_k)
            assert budget is not None
            k = torch.tensor(data=budget, dtype=torch.float32, device=device)
            alpha_value = (
                moe.alpha_end if case.temperature == "end" else moe.alpha_start
            )
            alpha: Float[Tensor, ""] | None = None
            soft_router: SoftTopKRouter | None = None
            if soft and case.component != "dispatch":
                assert alpha_value is not None
                k.requires_grad = backward
                alpha = torch.tensor(
                    data=alpha_value,
                    dtype=torch.float32,
                    device=device,
                    requires_grad=backward,
                )
                leaves += (k, alpha)
                groups["budget"] = (k,)
                groups["temperature"] = (alpha,)
                if moe.num_experts == 1:
                    zero_groups.add("temperature")
                if case.component != "soft_top_k":
                    assert moe.tau is not None
                    assert moe.hard_threshold_coeff is not None
                    soft_router = SoftTopKRouter(
                        d_model=model.d_model,
                        num_experts=moe.num_experts,
                        tau=moe.tau,
                        hard_threshold_coeff=moe.hard_threshold_coeff,
                    )
            if case.component == "soft_top_k":
                assert alpha is not None
                if moe.num_experts == 1:
                    zero_groups.add("input")

                def forward() -> WorkloadResult:
                    return soft_top_k(logits=x, k=k, alpha=alpha), None, None

                output_shape = input_shape
            elif case.component == "router":
                forward, module, output_shape = _prepare_router(
                    x=x,
                    shape=shape,
                    model=model,
                    moe=moe,
                    soft_router=soft_router,
                    k=k,
                    alpha=alpha,
                    zero_groups=zero_groups,
                )
            else:
                forward, module, leaves, dispatch = _prepare_moe_ffn(
                    case=case,
                    x=x,
                    shape=shape,
                    model=model,
                    moe=moe,
                    soft=soft,
                    soft_router=soft_router,
                    k=k,
                    alpha=alpha,
                    device=device,
                    backward=backward,
                    leaves=leaves,
                    groups=groups,
                    zero_groups=zero_groups,
                )
    if module is not None:
        module.to(device=device, dtype=torch.float32)
        module.train(mode=backward)
        if case.component in ("dense_ffn", "router"):
            groups["parameters"] = tuple(module.parameters())
    # A nonuniform squared objective does not collapse to conserved gate or
    # allocation mass. Preparing weights here keeps setup outside timing.
    weights = torch.linspace(
        start=1.0,
        end=2.0,
        steps=math.prod(output_shape),
        dtype=torch.float32,
        device=device,
    ).reshape(shape=output_shape)
    return Workload(
        forward=forward,
        model=module,
        leaves=leaves,
        gradient_groups=groups,
        zero_gradient_groups=frozenset(zero_groups),
        weights=weights,
        dispatch=dispatch,
    )
