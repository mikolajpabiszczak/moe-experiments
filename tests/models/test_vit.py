import math
import sys
from copy import deepcopy
from types import BuiltinMethodType, FrameType

import pytest
import torch
from torch import Tensor
from torch.nn import functional as F

from moe_experiments.metrics.routing import RoutingMetrics
from moe_experiments.models.ffn import DenseFFN
from moe_experiments.models.moe.ffn import MoEFFN
from moe_experiments.models.moe.router import SoftTopKRouter
from moe_experiments.models.transformer_block import TransformerBlock
from moe_experiments.models.vit import ViT
from tests.models.moe.test_ffn import (
    reference_moe,
    reference_topk_moe,
    sparse_reference,
)


def make_soft_vit(
    *,
    device: torch.device,
    learn_k: bool = True,
    k_target: float = 1.5,
    num_layers: int = 3,
) -> ViT:
    torch.manual_seed(seed=12)
    with device:
        return ViT(
            image_size=4,
            patch_size=2,
            in_channels=3,
            num_classes=5,
            d_model=8,
            num_layers=num_layers,
            num_heads=2,
            ffn_hidden_dim=16,
            dropout=0.0,
            attention_dropout=0.0,
            cls_init_std=0.02,
            num_experts=4,
            expert_hidden_dim=7,
            capacity_factor=0.5,
            k_target=k_target,
            learn_k=learn_k,
            tau=0.0,
            hard_threshold_coeff=4.0,
        )


def allocation_parameters(*, model: ViT) -> list[Tensor]:
    result: list[Tensor] = []
    for block in model.blocks:
        assert isinstance(block, TransformerBlock)
        assert isinstance(block.ffn, MoEFFN)
        assert isinstance(block.ffn.router, SoftTopKRouter)
        assert block.ffn.router.eta is not None
        result.append(block.ffn.router.eta)
    return result


@pytest.mark.parametrize(argnames="with_metrics", argvalues=[False, True])
def test_soft_vit_reads_layer_budgets_in_one_transfer(
    device: torch.device, with_metrics: bool
) -> None:
    model = make_soft_vit(device=device, k_target=1.25, num_layers=6)
    images = torch.randn(size=(1, 3, 4, 4), device=device)
    alpha = torch.tensor(data=0.9, device=device)
    forward = (
        model.forward_with_soft_metrics
        if with_metrics
        else model.forward_with_soft_routing
    )
    budget_reads: list[tuple[str, tuple[int, ...]]] = []
    validation_reads: list[str] = []

    def observe(_frame: FrameType, event: str, arg: object) -> None:
        if event != "c_call" or not isinstance(arg, BuiltinMethodType):
            return
        tensor = arg.__self__
        if (
            not isinstance(tensor, Tensor)
            or tensor.device != images.device
            or arg.__name__ not in {"item", "tolist"}
        ):
            return
        if tensor.is_floating_point():
            budget_reads.append((arg.__name__, tuple(tensor.shape)))
        elif tensor.dtype == torch.bool:
            validation_reads.append(arg.__name__)

    with torch.inference_mode():
        previous_profiler = sys.getprofile()
        sys.setprofile(observe)
        try:
            forward(x=images, alpha=alpha)
        finally:
            sys.setprofile(previous_profiler)

    # Regression: each layer read k separately for the cap and capacity.
    assert budget_reads == [("tolist", (6,))]
    # The solver input and computed-gate checks still read one boolean each.
    assert validation_reads == ["item"] * 12


def test_soft_vit_rejects_nonfinite_layer_budgets(
    device: torch.device,
) -> None:
    model = make_soft_vit(device=device)
    images = torch.zeros(size=(1, 3, 4, 4), device=device)
    alpha = torch.tensor(data=0.9, device=device)
    with torch.no_grad():
        allocation_parameters(model=model)[0].fill_(value=float("nan"))

    # Distinguish the model's budget check from the solver's input check.
    with pytest.raises(
        expected_exception=ValueError, match="Computed budgets"
    ):
        model.forward_with_soft_routing(x=images, alpha=alpha)


@pytest.mark.parametrize(argnames="learn_k", argvalues=[False, True])
def test_soft_vit_batched_budgets_match_standalone_blocks(
    device: torch.device, learn_k: bool
) -> None:
    model = make_soft_vit(
        device=device, learn_k=learn_k, k_target=1.5 if learn_k else 1.25
    )
    if learn_k:
        for parameter, weight in zip(
            allocation_parameters(model=model), (1.0, 2.0, 3.0), strict=True
        ):
            with torch.no_grad():
                parameter.fill_(value=math.log(weight))
    for block in model.blocks:
        assert isinstance(block, TransformerBlock)
        assert isinstance(block.ffn, MoEFFN)
        assert isinstance(block.ffn.router, SoftTopKRouter)
        # Nonuniform budgets cross boundaries for both the cap and capacity.
        block.ffn.router.hard_threshold_coeff = 1.5

    reference = deepcopy(x=model)
    images = torch.randn(size=(2, 3, 4, 4), device=device, requires_grad=True)
    alpha = torch.tensor(data=0.9, device=device, requires_grad=True)
    reference_images = images.detach().clone().requires_grad_()
    reference_alpha = alpha.detach().clone().requires_grad_()
    actual, metrics = model.forward_with_soft_metrics(x=images, alpha=alpha)
    tokens = reference.embedding(x=reference_images)
    for index, (block, budget) in enumerate(
        iterable=zip(
            reference.blocks, reference.layer_expert_budgets(), strict=True
        )
    ):
        assert isinstance(block, TransformerBlock)
        tokens, expected_metrics = block.forward_with_soft_metrics(
            x=tokens, k=budget, alpha=reference_alpha
        )
        torch.testing.assert_close(
            actual=vars(metrics[index]), expected=vars(expected_metrics)
        )
    expected = reference.head(input=reference.norm(input=tokens)[:, 0])
    torch.testing.assert_close(actual=actual, expected=expected)
    torch.testing.assert_close(
        actual=model.forward_with_soft_routing(x=images, alpha=alpha),
        expected=expected,
    )

    actual.square().sum().backward()
    expected.square().sum().backward()
    for value, reference_value in zip(
        (images, alpha, *model.parameters()),
        (reference_images, reference_alpha, *reference.parameters()),
        strict=True,
    ):
        torch.testing.assert_close(
            actual=value.grad, expected=reference_value.grad
        )


def test_soft_budget_math_and_jacobian(device: torch.device) -> None:
    model = make_soft_vit(device=device)
    eta = allocation_parameters(model=model)
    torch.testing.assert_close(
        actual=model.layer_expert_budgets(),
        expected=torch.full(size=(3,), fill_value=1.5, device=device),
    )
    for parameter, value in zip(eta, (1.0, 2.0, 3.0), strict=True):
        with torch.no_grad():
            parameter.fill_(value=math.log(value))
    # Regression: fixed allocation ignores learned layer preferences.
    budgets = model.layer_expert_budgets()
    assert budgets.shape == (3,)
    torch.testing.assert_close(
        actual=budgets,
        expected=torch.tensor(data=[1.25, 1.5, 1.75], device=device),
    )
    weights = torch.tensor(data=[1 / 6, 2 / 6, 3 / 6], device=device)
    expected_jacobian = 1.5 * (
        torch.diag(input=weights) - weights[:, None] * weights[None, :]
    )
    actual_jacobian = torch.stack(
        tensors=[
            torch.stack(
                tensors=torch.autograd.grad(
                    outputs=budget, inputs=eta, retain_graph=True
                )
            )
            for budget in budgets
        ]
    )
    torch.testing.assert_close(
        actual=actual_jacobian, expected=expected_jacobian
    )
    optimizer = torch.optim.SGD(params=eta, lr=0.1)
    for _ in range(3):
        optimizer.zero_grad()
        model.layer_expert_budgets()[0].backward()
        optimizer.step()
        updated = model.layer_expert_budgets()
        torch.testing.assert_close(
            actual=updated.sum(),
            expected=torch.tensor(data=4.5, device=device),
        )
        assert (updated >= 1).all()
        assert (updated < 4).all()


def test_soft_routing_reference_gradients_and_reload(
    device: torch.device,
) -> None:
    model = make_soft_vit(device=device)
    for parameter, value in zip(
        allocation_parameters(model=model), (1.0, 2.0, 3.0), strict=True
    ):
        with torch.no_grad():
            parameter.fill_(value=math.log(value))
    reference = deepcopy(x=model)
    images = torch.randn(size=(2, 3, 4, 4), device=device)
    alpha = torch.tensor(data=0.9, device=device)
    eta = torch.stack(tensors=allocation_parameters(model=reference))
    weights = eta.exp()
    budgets = 1 + 1.5 * weights / weights.sum()
    tokens = reference.embedding(x=images)
    for block, budget, capacity in zip(
        reference.blocks, budgets, (2, 2, 3), strict=True
    ):
        assert isinstance(block, TransformerBlock)
        assert isinstance(block.ffn, MoEFFN)
        assert isinstance(block.ffn.router, SoftTopKRouter)
        tokens = tokens + block.attention(x=block.norm1(input=tokens))
        normalized = block.norm2(input=tokens)
        _, gates = block.ffn.router(x=normalized, k=budget, alpha=alpha)
        tokens = tokens + sparse_reference(
            layer=block.ffn, x=normalized, gates=gates, capacity=capacity
        )
    expected = reference.head(input=reference.norm(input=tokens)[:, 0])
    actual, metrics = model.forward_with_soft_metrics(x=images, alpha=alpha)
    assert actual.shape == (2, 5)
    assert set(metrics) == {0, 1, 2}
    for index, capacity in enumerate((2, 2, 3)):
        assert metrics[index].capacity == capacity
        assert metrics[index].token_count == 10
        torch.testing.assert_close(
            actual=metrics[index].k, expected=budgets[index].detach()
        )
    torch.testing.assert_close(actual=actual, expected=expected)
    actual.square().sum().backward()
    expected.square().sum().backward()
    for parameter, other in zip(
        model.parameters(), reference.parameters(), strict=True
    ):
        if other.grad is None:
            assert parameter.grad is None
        else:
            assert parameter.grad is not None
            torch.testing.assert_close(
                actual=parameter.grad, expected=other.grad
            )
    for parameter in allocation_parameters(model=model):
        assert parameter.grad is not None
        assert torch.isfinite(input=parameter.grad).all()
        assert parameter.grad.abs() > 0
        assert any(parameter is p for p in model.parameters())
        assert parameter.device == images.device
    restored = make_soft_vit(device=device)
    restored.load_state_dict(state_dict=model.state_dict())
    torch.testing.assert_close(
        actual=restored.forward_with_soft_routing(x=images, alpha=alpha),
        expected=actual,
    )


def test_soft_budget_fixed_degenerate_and_boundaries(
    device: torch.device,
) -> None:
    fixed = make_soft_vit(device=device, learn_k=False, k_target=2.0)
    assert not any(
        name.endswith("eta") for name, _ in fixed.named_parameters()
    )
    assert not fixed.layer_expert_budgets().requires_grad
    degenerate = make_soft_vit(device=device, k_target=1.0)
    gradients = torch.autograd.grad(
        outputs=degenerate.layer_expert_budgets().sum(),
        inputs=allocation_parameters(model=degenerate),
    )
    assert all(gradient.item() == 0 for gradient in gradients)
    for target in (0.5, 2.0, float("nan")):
        with pytest.raises(
            expected_exception=ValueError, match="invalid budget"
        ):
            make_soft_vit(device=device, k_target=target)
    soft = make_soft_vit(device=device)
    images = torch.zeros(size=(1, 3, 4, 4), device=device)
    for forward in (
        soft.forward,
        soft.forward_with_aux_loss,
        soft.forward_with_metrics,
    ):
        with pytest.raises(
            expected_exception=ValueError, match="forward_with_soft_routing"
        ):
            forward(x=images)
    with (
        torch.inference_mode(),
        torch.profiler.profile(
            activities=[torch.profiler.ProfilerActivity.CPU]
        ) as profiler,
    ):
        soft.layer_expert_budgets()
    counts = {event.key: event.count for event in profiler.key_averages()}
    # Regression: per-layer budget validation read 2 + M scalars.
    assert counts.get("aten::item", 0) == 1
    block = soft.blocks[-1]
    assert isinstance(block, TransformerBlock)
    assert isinstance(block.ffn, MoEFFN)
    assert isinstance(block.ffn.router, SoftTopKRouter)
    block.ffn.router.num_experts = 1
    with pytest.raises(
        expected_exception=ValueError, match="Computed budgets"
    ):
        soft.layer_expert_budgets()
    block.ffn.router.num_experts = 4
    with torch.no_grad():
        allocation_parameters(model=soft)[0].fill_(value=float("nan"))
    with pytest.raises(
        expected_exception=ValueError, match="Computed budgets"
    ):
        soft.layer_expert_budgets()


def test_soft_budget_cpu_float64_and_single_layer() -> None:
    model = make_soft_vit(device=torch.device(device="cpu")).to(
        dtype=torch.float64
    )
    parameters = allocation_parameters(model=model)
    for parameter, value in zip(parameters, (1.0, 2.0, 3.0), strict=True):
        with torch.no_grad():
            parameter.fill_(value=math.log(value))
    budgets = model.layer_expert_budgets()
    assert budgets.dtype == torch.float64
    weights = torch.tensor(data=[1 / 6, 2 / 6, 3 / 6], dtype=torch.float64)
    expected = 1.5 * (
        torch.diag(input=weights) - weights[:, None] * weights[None, :]
    )
    actual = torch.stack(
        tensors=[
            torch.stack(
                tensors=torch.autograd.grad(
                    outputs=budget, inputs=parameters, retain_graph=True
                )
            )
            for budget in budgets
        ]
    )
    torch.testing.assert_close(
        actual=actual, expected=expected, rtol=1e-12, atol=1e-12
    )
    single = make_soft_vit(device=torch.device(device="cpu"), num_layers=1)
    gradients = torch.autograd.grad(
        outputs=single.layer_expert_budgets().sum(),
        inputs=allocation_parameters(model=single),
    )
    assert gradients[0].item() == 0
    fixed = make_soft_vit(
        device=torch.device(device="cpu"), learn_k=False, k_target=0.5
    )
    torch.testing.assert_close(
        actual=fixed.layer_expert_budgets(),
        expected=torch.full(size=(3,), fill_value=0.5),
    )


@pytest.mark.parametrize(
    argnames=("case", "message"),
    argvalues=[
        ("dense_ffn", "All soft model blocks must use soft routers"),
        ("empty", "Soft models require participating layers"),
        ("mixed", "Allocation mode must match across layers"),
    ],
)
def test_soft_budget_rejects_invalid_composition(
    case: str, message: str
) -> None:
    model = make_soft_vit(device=torch.device(device="cpu"))
    block = model.blocks[0]
    assert isinstance(block, TransformerBlock)
    if case == "dense_ffn":
        block.ffn = DenseFFN(d_model=8, ffn_hidden_dim=16, dropout=0.0)
    elif case == "empty":
        model.blocks = torch.nn.ModuleList(modules=[])
    else:
        assert case == "mixed"
        assert isinstance(block.ffn, MoEFFN)
        assert isinstance(block.ffn.router, SoftTopKRouter)
        block.ffn.router.eta = None
    with pytest.raises(expected_exception=ValueError, match=message):
        model.layer_expert_budgets()


def make_small_vit(
    device: torch.device,
    dropout: float = 0.0,
    attention_dropout: float = 0.0,
) -> ViT:
    with device:
        return ViT(
            image_size=4,
            patch_size=2,
            in_channels=3,
            num_classes=5,
            d_model=8,
            num_layers=2,
            num_heads=2,
            ffn_hidden_dim=16,
            dropout=dropout,
            attention_dropout=attention_dropout,
            cls_init_std=0.02,
        )


@pytest.fixture
def vit(device: torch.device) -> ViT:
    torch.manual_seed(seed=0)
    return make_small_vit(device=device)


def reference_normalized_tokens(model: ViT, x: Tensor) -> Tensor:
    tokens = model.embedding(x=x)
    for block in model.blocks:
        tokens = block(x=tokens)
    centered = tokens - tokens.mean(dim=-1, keepdim=True)
    variance = centered.square().mean(dim=-1, keepdim=True)
    return (
        centered
        * torch.rsqrt(input=variance + model.norm.eps)
        * model.norm.weight
        + model.norm.bias
    )


def test_assembly_uses_final_normalization_and_cls(
    device: torch.device,
) -> None:
    torch.manual_seed(seed=0)
    model = make_small_vit(device=device)
    with torch.no_grad():
        model.norm.weight.copy_(
            other=torch.linspace(start=0.7, end=1.3, steps=8, device=device)
        )
        model.norm.bias.fill_(value=0.2)
        model.head.bias.fill_(value=-0.3)
    x = torch.randn(size=(2, 3, 4, 4), device=device)
    normalized = reference_normalized_tokens(model=model, x=x)
    expected = (
        normalized[:, 0, :] @ model.head.weight.transpose(dim0=0, dim1=1)
        + model.head.bias
    )
    patch_average = (
        normalized[:, 1:, :].mean(dim=1)
        @ model.head.weight.transpose(dim0=0, dim1=1)
        + model.head.bias
    )
    actual = model(x=x)

    assert actual.shape == (2, 5)
    torch.testing.assert_close(actual=actual, expected=expected)
    assert not torch.allclose(input=actual, other=patch_average)


def test_forward_backward_has_finite_nonzero_gradients(
    device: torch.device, vit: ViT
) -> None:
    torch.manual_seed(seed=1)
    x = torch.randn(size=(2, 3, 4, 4), device=device, requires_grad=True)
    target = torch.randn(size=(2, 5), device=device)
    logits = vit(x=x)
    assert torch.isfinite(input=logits).all()

    (logits - target).square().mean().backward()

    assert x.grad is not None
    assert torch.isfinite(input=x.grad).all()
    assert x.grad.abs().sum() > 0
    for name, parameter in vit.named_parameters():
        assert parameter.grad is not None, name
        assert torch.isfinite(input=parameter.grad).all(), name
        assert parameter.grad.abs().sum() > 0, name


def test_blocks_have_independent_parameters(vit: ViT) -> None:
    assert all(isinstance(block.ffn, DenseFFN) for block in vit.blocks)
    first, second = vit.blocks
    first_parameters = list(first.parameters())
    second_parameters = list(second.parameters())
    assert {id(parameter) for parameter in first_parameters}.isdisjoint(
        {id(parameter) for parameter in second_parameters}
    )
    original_second = [
        parameter.detach().clone() for parameter in second_parameters
    ]

    with torch.no_grad():
        for parameter in first_parameters:
            parameter.add_(other=1.0)

    for actual, expected in zip(
        second_parameters, original_second, strict=True
    ):
        torch.testing.assert_close(
            actual=actual, expected=expected, rtol=0.0, atol=0.0
        )


def test_evaluation_is_deterministic_with_dropout(
    device: torch.device,
) -> None:
    torch.manual_seed(seed=0)
    model = make_small_vit(device=device, dropout=0.5, attention_dropout=0.5)
    model.eval()
    assert all(not module.training for module in model.modules())
    x = torch.randn(size=(2, 3, 4, 4), device=device)

    torch.testing.assert_close(actual=model(x=x), expected=model(x=x))


def test_state_dict_round_trip(device: torch.device, vit: ViT) -> None:
    torch.manual_seed(seed=1)
    restored = make_small_vit(device=device)
    restored.load_state_dict(state_dict=vit.state_dict())
    vit.eval()
    restored.eval()
    x = torch.randn(size=(2, 3, 4, 4), device=device)

    torch.testing.assert_close(
        actual=restored(x=x), expected=vit(x=x), rtol=0.0, atol=0.0
    )


def make_small_moe_vit(
    *,
    device: torch.device,
    num_experts: int | None = 3,
    expert_hidden_dim: int | None = 7,
    capacity_factor: float | None = 0.75,
    dropout: float = 0.0,
    top_k: int = 1,
) -> ViT:
    with device:
        return ViT(
            image_size=4,
            patch_size=2,
            in_channels=3,
            num_classes=5,
            d_model=8,
            num_layers=2,
            num_heads=2,
            ffn_hidden_dim=16,
            dropout=dropout,
            attention_dropout=0.0,
            cls_init_std=0.02,
            num_experts=num_experts,
            expert_hidden_dim=expert_hidden_dim,
            capacity_factor=capacity_factor,
            top_k=top_k,
        )


@pytest.mark.parametrize(
    argnames="mode", argvalues=["plain", "auxiliary", "metrics"]
)
def test_forward_selects_one_block_api_per_layer(
    device: torch.device, monkeypatch: pytest.MonkeyPatch, mode: str
) -> None:
    torch.manual_seed(seed=0)
    model = make_small_moe_vit(device=device)
    images = torch.randn(size=(2, 3, 4, 4), device=device)
    calls = {"plain": 0, "auxiliary": 0, "metrics": 0}
    # Capture originals before patching so the spies execute real blocks.
    plain_forward = TransformerBlock.forward
    auxiliary_forward = TransformerBlock.forward_with_aux_loss
    metrics_forward = TransformerBlock.forward_with_metrics

    def record_plain(block: TransformerBlock, x: Tensor) -> Tensor:
        calls["plain"] += 1
        return plain_forward(self=block, x=x)

    def record_auxiliary(
        block: TransformerBlock, x: Tensor
    ) -> tuple[Tensor, Tensor | None]:
        calls["auxiliary"] += 1
        return auxiliary_forward(self=block, x=x)

    def record_metrics(
        block: TransformerBlock, x: Tensor
    ) -> tuple[Tensor, Tensor | None, RoutingMetrics | None]:
        calls["metrics"] += 1
        return metrics_forward(self=block, x=x)

    monkeypatch.setattr(
        target=TransformerBlock, name="forward", value=record_plain
    )
    monkeypatch.setattr(
        target=TransformerBlock,
        name="forward_with_aux_loss",
        value=record_auxiliary,
    )
    monkeypatch.setattr(
        target=TransformerBlock,
        name="forward_with_metrics",
        value=record_metrics,
    )
    if mode == "plain":
        logits = model(x=images)
    elif mode == "auxiliary":
        logits, _ = model.forward_with_aux_loss(x=images)
    else:
        assert mode == "metrics"
        logits, _, _ = model.forward_with_metrics(x=images)
    assert logits.shape == (2, 5)
    assert calls == {
        "plain": 2 if mode == "plain" else 0,
        "auxiliary": 2 if mode == "auxiliary" else 0,
        "metrics": 2 if mode == "metrics" else 0,
    }


@pytest.mark.parametrize(
    argnames=("top_k", "capacity_factor"),
    argvalues=[(1, 3.0), (2, 0.5)],
)
def test_moe_vit_logits_layer_losses_and_backward_match_reference(
    device: torch.device, top_k: int, capacity_factor: float
) -> None:
    torch.manual_seed(seed=0)
    model = make_small_moe_vit(
        device=device, top_k=top_k, capacity_factor=capacity_factor
    )
    reference = deepcopy(x=model)
    images = torch.randn(size=(2, 3, 4, 4), device=device, requires_grad=True)
    reference_images = images.detach().clone().requires_grad_()
    tokens = reference.embedding(x=reference_images)
    losses: list[Tensor] = []
    for block in reference.blocks:
        assert isinstance(block, TransformerBlock)
        assert isinstance(block.ffn, MoEFFN)
        tokens = tokens + block.attention(x=block.norm1(input=tokens))
        transformed, loss, _, _, _ = reference_topk_moe(
            layer=block.ffn, x=block.norm2(input=tokens), top_k=top_k
        )
        tokens = tokens + transformed
        losses.append(loss)
    expected = reference.head(input=reference.norm(input=tokens)[:, 0])
    expected_auxiliary = (losses[0] + losses[1]) / 2
    logits, auxiliary, metrics = model.forward_with_metrics(x=images)
    assert logits.shape == (2, 5)
    assert auxiliary is not None
    assert auxiliary.shape == ()
    assert set(metrics) == {0, 1}
    torch.testing.assert_close(actual=logits, expected=expected)
    torch.testing.assert_close(actual=auxiliary, expected=expected_auxiliary)
    torch.testing.assert_close(actual=model(x=images), expected=expected)
    auxiliary_logits, auxiliary_loss = model.forward_with_aux_loss(x=images)
    assert auxiliary_loss is not None
    torch.testing.assert_close(actual=auxiliary_logits, expected=expected)
    torch.testing.assert_close(
        actual=auxiliary_loss, expected=expected_auxiliary
    )
    for index, loss in enumerate(losses):
        torch.testing.assert_close(
            actual=metrics[index].aux_loss, expected=loss.detach()
        )
    (logits.square().mean() + 0.17 * auxiliary).backward()
    (expected.square().mean() + 0.17 * expected_auxiliary).backward()
    assert images.grad is not None
    assert reference_images.grad is not None
    torch.testing.assert_close(
        actual=images.grad, expected=reference_images.grad
    )
    for parameter, reference_parameter in zip(
        model.parameters(), reference.parameters(), strict=True
    ):
        if reference_parameter.grad is None:
            assert parameter.grad is None
        else:
            assert parameter.grad is not None
            torch.testing.assert_close(
                actual=parameter.grad, expected=reference_parameter.grad
            )


def test_auxiliary_forward_returns_independent_layer_mean(
    device: torch.device,
) -> None:
    torch.manual_seed(seed=0)
    model = make_small_moe_vit(device=device)
    for scale, block in enumerate(model.blocks, start=1):
        assert isinstance(block, TransformerBlock)
        assert isinstance(block.ffn, MoEFFN)
        with torch.no_grad():
            block.ffn.router.proj.weight.mul_(other=float(scale))
    for batch_size in (2, 3):
        images = torch.randn(size=(batch_size, 3, 4, 4), device=device)
        tokens = model.embedding(x=images)
        layer_losses: list[Tensor] = []
        for block in model.blocks:
            assert isinstance(block, TransformerBlock)
            assert isinstance(block.ffn, MoEFFN)
            tokens = tokens + block.attention(x=block.norm1(input=tokens))
            normalized = block.norm2(input=tokens)
            probabilities = F.linear(
                input=normalized,
                weight=block.ffn.router.proj.weight,
                bias=block.ffn.router.proj.bias,
            ).softmax(dim=-1)
            choices = probabilities.argmax(dim=-1)
            # Count requested assignments, without capacity filtering.
            layer_losses.append(
                sum(
                    (
                        3.0
                        * (choices == index).float().mean()
                        * probabilities[:, :, index].mean()
                        for index in range(3)
                    ),
                    start=torch.zeros(size=(), device=device),
                )
            )
            tokens = tokens + reference_moe(layer=block.ffn, x=normalized)
        expected_logits = model.head(input=model.norm(input=tokens)[:, 0, :])

        logits, auxiliary = model.forward_with_aux_loss(x=images)

        assert logits.shape == (batch_size, 5)
        assert auxiliary is not None
        assert auxiliary.shape == ()
        torch.testing.assert_close(actual=logits, expected=expected_logits)
        torch.testing.assert_close(
            actual=auxiliary, expected=(layer_losses[0] + layer_losses[1]) / 2
        )


def test_dense_auxiliary_forward_returns_no_loss(
    device: torch.device,
    vit: ViT,
) -> None:
    images = torch.randn(size=(2, 3, 4, 4), device=device)
    logits, auxiliary = vit.forward_with_aux_loss(x=images)

    assert auxiliary is None
    assert logits.shape == (2, 5)
    torch.testing.assert_close(
        actual=logits, expected=vit(x=images), rtol=0.0, atol=0.0
    )


def test_metrics_forward_returns_independent_current_layer_values(
    device: torch.device,
) -> None:
    torch.manual_seed(seed=0)
    model = make_small_moe_vit(device=device, capacity_factor=0.5)
    distributions = [[0.6, 0.3, 0.1], [0.2, 0.3, 0.5]]
    for block, distribution in zip(model.blocks, distributions, strict=True):
        assert isinstance(block, TransformerBlock)
        assert isinstance(block.ffn, MoEFFN)
        with torch.no_grad():
            block.ffn.router.proj.weight.zero_()
            block.ffn.router.proj.bias.copy_(
                other=torch.tensor(data=distribution, device=device).log()
            )
    previous = None
    for batch_size in (2, 1):
        images = torch.randn(size=(batch_size, 3, 4, 4), device=device)
        expected_logits, expected_auxiliary = model.forward_with_aux_loss(
            x=images
        )

        logits, auxiliary, layers = model.forward_with_metrics(x=images)

        assert logits.shape == (batch_size, 5)
        torch.testing.assert_close(actual=logits, expected=expected_logits)
        assert auxiliary is not None
        assert expected_auxiliary is not None
        assert auxiliary.requires_grad
        torch.testing.assert_close(
            actual=auxiliary, expected=expected_auxiliary
        )
        torch.testing.assert_close(
            actual=auxiliary,
            expected=torch.tensor(data=1.65, device=device),
        )
        assert set(layers) == {0, 1}
        for index, metrics in layers.items():
            assert metrics.token_count == batch_size * 5
            assert metrics.capacity == (2 if batch_size == 2 else 1)
            assert metrics.tokens_dropped.item() == (
                8 if batch_size == 2 else 4
            )
            torch.testing.assert_close(
                actual=metrics.expert_fraction,
                expected=torch.tensor(
                    data=[1.0, 0.0, 0.0] if index == 0 else [0.0, 0.0, 1.0],
                    device=device,
                ),
            )
            torch.testing.assert_close(
                actual=metrics.mean_router_prob,
                expected=torch.tensor(
                    data=distributions[index], device=device
                ),
            )
            torch.testing.assert_close(
                actual=metrics.aux_loss,
                expected=torch.tensor(
                    data=1.8 if index == 0 else 1.5, device=device
                ),
            )
            assert not metrics.aux_loss.requires_grad
        if previous is not None:
            assert previous is not layers
            assert all(
                metric.token_count == 10 for metric in previous.values()
            )
        previous = layers


@pytest.mark.parametrize(argnames="use_moe", argvalues=[False, True])
def test_metrics_forward_preserves_backbone_dropout_and_gradients(
    device: torch.device, use_moe: bool
) -> None:
    torch.manual_seed(seed=0)
    model = (
        make_small_moe_vit(device=device, dropout=0.5)
        if use_moe
        else make_small_vit(device=device, dropout=0.5, attention_dropout=0.5)
    )
    reference = deepcopy(x=model)
    images = torch.randn(size=(2, 3, 4, 4), device=device, requires_grad=True)
    reference_images = images.detach().clone().requires_grad_()
    torch.manual_seed(seed=5)
    expected_logits, expected_auxiliary = reference.forward_with_aux_loss(
        x=reference_images
    )
    torch.manual_seed(seed=5)

    logits, auxiliary, layers = model.forward_with_metrics(x=images)

    assert logits.shape == (2, 5)
    torch.testing.assert_close(
        actual=logits, expected=expected_logits, rtol=0.0, atol=0.0
    )
    loss = logits.square().sum()
    expected_loss = expected_logits.square().sum()
    if use_moe:
        assert auxiliary is not None
        assert expected_auxiliary is not None
        assert set(layers) == {0, 1}
        loss = loss + 0.01 * auxiliary
        expected_loss = expected_loss + 0.01 * expected_auxiliary
    else:
        assert auxiliary is None
        assert expected_auxiliary is None
        assert layers == {}
    loss.backward()
    expected_loss.backward()
    assert images.grad is not None
    assert reference_images.grad is not None
    torch.testing.assert_close(
        actual=images.grad, expected=reference_images.grad
    )
    for actual, expected in zip(
        model.parameters(), reference.parameters(), strict=True
    ):
        if expected.grad is None:
            assert actual.grad is None
        else:
            assert actual.grad is not None
            torch.testing.assert_close(
                actual=actual.grad, expected=expected.grad
            )


def test_metrics_forward_keeps_original_block_indices(
    device: torch.device,
) -> None:
    torch.manual_seed(seed=0)
    model = make_small_moe_vit(device=device)
    first = model.blocks[0]
    assert isinstance(first, TransformerBlock)
    first.ffn = DenseFFN(d_model=8, ffn_hidden_dim=16, dropout=0.0).to(
        device=device
    )
    images = torch.randn(size=(1, 3, 4, 4), device=device)
    expected_logits, expected_auxiliary = model.forward_with_aux_loss(x=images)

    logits, auxiliary, layers = model.forward_with_metrics(x=images)

    assert set(layers) == {1}
    assert auxiliary is not None
    assert expected_auxiliary is not None
    torch.testing.assert_close(actual=logits, expected=expected_logits)
    torch.testing.assert_close(actual=auxiliary, expected=expected_auxiliary)
    torch.testing.assert_close(
        actual=auxiliary.detach(), expected=layers[1].aux_loss
    )


def test_moe_assembly_and_logits_shape(
    device: torch.device,
) -> None:
    torch.manual_seed(seed=0)
    num_experts = 4
    expert_hidden_dim = 3
    capacity_factor = 1.25
    model = make_small_moe_vit(
        device=device,
        num_experts=num_experts,
        expert_hidden_dim=expert_hidden_dim,
        capacity_factor=capacity_factor,
        dropout=0.25,
    )
    parameter_ids: set[int] = set()
    for block in model.blocks:
        assert isinstance(block.ffn, MoEFFN)
        assert block.ffn.capacity_factor == capacity_factor
        assert len(block.ffn.experts) == num_experts
        assert block.ffn.router.proj.weight.shape == (num_experts, 8)
        modules = [block.ffn.router, *block.ffn.experts]
        for module in modules:
            ids = {id(parameter) for parameter in module.parameters()}
            assert ids.isdisjoint(parameter_ids)
            parameter_ids.update(ids)
        for expert in block.ffn.experts:
            linear_layers = [
                module
                for module in expert.modules()
                if isinstance(module, torch.nn.Linear)
            ]
            assert linear_layers[0].weight.shape == (expert_hidden_dim, 8)
            assert linear_layers[1].weight.shape == (8, expert_hidden_dim)
            assert all(
                module.p == 0.25
                for module in expert.modules()
                if isinstance(module, torch.nn.Dropout)
            )
    images = torch.randn(size=(2, 3, 4, 4), device=device)

    logits = model(x=images)

    assert logits.shape == (2, 5)
    assert logits.device == images.device
    assert torch.isfinite(input=logits).all()


@pytest.mark.parametrize(
    argnames=("num_experts", "expert_hidden_dim", "capacity_factor"),
    argvalues=[
        (3, 7, None),
        (3, None, 1.25),
        (None, 7, 1.25),
        (3, None, None),
        (None, 7, None),
        (None, None, 1.25),
    ],
)
def test_partial_moe_settings_raise(
    device: torch.device,
    num_experts: int | None,
    expert_hidden_dim: int | None,
    capacity_factor: float | None,
) -> None:
    with pytest.raises(
        expected_exception=ValueError,
        match=r"num_experts.*expert_hidden_dim.*capacity_factor",
    ):
        make_small_moe_vit(
            device=device,
            num_experts=num_experts,
            expert_hidden_dim=expert_hidden_dim,
            capacity_factor=capacity_factor,
        )


@pytest.mark.parametrize(
    argnames=("k_target", "tau", "message"),
    argvalues=[
        (None, 0.0, "Soft settings require k_target"),
        (1.5, None, "Incomplete soft settings or invalid budget"),
    ],
)
def test_incomplete_soft_constructor_settings_raise(
    k_target: float | None, tau: float | None, message: str
) -> None:
    with pytest.raises(expected_exception=ValueError, match=message):
        ViT(
            image_size=4,
            patch_size=2,
            in_channels=3,
            num_classes=5,
            d_model=8,
            num_layers=3,
            num_heads=2,
            ffn_hidden_dim=16,
            dropout=0.0,
            attention_dropout=0.0,
            cls_init_std=0.02,
            num_experts=4,
            expert_hidden_dim=7,
            capacity_factor=0.5,
            k_target=k_target,
            learn_k=False,
            tau=tau,
            hard_threshold_coeff=4.0,
        )


def test_moe_state_round_trip_and_registered_children(
    device: torch.device,
) -> None:
    torch.manual_seed(seed=0)
    model = make_small_moe_vit(device=device, dropout=0.5).to(device=device)
    restored = make_small_moe_vit(device=device, dropout=0.5)
    restored.load_state_dict(state_dict=model.state_dict())
    images = torch.randn(size=(2, 3, 4, 4), device=device)
    assert all(
        parameter.device == images.device for parameter in model.parameters()
    )
    model.eval()
    restored.eval()
    assert all(not module.training for module in model.modules())
    expected = model(x=images)

    torch.testing.assert_close(
        actual=restored(x=images), expected=expected, rtol=0.0, atol=0.0
    )
    torch.testing.assert_close(
        actual=model(x=images), expected=expected, rtol=0.0, atol=0.0
    )
    model.train()
    assert all(module.training for module in model.modules())


def test_explicit_none_moe_settings_preserve_dense_initialization(
    device: torch.device,
) -> None:
    torch.manual_seed(seed=0)
    expected = make_small_vit(device=device)
    torch.manual_seed(seed=0)
    actual = make_small_moe_vit(
        device=device,
        num_experts=None,
        expert_hidden_dim=None,
        capacity_factor=None,
    )

    for name, value in actual.state_dict().items():
        torch.testing.assert_close(
            actual=value,
            expected=expected.state_dict()[name],
            rtol=0.0,
            atol=0.0,
        )
