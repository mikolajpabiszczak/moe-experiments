from copy import deepcopy

import pytest
import torch
from jaxtyping import TypeCheckError
from torch import Tensor
from torch.nn import functional as F

from moe_experiments.models.ffn import DenseFFN
from moe_experiments.models.moe import MoEFFN
from moe_experiments.models.transformer_block import TransformerBlock
from moe_experiments.models.vit import ViT
from tests.models.test_moe import reference_moe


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


@pytest.mark.parametrize(
    argnames=("batch_size", "in_channels", "num_layers", "num_classes"),
    argvalues=[(1, 1, 1, 2), (2, 3, 2, 5), (3, 2, 3, 7)],
)
def test_logits_shape(
    device: torch.device,
    batch_size: int,
    in_channels: int,
    num_layers: int,
    num_classes: int,
) -> None:
    torch.manual_seed(seed=0)
    with device:
        model = ViT(
            image_size=4,
            patch_size=2,
            in_channels=in_channels,
            num_classes=num_classes,
            d_model=8,
            num_layers=num_layers,
            num_heads=2,
            ffn_hidden_dim=16,
            dropout=0.0,
            attention_dropout=0.0,
            cls_init_std=0.02,
        )
    x = torch.randn(size=(batch_size, in_channels, 4, 4), device=device)

    assert model(x=x).shape == (batch_size, num_classes)


@pytest.mark.parametrize(argnames="seed", argvalues=[0, 1, 2])
def test_assembly_uses_final_normalization_and_cls(
    device: torch.device, seed: int
) -> None:
    torch.manual_seed(seed=seed)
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


def test_tiny_baseline_forward(device: torch.device) -> None:
    torch.manual_seed(seed=0)
    with device:
        model = ViT(
            image_size=32,
            patch_size=4,
            in_channels=3,
            num_classes=100,
            d_model=192,
            num_layers=6,
            num_heads=3,
            ffn_hidden_dim=768,
            dropout=0.0,
            attention_dropout=0.0,
            cls_init_std=0.02,
        )
    model.eval()
    x = torch.randn(size=(1, 3, 32, 32), device=device)

    with torch.no_grad():
        assert model.embedding(x=x).shape == (1, 65, 192)
        assert len(model.blocks) == 6
        logits = model(x=x)

    assert logits.shape == (1, 100)
    assert torch.isfinite(input=logits).all()


@pytest.mark.parametrize(
    argnames=("shape", "message"),
    argvalues=[
        ((2, 1, 4, 4), r"channels.*3.*1"),
        ((2, 3, 2, 4), r"spatial.*4.*2"),
        ((2, 3, 4, 6), r"spatial.*4.*6"),
        ((2, 3, 6, 6), r"spatial.*4.*6"),
    ],
)
def test_incompatible_images_raise(
    device: torch.device,
    vit: ViT,
    shape: tuple[int, int, int, int],
    message: str,
) -> None:
    with pytest.raises(expected_exception=ValueError, match=message):
        vit(x=torch.randn(size=shape, device=device))


def test_wrong_rank_raises_jaxtyping_error(
    device: torch.device, vit: ViT
) -> None:
    with pytest.raises(expected_exception=TypeCheckError, match="x"):
        vit(x=torch.randn(size=(3, 4, 4), device=device))


def make_small_moe_vit(
    *,
    device: torch.device,
    num_experts: int | None = 3,
    expert_hidden_dim: int | None = 7,
    capacity_factor: float | None = 0.75,
    dropout: float = 0.0,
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


def test_default_blocks_remain_dense(vit: ViT) -> None:
    assert all(isinstance(block.ffn, DenseFFN) for block in vit.blocks)


@pytest.mark.parametrize(
    argnames=("num_experts", "expert_hidden_dim", "capacity_factor"),
    argvalues=[(1, 5, 1.25), (3, 7, 0.75), (4, 3, 4.0)],
)
def test_moe_assembly_and_logits_shape(
    device: torch.device,
    num_experts: int,
    expert_hidden_dim: int,
    capacity_factor: float,
) -> None:
    torch.manual_seed(seed=0)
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


@pytest.mark.parametrize(argnames="seed", argvalues=[0, 1, 2])
@pytest.mark.parametrize(argnames="capacity_factor", argvalues=[0.75, 3.0])
def test_moe_logits_and_task_gradients_match_reference(
    device: torch.device, seed: int, capacity_factor: float
) -> None:
    torch.manual_seed(seed=seed)
    model = make_small_moe_vit(device=device, capacity_factor=capacity_factor)
    reference = deepcopy(x=model)
    images = torch.randn(size=(2, 3, 4, 4), device=device, requires_grad=True)
    reference_images = images.detach().clone().requires_grad_()
    targets = torch.tensor(data=[1, 4], device=device)
    tokens = reference.embedding(x=reference_images)
    for block in reference.blocks:
        assert isinstance(block, TransformerBlock)
        assert isinstance(block.ffn, MoEFFN)
        tokens = tokens + block.attention(x=block.norm1(input=tokens))
        # Use the per-token capacity/raw-gate reference, not dispatch.
        tokens = tokens + reference_moe(
            layer=block.ffn, x=block.norm2(input=tokens)
        )
    expected = reference.head(input=reference.norm(input=tokens)[:, 0, :])
    actual = model(x=images)

    torch.testing.assert_close(actual=actual, expected=expected)
    F.cross_entropy(input=actual, target=targets).backward()
    F.cross_entropy(input=expected, target=targets).backward()

    assert images.grad is not None
    assert reference_images.grad is not None
    torch.testing.assert_close(
        actual=images.grad, expected=reference_images.grad
    )
    for (name, parameter), (reference_name, reference_parameter) in zip(
        model.named_parameters(), reference.named_parameters(), strict=True
    ):
        assert name == reference_name
        if reference_parameter.grad is None:
            assert parameter.grad is None, name
        else:
            assert parameter.grad is not None, name
            torch.testing.assert_close(
                actual=parameter.grad, expected=reference_parameter.grad
            )


@pytest.mark.parametrize(
    argnames=("num_experts", "expert_hidden_dim", "capacity_factor"),
    argvalues=[
        (3, None, None),
        (None, 7, None),
        (None, None, 1.25),
        (3, 7, None),
        (3, None, 1.25),
        (None, 7, 1.25),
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
