import pytest
import torch
from torch import Tensor, nn

from moe_experiments.models.ffn import DenseFFN
from moe_experiments.models.moe.ffn import MoEFFN
from moe_experiments.models.moe.router import SoftTopKRouter
from moe_experiments.models.transformer_block import TransformerBlock


def test_soft_metrics_preserve_attention_and_ffn_execution(
    device: torch.device,
) -> None:
    torch.manual_seed(seed=4)
    block = TransformerBlock(
        d_model=4,
        num_heads=2,
        dropout=0.5,
        attention_dropout=0.5,
        ffn=MoEFFN(
            d_model=4,
            num_experts=3,
            expert_hidden_dim=7,
            dropout=0.5,
            capacity_factor=0.5,
            soft_router=SoftTopKRouter(
                d_model=4, num_experts=3, tau=0.0, hard_threshold_coeff=2.0
            ),
        ),
    ).to(device=device)
    x = torch.randn(size=(1, 4, 4), device=device)
    k = torch.tensor(data=1.2, device=device)
    alpha = torch.tensor(data=0.9, device=device)
    calls: list[None] = []
    handle = block.attention.register_forward_hook(
        hook=lambda *_: calls.append(None)
    )
    torch.manual_seed(seed=19)
    actual, metrics = block.forward_with_soft_metrics(x=x, k=k, alpha=alpha)
    handle.remove()
    assert len(calls) == 1
    actual_next = torch.rand(size=(4,), device=device)
    torch.manual_seed(seed=19)
    expected = block.forward_with_soft_routing(x=x, k=k, alpha=alpha)
    expected_next = torch.rand(size=(4,), device=device)
    assert actual.shape == x.shape
    torch.testing.assert_close(actual=actual, expected=expected)
    torch.testing.assert_close(actual=actual_next, expected=expected_next)
    assert metrics.token_count == 4
    assert metrics.capacity == 1


def reference_normalization(x: Tensor, norm: nn.LayerNorm) -> Tensor:
    centered = x - x.mean(dim=-1, keepdim=True)
    variance = centered.square().mean(dim=-1, keepdim=True)
    return (
        centered * torch.rsqrt(input=variance + norm.eps) * norm.weight
        + norm.bias
    )


def reference_block(block: TransformerBlock, x: Tensor) -> Tensor:
    attended = x + block.attention(
        x=reference_normalization(x=x, norm=block.norm1)
    )
    return attended + block.ffn(
        x=reference_normalization(x=attended, norm=block.norm2)
    )


@pytest.mark.parametrize(argnames="use_moe", argvalues=[False, True])
def test_forward_paths_preserve_residual_auxiliary_and_metrics(
    device: torch.device,
    use_moe: bool,
) -> None:
    torch.manual_seed(seed=0)
    with device:
        ffn = (
            MoEFFN(
                d_model=8,
                num_experts=3,
                expert_hidden_dim=7,
                dropout=0.0,
                capacity_factor=0.5,
            )
            if use_moe
            else DenseFFN(d_model=8, ffn_hidden_dim=16, dropout=0.0)
        )
        block = TransformerBlock(
            d_model=8,
            num_heads=2,
            dropout=0.0,
            attention_dropout=0.0,
            ffn=ffn,
        )
    if isinstance(ffn, MoEFFN):
        with torch.no_grad():
            ffn.router.proj.weight.zero_()
            ffn.router.proj.bias.copy_(
                other=torch.tensor(data=[0.6, 0.3, 0.1], device=device).log()
            )
    x = torch.randn(size=(2, 5, 8), device=device)

    assert block.ffn is ffn
    assert {id(parameter) for parameter in ffn.parameters()}.issubset(
        {id(parameter) for parameter in block.parameters()}
    )
    ordinary = block(x=x)
    auxiliary_output, auxiliary = block.forward_with_aux_loss(x=x)
    output, metrics_auxiliary, metrics = block.forward_with_metrics(x=x)
    expected = reference_block(block=block, x=x)

    for actual in (ordinary, auxiliary_output, output):
        assert actual.shape == x.shape
        torch.testing.assert_close(actual=actual, expected=expected)
    if use_moe:
        assert auxiliary is not None
        assert metrics_auxiliary is not None
        assert auxiliary.shape == metrics_auxiliary.shape == ()
        assert auxiliary.requires_grad
        assert metrics_auxiliary.requires_grad
        assert metrics is not None
        assert metrics.token_count == 10
        assert metrics.capacity == 2
        assert metrics.tokens_dropped.item() == 8
        torch.testing.assert_close(
            actual=metrics.capacity_overflow,
            expected=torch.tensor(data=[8, 0, 0], device=device),
        )
        torch.testing.assert_close(
            actual=auxiliary,
            expected=torch.tensor(data=1.8, device=device),
        )
        torch.testing.assert_close(
            actual=metrics_auxiliary, expected=auxiliary
        )
        assert not metrics.aux_loss.requires_grad
    else:
        assert auxiliary is None
        assert metrics_auxiliary is None
        assert metrics is None


def test_matches_pre_norm_reference(device: torch.device) -> None:
    torch.manual_seed(seed=0)
    block = TransformerBlock(
        d_model=8,
        num_heads=2,
        dropout=0.0,
        attention_dropout=0.0,
        ffn=DenseFFN(d_model=8, ffn_hidden_dim=16, dropout=0.0).to(
            device=device
        ),
    ).to(device=device)
    with torch.no_grad():
        block.norm1.weight.copy_(
            other=torch.linspace(start=0.7, end=1.3, steps=8, device=device)
        )
        block.norm1.bias.fill_(value=0.2)
        block.norm2.weight.copy_(
            other=torch.linspace(start=1.4, end=0.6, steps=8, device=device)
        )
        block.norm2.bias.fill_(value=-0.3)
    x = torch.randn(size=(2, 5, 8), device=device)

    torch.testing.assert_close(
        actual=block(x=x), expected=reference_block(block=block, x=x)
    )


def test_zero_branches_preserve_residual_and_input_gradient(
    device: torch.device,
) -> None:
    torch.manual_seed(seed=0)
    ffn = DenseFFN(d_model=8, ffn_hidden_dim=16, dropout=0.0).to(device=device)
    block = TransformerBlock(
        d_model=8,
        num_heads=2,
        dropout=0.0,
        attention_dropout=0.0,
        ffn=ffn,
    ).to(device=device)
    with torch.no_grad():
        block.attention.proj.weight.zero_()
        block.attention.proj.bias.zero_()
        ffn.fc2.weight.zero_()
        ffn.fc2.bias.zero_()
    x = torch.randn(size=(2, 5, 8), device=device, requires_grad=True)
    upstream = torch.randn(size=(2, 5, 8), device=device)
    output = block(x=x)

    torch.testing.assert_close(actual=output, expected=x, rtol=0.0, atol=0.0)
    (output * upstream).sum().backward()
    assert x.grad is not None
    torch.testing.assert_close(
        actual=x.grad, expected=upstream, rtol=0.0, atol=0.0
    )


def test_input_and_all_component_gradients(device: torch.device) -> None:
    torch.manual_seed(seed=0)
    block = TransformerBlock(
        d_model=8,
        num_heads=2,
        dropout=0.0,
        attention_dropout=0.0,
        ffn=DenseFFN(d_model=8, ffn_hidden_dim=16, dropout=0.0).to(
            device=device
        ),
    ).to(device=device)
    x = torch.randn(size=(2, 5, 8), device=device, requires_grad=True)
    target = torch.randn(size=(2, 5, 8), device=device)

    (block(x=x) - target).square().mean().backward()

    assert x.grad is not None
    assert torch.isfinite(input=x.grad).all()
    assert x.grad.abs().sum() > 0
    for name, parameter in block.named_parameters():
        assert parameter.grad is not None, name
        assert torch.isfinite(input=parameter.grad).all(), name
        assert parameter.grad.abs().sum() > 0, name


def test_training_dropout_preserves_residual(
    device: torch.device,
) -> None:
    torch.manual_seed(seed=0)
    block = TransformerBlock(
        d_model=8,
        num_heads=2,
        dropout=1.0,
        attention_dropout=1.0,
        ffn=DenseFFN(d_model=8, ffn_hidden_dim=16, dropout=1.0).to(
            device=device
        ),
    ).to(device=device)
    block.train()
    x = torch.randn(size=(2, 5, 8), device=device)

    actual = block(x=x)

    assert actual.shape == x.shape
    torch.testing.assert_close(actual=actual, expected=x, rtol=0.0, atol=0.0)


def test_training_adds_component_outputs_without_extra_dropout(
    device: torch.device,
) -> None:
    # Regression: fully dropped branches cannot reveal extra block dropout.
    torch.manual_seed(seed=0)
    block = TransformerBlock(
        d_model=8,
        num_heads=2,
        dropout=0.4,
        attention_dropout=0.3,
        ffn=DenseFFN(d_model=8, ffn_hidden_dim=16, dropout=0.4).to(
            device=device
        ),
    ).to(device=device)
    block.train()
    x = torch.randn(size=(2, 5, 8), device=device)
    outputs: list[Tensor] = []

    def capture(
        module: nn.Module, inputs: tuple[object, ...], output: Tensor
    ) -> None:
        outputs.append(output.detach().clone())

    attention_hook = block.attention.register_forward_hook(hook=capture)
    ffn_hook = block.ffn.register_forward_hook(hook=capture)
    try:
        actual = block(x=x)
    finally:
        attention_hook.remove()
        ffn_hook.remove()

    assert len(outputs) == 2
    attention_output, ffn_output = outputs
    assert attention_output.abs().sum() > 0
    assert ffn_output.abs().sum() > 0
    assert actual.shape == x.shape
    torch.testing.assert_close(
        actual=actual,
        expected=x + attention_output + ffn_output,
        rtol=0.0,
        atol=0.0,
    )


def test_evaluation_is_deterministic_and_disables_branch_dropout(
    device: torch.device,
) -> None:
    torch.manual_seed(seed=0)
    block = TransformerBlock(
        d_model=8,
        num_heads=2,
        dropout=1.0,
        attention_dropout=1.0,
        ffn=DenseFFN(d_model=8, ffn_hidden_dim=16, dropout=1.0).to(
            device=device
        ),
    ).to(device=device)
    x = torch.randn(size=(2, 5, 8), device=device)
    block.eval()
    assert all(not module.training for module in block.modules())
    expected = reference_block(block=block, x=x)
    actual = block(x=x)
    torch.testing.assert_close(actual=actual, expected=expected)
    torch.testing.assert_close(actual=block(x=x), expected=actual)

    # The same parameters with zero-dropout branches must give the same result.
    no_dropout = TransformerBlock(
        d_model=8,
        num_heads=2,
        dropout=0.0,
        attention_dropout=0.0,
        ffn=DenseFFN(d_model=8, ffn_hidden_dim=16, dropout=0.0).to(
            device=device
        ),
    ).to(device=device)
    no_dropout.load_state_dict(state_dict=block.state_dict())
    torch.testing.assert_close(actual=actual, expected=no_dropout(x=x))


def test_wrong_embedding_width_raises(device: torch.device) -> None:
    torch.manual_seed(seed=0)
    block = TransformerBlock(
        d_model=8,
        num_heads=2,
        dropout=0.0,
        attention_dropout=0.0,
        ffn=DenseFFN(d_model=8, ffn_hidden_dim=16, dropout=0.0).to(
            device=device
        ),
    ).to(device=device)

    with pytest.raises(
        expected_exception=ValueError, match=r"embedding width.*8.*6"
    ):
        block(x=torch.randn(size=(2, 5, 6), device=device))
