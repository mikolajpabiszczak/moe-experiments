import pytest
import torch
from jaxtyping import TypeCheckError
from torch import Tensor, nn

from moe_experiments.models.ffn import DenseFFN
from moe_experiments.models.moe import MoEFFN
from moe_experiments.models.transformer_block import TransformerBlock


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
def test_auxiliary_forward_preserves_residual_output(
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

    output, auxiliary = block.forward_with_aux_loss(x=x)

    assert output.shape == x.shape
    torch.testing.assert_close(
        actual=output, expected=reference_block(block=block, x=x)
    )
    if use_moe:
        assert auxiliary is not None
        assert auxiliary.shape == ()
        torch.testing.assert_close(
            actual=auxiliary,
            expected=torch.tensor(data=1.8, device=device),
        )
    else:
        assert auxiliary is None


@pytest.mark.parametrize(argnames="use_moe", argvalues=[False, True])
def test_metrics_forward_preserves_residual_and_dense_behavior(
    device: torch.device, use_moe: bool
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

    output, auxiliary, metrics = block.forward_with_metrics(x=x)

    assert output.shape == x.shape
    torch.testing.assert_close(
        actual=output, expected=reference_block(block=block, x=x)
    )
    if use_moe:
        assert auxiliary is not None
        assert auxiliary.requires_grad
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
        assert not metrics.aux_loss.requires_grad
    else:
        assert auxiliary is None
        assert metrics is None


@pytest.mark.parametrize(
    argnames=("batch_size", "num_tokens", "d_model", "num_heads"),
    argvalues=[(1, 1, 4, 1), (2, 5, 8, 2), (3, 2, 12, 3)],
)
def test_output_shape(
    device: torch.device,
    batch_size: int,
    num_tokens: int,
    d_model: int,
    num_heads: int,
) -> None:
    torch.manual_seed(seed=0)
    block = TransformerBlock(
        d_model=d_model,
        num_heads=num_heads,
        dropout=0.0,
        attention_dropout=0.0,
        ffn=DenseFFN(d_model=d_model, ffn_hidden_dim=16, dropout=0.0).to(
            device=device
        ),
    ).to(device=device)
    x = torch.randn(size=(batch_size, num_tokens, d_model), device=device)

    assert block(x=x).shape == (batch_size, num_tokens, d_model)


@pytest.mark.parametrize(argnames="seed", argvalues=[0, 1, 2])
def test_matches_pre_norm_reference(device: torch.device, seed: int) -> None:
    torch.manual_seed(seed=seed)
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


@pytest.mark.parametrize(argnames="ffn_hidden_dim", argvalues=[3, 16])
def test_injected_ffn_is_registered_and_interchangeable(
    device: torch.device, ffn_hidden_dim: int
) -> None:
    torch.manual_seed(seed=0)
    ffn = DenseFFN(d_model=8, ffn_hidden_dim=ffn_hidden_dim, dropout=0.0).to(
        device=device
    )
    block = TransformerBlock(
        d_model=8,
        num_heads=2,
        dropout=0.0,
        attention_dropout=0.0,
        ffn=ffn,
    ).to(device=device)
    x = torch.randn(size=(2, 5, 8), device=device)

    assert block.ffn is ffn
    assert dict(block.named_children())["ffn"] is ffn
    assert block.attention.qkv.weight.shape == (24, 8)
    assert block.attention.proj.weight.shape == (8, 8)
    torch.testing.assert_close(
        actual=block(x=x), expected=reference_block(block=block, x=x)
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


@pytest.mark.parametrize(argnames="seed", argvalues=[0, 1, 2])
def test_training_has_only_component_dropout(
    device: torch.device, seed: int
) -> None:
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

    torch.manual_seed(seed=seed)
    actual = block(x=x)
    # Replay only the branch dropout masks; extra block dropout must differ.
    torch.manual_seed(seed=seed)
    expected = reference_block(block=block, x=x)

    torch.testing.assert_close(actual=actual, expected=expected)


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


def test_wrong_rank_raises_jaxtyping_error(device: torch.device) -> None:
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

    with pytest.raises(expected_exception=TypeCheckError, match="x"):
        block(x=torch.randn(size=(5, 8), device=device))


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
