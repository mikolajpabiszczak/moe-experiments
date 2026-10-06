import math
from copy import deepcopy

import pytest
import torch
from torch import Tensor
from torch.nn import functional as F

from moe_experiments.models.ffn import DenseFFN
from moe_experiments.models.moe import MoEFFN


def make_layer(
    device: torch.device, num_experts: int = 3, dropout: float = 0.0
) -> MoEFFN:
    return MoEFFN(
        d_model=4,
        num_experts=num_experts,
        expert_hidden_dim=7,
        dropout=dropout,
    ).to(device=device)


def reference_moe(layer: MoEFFN, x: Tensor) -> Tensor:
    batches: list[Tensor] = []
    for batch in range(x.shape[0]):
        tokens: list[Tensor] = []
        for position in range(x.shape[1]):
            token = x[batch : batch + 1, position : position + 1, :]
            probabilities = F.linear(
                input=token,
                weight=layer.router.proj.weight,
                bias=layer.router.proj.bias,
            ).softmax(dim=-1)
            selected = int(probabilities.argmax(dim=-1).item())
            output = layer.experts[selected](x=token)
            tokens.append(probabilities[0, 0, selected] * output[0, 0, :])
        batches.append(torch.stack(tensors=tokens, dim=0))
    return torch.stack(tensors=batches, dim=0)


def set_interleaved_routing(layer: MoEFFN, device: torch.device) -> None:
    with torch.no_grad():
        layer.router.proj.weight.copy_(
            other=torch.tensor(
                data=[
                    [1.0, 0.0, 0.0, 0.0],
                    [-1.0, 0.0, 0.0, 0.0],
                    [0.0, 0.0, 0.0, 0.0],
                ],
                device=device,
            )
        )
        layer.router.proj.bias.copy_(
            other=torch.tensor(data=[0.0, 0.0, -2.0], device=device)
        )


def interleaved_tokens(device: torch.device) -> Tensor:
    x = torch.randn(size=(2, 3, 4), device=device)
    x[:, :, 0] = torch.tensor(
        data=[[2.0, -1.0, 1.0], [-2.0, 3.0, -3.0]], device=device
    )
    return x


@pytest.mark.parametrize(
    argnames=("batch_size", "num_tokens", "num_experts"),
    argvalues=[(1, 1, 1), (2, 5, 3), (3, 2, 4)],
)
def test_output_shape(
    device: torch.device,
    batch_size: int,
    num_tokens: int,
    num_experts: int,
) -> None:
    torch.manual_seed(seed=0)
    layer = make_layer(device=device, num_experts=num_experts)
    x = torch.randn(size=(batch_size, num_tokens, 4), device=device)

    output = layer(x=x)

    assert output.shape == x.shape
    assert output.dtype == x.dtype
    assert output.device == x.device


def test_noncontiguous_input_preserves_shape_and_values(
    device: torch.device,
) -> None:
    torch.manual_seed(seed=0)
    layer = make_layer(device=device)
    x = torch.randn(size=(3, 2, 4), device=device).transpose(dim0=0, dim1=1)
    assert not x.is_contiguous()

    output = layer(x=x)

    assert output.shape == (2, 3, 4)
    torch.testing.assert_close(
        actual=output, expected=reference_moe(layer=layer, x=x)
    )


@pytest.mark.parametrize(argnames="seed", argvalues=[0, 1, 2])
@pytest.mark.parametrize(argnames="num_experts", argvalues=[1, 3, 4])
def test_output_and_backward_match_per_token_reference(
    device: torch.device, seed: int, num_experts: int
) -> None:
    torch.manual_seed(seed=seed)
    layer = make_layer(device=device, num_experts=num_experts)
    reference_layer = deepcopy(x=layer)
    x = torch.randn(size=(2, 5, 4), device=device, requires_grad=True)
    reference_x = x.detach().clone().requires_grad_()
    target = torch.randn(size=(2, 5, 4), device=device)

    actual = layer(x=x)
    expected = reference_moe(layer=reference_layer, x=reference_x)
    torch.testing.assert_close(actual=actual, expected=expected)
    (actual - target).square().mean().backward()
    (expected - target).square().mean().backward()

    assert x.grad is not None
    assert reference_x.grad is not None
    torch.testing.assert_close(actual=x.grad, expected=reference_x.grad)
    for (name, parameter), (reference_name, reference_parameter) in zip(
        layer.named_parameters(),
        reference_layer.named_parameters(),
        strict=True,
    ):
        assert name == reference_name
        if reference_parameter.grad is None:
            assert parameter.grad is None
        else:
            assert parameter.grad is not None
            torch.testing.assert_close(
                actual=parameter.grad, expected=reference_parameter.grad
            )


@pytest.mark.parametrize(argnames="seed", argvalues=[0, 1, 2])
def test_identical_experts_follow_raw_gate_formula(
    device: torch.device, seed: int
) -> None:
    torch.manual_seed(seed=seed)
    layer = make_layer(device=device)
    dense = DenseFFN(d_model=4, ffn_hidden_dim=7, dropout=0.0).to(
        device=device
    )
    for expert in layer.experts:
        expert.load_state_dict(state_dict=dense.state_dict())
    x = torch.randn(size=(2, 5, 4), device=device)
    probabilities = F.linear(
        input=x,
        weight=layer.router.proj.weight,
        bias=layer.router.proj.bias,
    ).softmax(dim=-1)
    selected_probabilities = probabilities.amax(dim=-1, keepdim=True)
    dense_output = dense(x=x)

    output = layer(x=x)

    torch.testing.assert_close(
        actual=output, expected=selected_probabilities * dense_output
    )
    assert not torch.allclose(input=output, other=dense_output)


def test_only_selected_experts_receive_task_loss_gradients(
    device: torch.device,
) -> None:
    torch.manual_seed(seed=0)
    layer = make_layer(device=device)
    set_interleaved_routing(layer=layer, device=device)
    x = interleaved_tokens(device=device).requires_grad_()
    target = torch.randn(size=x.shape, device=device)

    (layer(x=x) - target).square().mean().backward()

    assert x.grad is not None
    assert torch.isfinite(input=x.grad).all()
    assert x.grad.abs().sum() > 0.0
    for index, expert in enumerate(layer.experts):
        for parameter in expert.parameters():
            if index == 2:
                assert parameter.grad is None
            else:
                assert parameter.grad is not None
                assert torch.isfinite(input=parameter.grad).all()
                assert parameter.grad.abs().sum() > 0.0


def test_router_task_loss_gradients_match_analytical_formula(
    device: torch.device,
) -> None:
    torch.manual_seed(seed=0)
    layer = make_layer(device=device)
    set_interleaved_routing(layer=layer, device=device)
    x = interleaved_tokens(device=device)

    layer(x=x).sum().backward()

    selected = torch.tensor(data=[[0, 1, 0], [1, 0, 1]], device=device)
    first_coordinate = x[:, :, 0]
    exponentials = torch.stack(
        tensors=(
            first_coordinate.exp(),
            (-first_coordinate).exp(),
            torch.full_like(input=first_coordinate, fill_value=math.exp(-2.0)),
        ),
        dim=-1,
    )
    probabilities = exponentials / exponentials.sum(dim=-1, keepdim=True)
    # The derivative needs numeric 0/1 indicators: PyTorch rejects bool
    # subtraction, even when the other operand is floating-point.
    selection = (
        torch.arange(end=3, device=device) == selected.unsqueeze(dim=-1)
    ).to(dtype=probabilities.dtype)
    selected_probabilities = (probabilities * selection).sum(
        dim=-1, keepdim=True
    )
    expert_sums = torch.empty(size=(2, 3, 1), device=device)
    with torch.no_grad():
        for batch in range(2):
            for position in range(3):
                index = int(selected[batch, position].item())
                token = x[batch : batch + 1, position : position + 1, :]
                expert_sums[batch, position, 0] = layer.experts[index](
                    x=token
                ).sum()
    # For loss=sum(output), dL/dz_j = sum(expert(x)) * dp_e/dz_j.
    logits_gradient = (
        expert_sums * selected_probabilities * (selection - probabilities)
    )
    expected_weight_gradient = logits_gradient.reshape(shape=(-1, 3)).T @ (
        x.reshape(shape=(-1, 4))
    )

    assert layer.router.proj.weight.grad is not None
    assert layer.router.proj.bias.grad is not None
    assert layer.router.proj.weight.grad.abs().sum() > 0.0
    assert layer.router.proj.bias.grad.abs().sum() > 0.0
    torch.testing.assert_close(
        actual=layer.router.proj.weight.grad, expected=expected_weight_gradient
    )
    torch.testing.assert_close(
        actual=layer.router.proj.bias.grad,
        expected=logits_gradient.sum(dim=(0, 1)),
    )


def test_interleaved_outputs_preserve_token_order(
    device: torch.device,
) -> None:
    torch.manual_seed(seed=0)
    layer = make_layer(device=device)
    set_interleaved_routing(layer=layer, device=device)
    with torch.no_grad():
        for index, expert in enumerate(layer.experts):
            assert isinstance(expert, DenseFFN)
            expert.fc2.weight.zero_()
            expert.fc2.bias.fill_(value=float(index + 1))
    x = interleaved_tokens(device=device)
    coordinate = x[:, :, 0]
    gate = coordinate.abs().exp() / (
        coordinate.exp() + (-coordinate).exp() + math.exp(-2.0)
    )
    expert_values = torch.tensor(
        data=[[1.0, 2.0, 1.0], [2.0, 1.0, 2.0]], device=device
    )
    expected = (gate * expert_values).unsqueeze(dim=-1).expand_as(other=x)

    torch.testing.assert_close(actual=layer(x=x), expected=expected)


@pytest.mark.parametrize(argnames="seed", argvalues=[0, 1, 2])
def test_token_permutation_equivariance(
    device: torch.device, seed: int
) -> None:
    torch.manual_seed(seed=seed)
    layer = make_layer(device=device)
    x = torch.randn(size=(2, 5, 4), device=device)
    order = torch.tensor(data=[4, 1, 3, 0, 2], device=device)

    torch.testing.assert_close(
        actual=layer(x=x[:, order, :]), expected=layer(x=x)[:, order, :]
    )


def test_all_tokens_can_use_one_expert_without_dropping(
    device: torch.device,
) -> None:
    torch.manual_seed(seed=0)
    layer = make_layer(device=device, num_experts=4)
    with torch.no_grad():
        layer.router.proj.weight.zero_()
        layer.router.proj.bias.copy_(
            other=torch.tensor(data=[1.0, 0.0, 0.0, 0.0], device=device)
        )
    x = torch.randn(size=(2, 7, 4), device=device)
    gate = math.e / (math.e + 3.0)

    torch.testing.assert_close(
        actual=layer(x=x), expected=gate * layer.experts[0](x=x)
    )


def test_expert_dropout_is_disabled_in_evaluation(
    device: torch.device,
) -> None:
    torch.manual_seed(seed=0)
    layer = make_layer(device=device, dropout=1.0)
    x = torch.randn(size=(2, 5, 4), device=device)

    torch.testing.assert_close(
        actual=layer(x=x), expected=torch.zeros_like(input=x)
    )
    layer.eval()
    expected = reference_moe(layer=layer, x=x)
    assert expected.abs().sum() > 0.0
    torch.testing.assert_close(actual=layer(x=x), expected=expected)


def test_incompatible_embedding_width_raises(device: torch.device) -> None:
    torch.manual_seed(seed=0)
    layer = make_layer(device=device)
    x = torch.zeros(size=(1, 3, 5), device=device)

    with pytest.raises(
        expected_exception=ValueError,
        match="Expected embedding width 4, got 5",
    ):
        layer(x=x)
