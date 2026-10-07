import math
from copy import deepcopy

import pytest
import torch
from torch import Tensor
from torch.nn import functional as F

from moe_experiments.models.ffn import DenseFFN
from moe_experiments.models.moe import MoEFFN
from moe_experiments.models.transformer_block import TransformerBlock


def make_layer(
    device: torch.device, num_experts: int = 3, dropout: float = 0.0
) -> MoEFFN:
    return MoEFFN(
        d_model=4,
        num_experts=num_experts,
        expert_hidden_dim=7,
        dropout=dropout,
        capacity_factor=float(num_experts),
    ).to(device=device)


def reference_moe(layer: MoEFFN, x: Tensor) -> Tensor:
    capacity = math.ceil(
        x.shape[0] * x.shape[1] / len(layer.experts) * layer.capacity_factor
    )
    flat = x.reshape(shape=(-1, x.shape[-1]))
    probabilities = F.linear(
        input=flat,
        weight=layer.router.proj.weight,
        bias=layer.router.proj.bias,
    ).softmax(dim=-1)
    assignments = [
        int(probabilities[position].argmax(dim=-1).item())
        for position in range(flat.shape[0])
    ]
    # Python sorting is stable: equal gates retain original token order.
    ranked = sorted(
        range(flat.shape[0]),
        key=lambda position: (
            -float(
                probabilities[position, assignments[position]].detach().item()
            )
        ),
    )
    counts = [0] * len(layer.experts)
    retained: set[int] = set()
    for position in ranked:
        expert = assignments[position]
        if counts[expert] < capacity:
            retained.add(position)
            counts[expert] += 1

    batches: list[Tensor] = []
    for batch in range(x.shape[0]):
        tokens: list[Tensor] = []
        for position in range(x.shape[1]):
            token = x[batch : batch + 1, position : position + 1, :]
            flat_position = batch * x.shape[1] + position
            if flat_position in retained:
                selected = assignments[flat_position]
                output = layer.experts[selected](x=token)
                tokens.append(
                    probabilities[flat_position, selected] * output[0, 0, :]
                )
            else:
                tokens.append(torch.zeros_like(input=token[0, 0, :]))
        batches.append(torch.stack(tensors=tokens, dim=0))
    return torch.stack(tensors=batches, dim=0)


def test_auxiliary_forward_includes_overflow_and_analytical_gradients(
    device: torch.device,
) -> None:
    torch.manual_seed(seed=0)
    layer = make_layer(device=device)
    layer.capacity_factor = 0.5
    set_interleaved_routing(layer=layer, device=device)
    x = interleaved_tokens(device=device).requires_grad_()
    exponentials = torch.stack(
        tensors=(
            x[:, :, 0].exp(),
            (-x[:, :, 0]).exp(),
            torch.full(size=(2, 3), fill_value=-2.0, device=device).exp(),
        ),
        dim=-1,
    )
    probabilities = exponentials / exponentials.sum(dim=-1, keepdim=True)
    fractions = torch.tensor(data=[0.5, 0.5, 0.0], device=device)
    expected_loss = 3.0 * (probabilities.mean(dim=(0, 1)) * fractions).sum()
    logits_gradient = (
        0.5
        * probabilities.detach()
        * (
            fractions
            - (probabilities.detach() * fractions).sum(dim=-1, keepdim=True)
        )
    )

    output, auxiliary = layer.forward_with_aux_loss(x=x)

    assert output.shape == x.shape
    assert auxiliary.shape == ()
    torch.testing.assert_close(
        actual=output, expected=reference_moe(layer=layer, x=x)
    )
    torch.testing.assert_close(actual=auxiliary, expected=expected_loss)
    auxiliary.backward()
    assert x.grad is not None
    # C=1 retains positions 4 and 5; overflow still has auxiliary gradients.
    assert (x.grad.reshape(shape=(-1, 4))[:4].abs().sum(dim=-1) > 0).all()
    assert layer.router.proj.weight.grad is not None
    assert layer.router.proj.bias.grad is not None
    torch.testing.assert_close(
        actual=x.grad,
        expected=logits_gradient @ layer.router.proj.weight.detach(),
    )
    torch.testing.assert_close(
        actual=layer.router.proj.weight.grad,
        expected=logits_gradient.reshape(shape=(-1, 3)).T
        @ x.detach().reshape(shape=(-1, 4)),
    )
    torch.testing.assert_close(
        actual=layer.router.proj.bias.grad,
        expected=logits_gradient.sum(dim=(0, 1)),
    )
    assert all(
        parameter.grad is None for parameter in layer.experts.parameters()
    )


def test_auxiliary_forward_preserves_dropout_and_execution_count(
    device: torch.device,
) -> None:
    torch.manual_seed(seed=0)
    layer = make_layer(device=device, dropout=0.5)
    x = torch.randn(size=(2, 5, 4), device=device)
    calls: list[int] = []

    def observe(
        module: torch.nn.Module, inputs: tuple[object, ...], output: object
    ) -> None:
        calls.append(id(module))

    handles = [
        module.register_forward_hook(hook=observe)
        for module in (layer.router, *layer.experts)
    ]
    try:
        torch.manual_seed(seed=5)
        expected = layer(x=x)
        expected_calls = calls.copy()
        calls.clear()
        torch.manual_seed(seed=5)
        actual, auxiliary = layer.forward_with_aux_loss(x=x)
    finally:
        for handle in handles:
            handle.remove()

    assert calls == expected_calls
    assert calls.count(id(layer.router)) == 1
    assert auxiliary.shape == ()
    torch.testing.assert_close(
        actual=actual, expected=expected, rtol=0.0, atol=0.0
    )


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


@pytest.mark.parametrize(argnames="training", argvalues=[False, True])
@pytest.mark.parametrize(
    argnames=("capacity_factor", "capacity", "overflow", "retained"),
    argvalues=[
        (0.5, 1, [2, 1, 0], [0, 2, 4]),
        (1.0, 2, [1, 0, 0], [0, 1, 2, 3, 4]),
        (3.0, 6, [0, 0, 0], [0, 1, 2, 3, 4, 5]),
    ],
)
def test_metrics_match_hand_calculated_dispatch(
    device: torch.device,
    training: bool,
    capacity_factor: float,
    capacity: int,
    overflow: list[int],
    retained: list[int],
) -> None:
    torch.manual_seed(seed=0)
    layer = make_layer(device=device)
    layer.capacity_factor = capacity_factor
    layer.train(mode=training)
    rows = [
        [0.6, 0.3, 0.1],
        [0.6, 0.3, 0.1],
        [0.2, 0.7, 0.1],
        [0.2, 0.7, 0.1],
        [0.2, 0.3, 0.5],
        [0.4, 0.4, 0.2],
    ]
    probabilities = torch.tensor(data=rows, device=device)
    with torch.no_grad():
        layer.router.proj.weight.zero_()
        layer.router.proj.weight[:, :3].copy_(
            other=torch.eye(n=3, device=device)
        )
        layer.router.proj.bias.zero_()
    flat = torch.cat(
        tensors=(
            probabilities.log(),
            torch.zeros(size=(6, 1), device=device),
        ),
        dim=-1,
    )
    x = flat.reshape(shape=(2, 3, 4)).requires_grad_()
    expected = torch.zeros_like(input=flat)
    assignments = [0, 0, 1, 1, 2, 0]
    for position in retained:
        expert = assignments[position]
        expected[position] = (
            probabilities[position, expert]
            * layer.experts[expert](
                x=flat[position : position + 1].unsqueeze(dim=0)
            )[0, 0]
        )
    fractions = torch.tensor(data=[0.5, 1 / 3, 1 / 6], device=device)
    means = torch.tensor(data=[11 / 30, 9 / 20, 11 / 60], device=device)
    entropy = (
        -sum(
            probability * math.log(probability)
            for row in rows
            for probability in row
        )
        / 6
    )
    auxiliary_value = 3 * (0.5 * 11 / 30 + 1 / 3 * 9 / 20 + 1 / 6 * 11 / 60)

    output, auxiliary, metrics = layer.forward_with_metrics(x=x)

    assert output.shape == (2, 3, 4)
    torch.testing.assert_close(
        actual=output, expected=expected.reshape(shape=x.shape)
    )
    assert metrics.token_count == 6
    assert metrics.capacity == capacity
    assert auxiliary.shape == ()
    assert auxiliary.requires_grad
    torch.testing.assert_close(
        actual=auxiliary,
        expected=torch.tensor(data=auxiliary_value, device=device),
    )
    for actual, expected_metric in (
        (metrics.expert_fraction, fractions),
        (metrics.mean_router_prob, means),
        (
            metrics.router_entropy,
            torch.tensor(data=entropy, device=device),
        ),
        (
            metrics.tokens_dropped,
            torch.tensor(data=sum(overflow), device=device),
        ),
        (
            metrics.capacity_overflow,
            torch.tensor(data=overflow, device=device),
        ),
        (
            metrics.aux_loss,
            torch.tensor(data=auxiliary_value, device=device),
        ),
    ):
        assert actual.shape == expected_metric.shape
        assert actual.device == x.device
        assert actual.dtype == expected_metric.dtype
        assert not actual.requires_grad
        assert actual.grad_fn is None
        torch.testing.assert_close(actual=actual, expected=expected_metric)


@pytest.mark.parametrize(argnames="saturated", argvalues=[False, True])
def test_metrics_unused_experts_ties_and_zero_probability_entropy(
    device: torch.device, saturated: bool
) -> None:
    torch.manual_seed(seed=0)
    layer = make_layer(device=device)
    layer.capacity_factor = 0.5
    with torch.no_grad():
        layer.router.proj.weight.zero_()
        layer.router.proj.bias.copy_(
            other=torch.tensor(
                data=[0.0, -1000.0, -1000.0] if saturated else [0.0] * 3,
                device=device,
            )
        )
    x = torch.randn(size=(1, 4, 4), device=device)
    probability = 1.0 if saturated else 1 / 3
    expected = torch.zeros_like(input=x)
    expected[:, :1] = probability * layer.experts[0](x=x[:, :1])

    output, auxiliary, metrics = layer.forward_with_metrics(x=x)

    assert output.shape == x.shape
    torch.testing.assert_close(actual=output, expected=expected)
    torch.testing.assert_close(
        actual=metrics.expert_fraction,
        expected=torch.tensor(data=[1.0, 0.0, 0.0], device=device),
    )
    torch.testing.assert_close(
        actual=metrics.mean_router_prob,
        expected=torch.tensor(
            data=[1.0, 0.0, 0.0] if saturated else [1 / 3] * 3,
            device=device,
        ),
    )
    torch.testing.assert_close(
        actual=metrics.router_entropy,
        expected=torch.tensor(
            data=0.0 if saturated else math.log(3), device=device
        ),
    )
    torch.testing.assert_close(
        actual=metrics.capacity_overflow,
        expected=torch.tensor(data=[3, 0, 0], device=device),
    )
    assert metrics.tokens_dropped.item() == 3
    torch.testing.assert_close(
        actual=auxiliary,
        expected=torch.tensor(data=3.0 if saturated else 1.0, device=device),
    )
    torch.testing.assert_close(actual=metrics.aux_loss, expected=auxiliary)


def test_metrics_repeated_forward_has_no_stale_values(
    device: torch.device,
) -> None:
    torch.manual_seed(seed=0)
    layer = make_layer(device=device)
    layer.capacity_factor = 0.5
    with torch.no_grad():
        layer.router.proj.weight.zero_()
        layer.router.proj.bias.copy_(
            other=torch.tensor(data=[0.6, 0.3, 0.1], device=device).log()
        )
    first_x = torch.randn(size=(1, 6, 4), device=device)
    _, first_auxiliary, first = layer.forward_with_metrics(x=first_x)
    with torch.no_grad():
        layer.router.proj.bias.copy_(
            other=torch.tensor(data=[0.2, 0.3, 0.5], device=device).log()
        )
    second_x = torch.randn(size=(1, 2, 4), device=device)
    layer(x=second_x)
    layer.forward_with_aux_loss(x=second_x)

    _, second_auxiliary, second = layer.forward_with_metrics(x=second_x)

    assert first is not second
    assert (first.token_count, first.capacity) == (6, 1)
    assert (second.token_count, second.capacity) == (2, 1)
    assert first.tokens_dropped.item() == 5
    assert second.tokens_dropped.item() == 1
    for actual, values in (
        (first.expert_fraction, [1.0, 0.0, 0.0]),
        (second.expert_fraction, [0.0, 0.0, 1.0]),
        (first.mean_router_prob, [0.6, 0.3, 0.1]),
        (second.mean_router_prob, [0.2, 0.3, 0.5]),
    ):
        torch.testing.assert_close(
            actual=actual, expected=torch.tensor(data=values, device=device)
        )
    torch.testing.assert_close(
        actual=first.aux_loss,
        expected=torch.tensor(data=1.8, device=device),
    )
    torch.testing.assert_close(
        actual=second.aux_loss,
        expected=torch.tensor(data=1.5, device=device),
    )
    torch.testing.assert_close(
        actual=first_auxiliary.detach(), expected=first.aux_loss
    )
    torch.testing.assert_close(
        actual=second_auxiliary.detach(), expected=second.aux_loss
    )


@pytest.mark.parametrize(argnames="seed", argvalues=[0, 1, 2])
def test_metrics_preserve_dropout_execution_and_auxiliary_backward(
    device: torch.device, seed: int
) -> None:
    torch.manual_seed(seed=seed)
    layer = make_layer(device=device, dropout=0.5)
    layer.capacity_factor = 0.5
    reference = deepcopy(x=layer)
    x = torch.randn(size=(2, 5, 4), device=device, requires_grad=True)
    reference_x = x.detach().clone().requires_grad_()
    calls: list[int] = []

    def observe(
        module: torch.nn.Module, inputs: tuple[object, ...], output: object
    ) -> None:
        calls.append(id(module))

    handles = [
        module.register_forward_hook(hook=observe)
        for module in (layer.router, *layer.experts)
    ]
    try:
        torch.manual_seed(seed=5)
        layer(x=x)
        expected_calls = calls.copy()
        calls.clear()
        torch.manual_seed(seed=5)
        output, auxiliary, metrics = layer.forward_with_metrics(x=x)
    finally:
        for handle in handles:
            handle.remove()
    torch.manual_seed(seed=5)
    expected_output, expected_auxiliary = reference.forward_with_aux_loss(
        x=reference_x
    )

    assert calls == expected_calls
    assert calls.count(id(layer.router)) == 1
    torch.testing.assert_close(
        actual=output, expected=expected_output, rtol=0.0, atol=0.0
    )
    torch.testing.assert_close(actual=auxiliary, expected=expected_auxiliary)
    torch.testing.assert_close(
        actual=metrics.aux_loss, expected=expected_auxiliary.detach()
    )
    (output.square().sum() + 0.01 * auxiliary).backward()
    (expected_output.square().sum() + 0.01 * expected_auxiliary).backward()
    assert x.grad is not None
    assert reference_x.grad is not None
    torch.testing.assert_close(actual=x.grad, expected=reference_x.grad)
    for actual, expected_parameter in zip(
        layer.parameters(), reference.parameters(), strict=True
    ):
        if expected_parameter.grad is None:
            assert actual.grad is None
        else:
            assert actual.grad is not None
            torch.testing.assert_close(
                actual=actual.grad, expected=expected_parameter.grad
            )


def test_metrics_reject_empty_input(device: torch.device) -> None:
    torch.manual_seed(seed=0)
    layer = make_layer(device=device)
    x = torch.empty(size=(1, 0, 4), device=device)

    with pytest.raises(expected_exception=ValueError, match="nonempty"):
        layer.forward_with_metrics(x=x)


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


def set_constant_expert_outputs(layer: MoEFFN) -> None:
    with torch.no_grad():
        for index, expert in enumerate(layer.experts):
            assert isinstance(expert, DenseFFN)
            expert.fc2.weight.zero_()
            expert.fc2.bias.fill_(value=float(index + 1))


@pytest.mark.parametrize(
    argnames=("batch_size", "num_tokens", "factor", "expected_retained"),
    argvalues=[
        (2, 6, 0.5, 2),
        (2, 6, 1.0, 4),
        (2, 6, 1.25, 5),
        (2, 6, 3.0, 12),
        (1, 7, 1.25, 3),
    ],
)
def test_capacity_matches_hand_calculated_counts(
    device: torch.device,
    batch_size: int,
    num_tokens: int,
    factor: float,
    expected_retained: int,
) -> None:
    torch.manual_seed(seed=0)
    layer = MoEFFN(
        d_model=4,
        num_experts=3,
        expert_hidden_dim=7,
        dropout=0.0,
        capacity_factor=factor,
    ).to(device=device)
    set_constant_expert_outputs(layer=layer)
    with torch.no_grad():
        layer.router.proj.weight.zero_()
        layer.router.proj.bias.copy_(
            other=torch.tensor(data=[1.0, 0.0, 0.0], device=device)
        )
    x = torch.randn(size=(batch_size, num_tokens, 4), device=device)
    expected = torch.zeros_like(input=x).reshape(shape=(-1, 4))
    expected[:expected_retained, :] = math.e / (math.e + 2.0)

    output = layer(x=x)

    assert output.shape == x.shape
    torch.testing.assert_close(
        actual=output, expected=expected.reshape(shape=x.shape)
    )
    assert int((output.abs().sum(dim=-1) > 0.0).sum().item()) == (
        expected_retained
    )


@pytest.mark.parametrize(argnames="training", argvalues=[True, False])
def test_capacity_keeps_highest_gates_in_original_positions(
    device: torch.device,
    training: bool,
) -> None:
    torch.manual_seed(seed=0)
    layer = MoEFFN(
        d_model=4,
        num_experts=3,
        expert_hidden_dim=7,
        dropout=0.0,
        capacity_factor=1.0,
    ).to(device=device)
    layer.train(mode=training)
    set_constant_expert_outputs(layer=layer)
    with torch.no_grad():
        layer.router.proj.weight.zero_()
        layer.router.proj.weight[0, 0] = 1.0
        layer.router.proj.bias.zero_()
    x = torch.randn(size=(2, 3, 4), device=device)
    x[:, :, 0] = torch.tensor(
        data=[[0.2, 3.0, 0.5], [2.0, 1.0, 4.0]], device=device
    )
    # C=2: the later gates at positions 5 and 1 beat earlier assignments.
    retained = torch.tensor(
        data=[[False, True, False], [False, False, True]], device=device
    )
    exponentials = x[:, :, 0].exp()
    expected = (
        (retained * exponentials / (exponentials + 2.0))
        .unsqueeze(dim=-1)
        .expand_as(other=x)
    )

    torch.testing.assert_close(actual=layer(x=x), expected=expected)


def test_capacity_ties_use_flattened_order_across_images(
    device: torch.device,
) -> None:
    torch.manual_seed(seed=0)
    layer = MoEFFN(
        d_model=4,
        num_experts=3,
        expert_hidden_dim=7,
        dropout=0.0,
        capacity_factor=1.25,
    ).to(device=device)
    set_constant_expert_outputs(layer=layer)
    with torch.no_grad():
        layer.router.proj.weight.zero_()
        layer.router.proj.bias.copy_(
            other=torch.tensor(data=[1.0, 0.0, 0.0], device=device)
        )
    x = torch.randn(size=(2, 3, 4), device=device)
    # C=ceil(6/3*1.25)=3: ties keep all three tokens of the first image.
    expected = torch.zeros_like(input=x)
    expected[0, :, :] = math.e / (math.e + 2.0)

    torch.testing.assert_close(actual=layer(x=x), expected=expected)


def test_exactly_full_experts_do_not_drop_tokens(device: torch.device) -> None:
    torch.manual_seed(seed=0)
    layer = MoEFFN(
        d_model=4,
        num_experts=3,
        expert_hidden_dim=7,
        dropout=0.0,
        capacity_factor=1.5,
    ).to(device=device)
    set_interleaved_routing(layer=layer, device=device)
    x = interleaved_tokens(device=device)
    # C=3; experts 0 and 1 each have exactly three assigned tokens.
    expected: list[Tensor] = []
    for batch in range(2):
        for position in range(3):
            token = x[batch : batch + 1, position : position + 1, :]
            probabilities = F.linear(
                input=token,
                weight=layer.router.proj.weight,
                bias=layer.router.proj.bias,
            ).softmax(dim=-1)
            selected = 0 if float(token[0, 0, 0].item()) > 0.0 else 1
            expected.append(
                probabilities[0, 0, selected]
                * layer.experts[selected](x=token)
            )

    torch.testing.assert_close(
        actual=layer(x=x),
        expected=torch.cat(tensors=expected, dim=1).reshape(shape=x.shape),
    )


@pytest.mark.parametrize(argnames="seed", argvalues=[0, 1, 2])
@pytest.mark.parametrize(argnames="noncontiguous", argvalues=[False, True])
def test_capped_output_and_backward_match_per_token_reference(
    device: torch.device,
    seed: int,
    noncontiguous: bool,
) -> None:
    torch.manual_seed(seed=seed)
    layer = MoEFFN(
        d_model=4,
        num_experts=3,
        expert_hidden_dim=7,
        dropout=0.0,
        capacity_factor=0.5,
    ).to(device=device)
    set_interleaved_routing(layer=layer, device=device)
    reference_layer = deepcopy(x=layer)
    x = interleaved_tokens(device=device)
    if noncontiguous:
        x = x.transpose(dim0=0, dim1=1)
        assert not x.is_contiguous()
    x.requires_grad_()
    reference_x = x.detach().clone().requires_grad_()
    target = torch.randn(size=x.shape, device=device)

    actual = layer(x=x)
    expected = reference_moe(layer=reference_layer, x=reference_x)
    assert actual.shape == x.shape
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


def test_dropped_tokens_have_zero_ffn_path_input_gradients(
    device: torch.device,
) -> None:
    torch.manual_seed(seed=0)
    layer = MoEFFN(
        d_model=4,
        num_experts=3,
        expert_hidden_dim=7,
        dropout=0.0,
        capacity_factor=0.5,
    ).to(device=device)
    set_interleaved_routing(layer=layer, device=device)
    x = interleaved_tokens(device=device).requires_grad_()

    layer(x=x).sum().backward()

    # C=1 keeps expert 0's position 4 and expert 1's position 5.
    assert x.grad is not None
    flat_gradient = x.grad.reshape(shape=(-1, 4))
    torch.testing.assert_close(
        actual=flat_gradient[:4],
        expected=torch.zeros_like(input=flat_gradient[:4]),
    )
    assert (flat_gradient[4:].abs().sum(dim=-1) > 0.0).all()
    assert layer.router.proj.weight.grad is not None
    assert layer.router.proj.weight.grad.abs().sum() > 0.0


def test_loss_on_dropped_outputs_has_no_task_gradient(
    device: torch.device,
) -> None:
    torch.manual_seed(seed=0)
    layer = MoEFFN(
        d_model=4,
        num_experts=3,
        expert_hidden_dim=7,
        dropout=0.0,
        capacity_factor=0.5,
    ).to(device=device)
    set_interleaved_routing(layer=layer, device=device)
    x = interleaved_tokens(device=device).requires_grad_()

    output = layer(x=x).reshape(shape=(-1, 4))
    torch.testing.assert_close(
        actual=output[:4], expected=torch.zeros_like(input=output[:4])
    )
    output[:4].sum().backward()

    assert x.grad is not None
    torch.testing.assert_close(
        actual=x.grad, expected=torch.zeros_like(input=x)
    )
    for parameter in layer.parameters():
        if parameter.grad is not None:
            torch.testing.assert_close(
                actual=parameter.grad,
                expected=torch.zeros_like(input=parameter),
            )
    for parameter in layer.experts[2].parameters():
        assert parameter.grad is None


def test_dropped_ffn_tokens_preserve_transformer_residual(
    device: torch.device,
) -> None:
    torch.manual_seed(seed=0)
    ffn = MoEFFN(
        d_model=4,
        num_experts=3,
        expert_hidden_dim=7,
        dropout=0.0,
        capacity_factor=0.5,
    ).to(device=device)
    set_constant_expert_outputs(layer=ffn)
    with torch.no_grad():
        ffn.router.proj.weight.zero_()
        ffn.router.proj.bias.copy_(
            other=torch.tensor(data=[1.0, 0.0, 0.0], device=device)
        )
    block = TransformerBlock(
        d_model=4,
        num_heads=1,
        dropout=0.0,
        attention_dropout=0.0,
        ffn=ffn,
    ).to(device=device)
    x = torch.randn(size=(2, 3, 4), device=device)
    after_attention = x + block.attention(x=block.norm1(input=x))
    expected_ffn = torch.zeros_like(input=x)
    # C=1 and equal gates: only the very first token receives an FFN update.
    expected_ffn[0, 0, :] = math.e / (math.e + 2.0)

    torch.testing.assert_close(
        actual=block(x=x), expected=after_attention + expected_ffn
    )
