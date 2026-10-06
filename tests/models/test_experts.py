import math

import pytest
import torch
from torch import Tensor

from moe_experiments.models.experts import ExpertBank
from moe_experiments.models.ffn import DenseFFN


def reference_expert(expert: DenseFFN, x: Tensor) -> Tensor:
    hidden = x @ expert.fc1.weight.transpose(dim0=0, dim1=1) + expert.fc1.bias
    activated = 0.5 * hidden * (1.0 + torch.erf(input=hidden / math.sqrt(2.0)))
    return (
        activated @ expert.fc2.weight.transpose(dim0=0, dim1=1)
        + expert.fc2.bias
    )


@pytest.mark.parametrize(
    argnames=("num_experts", "d_model", "expert_hidden_dim"),
    argvalues=[(1, 4, 7), (3, 8, 16), (4, 6, 3)],
)
def test_every_expert_preserves_output_shape(
    device: torch.device,
    num_experts: int,
    d_model: int,
    expert_hidden_dim: int,
) -> None:
    torch.manual_seed(seed=0)
    bank = ExpertBank(
        d_model=d_model,
        num_experts=num_experts,
        expert_hidden_dim=expert_hidden_dim,
        dropout=0.0,
    ).to(device=device)
    x = torch.randn(size=(2, 5, d_model), device=device)

    assert len(bank) == num_experts
    for index in range(num_experts):
        assert bank[index](x=x).shape == (2, 5, d_model)


@pytest.mark.parametrize(argnames="seed", argvalues=[0, 1, 2])
def test_distinct_experts_match_mathematical_reference(
    device: torch.device, seed: int
) -> None:
    torch.manual_seed(seed=seed)
    bank = ExpertBank(
        d_model=2, num_experts=3, expert_hidden_dim=3, dropout=0.0
    ).to(device=device)
    x = torch.randn(size=(2, 4, 2), device=device)

    for index, expert in enumerate(bank):
        assert isinstance(expert, DenseFFN)
        with torch.no_grad():
            expert.fc1.weight.fill_(value=0.2 * (index + 1))
            expert.fc1.bias.fill_(value=0.1 * index)
            expert.fc2.weight.fill_(value=0.3 * (index + 1))
            expert.fc2.bias.fill_(value=0.5 * index)

        torch.testing.assert_close(
            actual=bank[index](x=x),
            expected=reference_expert(expert=expert, x=x),
        )


def test_expert_parameters_and_outputs_are_independent(
    device: torch.device,
) -> None:
    torch.manual_seed(seed=0)
    bank = ExpertBank(
        d_model=4, num_experts=3, expert_hidden_dim=7, dropout=0.0
    ).to(device=device)
    x = torch.randn(size=(2, 3, 4), device=device)
    parameters = [
        parameter for expert in bank for parameter in expert.parameters()
    ]
    assert len({parameter.data_ptr() for parameter in parameters}) == len(
        parameters
    )
    before_parameters = [
        [parameter.detach().clone() for parameter in expert.parameters()]
        for expert in bank
    ]
    before_outputs = [expert(x=x).detach().clone() for expert in bank]
    changed = bank[1]
    assert isinstance(changed, DenseFFN)
    with torch.no_grad():
        changed.fc2.bias.add_(other=1.0)

    torch.testing.assert_close(
        actual=bank[1](x=x), expected=before_outputs[1] + 1.0
    )
    for index in (0, 2):
        torch.testing.assert_close(
            actual=bank[index](x=x), expected=before_outputs[index]
        )
        for actual, expected in zip(
            bank[index].parameters(), before_parameters[index], strict=True
        ):
            torch.testing.assert_close(actual=actual, expected=expected)


@pytest.mark.parametrize(argnames="selected", argvalues=[0, 1, 2])
def test_only_executed_expert_receives_gradients(
    device: torch.device, selected: int
) -> None:
    torch.manual_seed(seed=0)
    bank = ExpertBank(
        d_model=4, num_experts=3, expert_hidden_dim=7, dropout=0.0
    ).to(device=device)
    x = torch.randn(size=(2, 3, 4), device=device, requires_grad=True)
    target = torch.randn(size=(2, 3, 4), device=device)

    (bank[selected](x=x) - target).square().mean().backward()

    assert x.grad is not None
    assert torch.isfinite(input=x.grad).all()
    assert x.grad.abs().sum() > 0.0
    for index, expert in enumerate(bank):
        for parameter in expert.parameters():
            if index == selected:
                assert parameter.grad is not None
                assert torch.isfinite(input=parameter.grad).all()
                assert parameter.grad.abs().sum() > 0.0
            else:
                assert parameter.grad is None


@pytest.mark.parametrize(
    argnames=("num_experts", "d_model", "expert_hidden_dim"),
    argvalues=[(1, 4, 7), (3, 8, 16), (4, 6, 3)],
)
def test_all_expert_parameters_are_registered(
    device: torch.device,
    num_experts: int,
    d_model: int,
    expert_hidden_dim: int,
) -> None:
    torch.manual_seed(seed=0)
    bank = ExpertBank(
        d_model=d_model,
        num_experts=num_experts,
        expert_hidden_dim=expert_hidden_dim,
        dropout=0.0,
    ).to(device=device)
    expected_per_expert = (
        2 * d_model * expert_hidden_dim + expert_hidden_dim + d_model
    )

    assert sum(parameter.numel() for parameter in bank.parameters()) == (
        num_experts * expected_per_expert
    )
    assert all(parameter.requires_grad for parameter in bank.parameters())


def test_state_dict_round_trip_preserves_every_expert(
    device: torch.device,
) -> None:
    torch.manual_seed(seed=0)
    bank = ExpertBank(
        d_model=4, num_experts=3, expert_hidden_dim=7, dropout=0.0
    ).to(device=device)
    restored = ExpertBank(
        d_model=4, num_experts=3, expert_hidden_dim=7, dropout=0.0
    ).to(device=device)
    x = torch.randn(size=(2, 3, 4), device=device)

    restored.load_state_dict(state_dict=bank.state_dict())

    for original, loaded in zip(bank, restored, strict=True):
        torch.testing.assert_close(actual=loaded(x=x), expected=original(x=x))


def test_bank_train_eval_propagates_to_expert_dropout(
    device: torch.device,
) -> None:
    torch.manual_seed(seed=0)
    bank = ExpertBank(
        d_model=4, num_experts=3, expert_hidden_dim=7, dropout=1.0
    ).to(device=device)
    x = torch.randn(size=(2, 3, 4), device=device)

    bank.eval()
    for expert in bank:
        assert isinstance(expert, DenseFFN)
        assert not expert.training
        assert not expert.hidden_dropout.training
        assert not expert.output_dropout.training
        torch.testing.assert_close(
            actual=expert(x=x), expected=reference_expert(expert=expert, x=x)
        )

    bank.train()
    for expert in bank:
        assert isinstance(expert, DenseFFN)
        assert expert.training
        assert expert.hidden_dropout.training
        assert expert.output_dropout.training
        torch.testing.assert_close(
            actual=expert(x=x), expected=torch.zeros_like(input=x)
        )


def test_expert_width_mismatch_propagates(device: torch.device) -> None:
    torch.manual_seed(seed=0)
    bank = ExpertBank(
        d_model=4, num_experts=3, expert_hidden_dim=7, dropout=0.0
    ).to(device=device)
    x = torch.zeros(size=(1, 3, 5), device=device)

    for expert in bank:
        with pytest.raises(
            expected_exception=ValueError,
            match="Expected embedding width 4, got 5",
        ):
            expert(x=x)
