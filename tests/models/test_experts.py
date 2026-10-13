import torch

from moe_experiments.models.experts import ExpertBank
from moe_experiments.models.ffn import DenseFFN


def test_experts_are_registered_configured_and_independent(
    device: torch.device,
) -> None:
    torch.manual_seed(seed=0)
    bank = ExpertBank(
        d_model=4, num_experts=3, expert_hidden_dim=7, dropout=0.0
    ).to(device=device)
    x = torch.randn(size=(2, 3, 4), device=device)

    assert len(bank) == 3
    assert sum(parameter.numel() for parameter in bank.parameters()) == (
        3 * (2 * 4 * 7 + 7 + 4)
    )
    assert all(parameter.requires_grad for parameter in bank.parameters())
    for expert in bank:
        assert isinstance(expert, DenseFFN)
        assert expert.fc1.weight.shape == (7, 4)
        assert expert.fc2.weight.shape == (4, 7)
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
    assert all(output.shape == x.shape for output in before_outputs)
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


def test_bank_train_eval_propagates_to_expert_dropout(
    device: torch.device,
) -> None:
    torch.manual_seed(seed=0)
    bank = ExpertBank(
        d_model=4, num_experts=3, expert_hidden_dim=7, dropout=1.0
    ).to(device=device)
    with torch.no_grad():
        for expert in bank:
            assert isinstance(expert, DenseFFN)
            expert.fc2.bias.fill_(value=0.5)
    x = torch.randn(size=(2, 3, 4), device=device)
    bank.eval()
    expected = [expert(x=x).detach().clone() for expert in bank]
    assert all(output.abs().sum() > 0.0 for output in expected)

    bank.train()
    for expert in bank:
        torch.testing.assert_close(
            actual=expert(x=x), expected=torch.zeros_like(input=x)
        )

    bank.eval()
    for expert, output in zip(bank, expected, strict=True):
        torch.testing.assert_close(actual=expert(x=x), expected=output)
