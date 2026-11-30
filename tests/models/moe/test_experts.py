import torch

from moe_experiments.models.ffn import DenseFFN
from moe_experiments.models.moe.ffn import MoEFFN


def test_experts_are_registered_configured_and_independent(
    device: torch.device,
) -> None:
    torch.manual_seed(seed=0)
    layer = MoEFFN(
        d_model=4,
        num_experts=3,
        expert_hidden_dim=7,
        dropout=0.4,
        capacity_factor=1.25,
    ).to(device=device)
    bank = layer.experts
    bank.eval()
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
        assert expert.hidden_dropout.p == 0.4
        assert expert.output_dropout.p == 0.4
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


def test_expert_slice_preserves_order_and_identity() -> None:
    torch.manual_seed(seed=0)
    layer = MoEFFN(
        d_model=4,
        num_experts=3,
        expert_hidden_dim=7,
        dropout=0.0,
        capacity_factor=1.25,
    )

    # Slicing used to call ExpertBank's incompatible constructor.
    selected = layer.experts[:2]

    assert len(selected) == 2
    assert selected[0] is layer.experts[0]
    assert selected[1] is layer.experts[1]
