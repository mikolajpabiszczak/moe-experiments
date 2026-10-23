import torch

from moe_experiments.config.experiment import ExperimentConfig
from moe_experiments.training.build import build_classification_module


def test_fixed_soft_assembly_strictly_restores_selected_temperature(
    device: torch.device,
) -> None:
    config = ExperimentConfig.model_validate(
        obj={
            "name": "fixed-soft-assembly",
            "seed": 0,
            "runtime": {"device": device.type},
            "model": {
                "image_size": 4,
                "patch_size": 2,
                "num_classes": 3,
                "d_model": 8,
                "num_heads": 2,
                "num_layers": 2,
                "ffn_hidden_dim": 16,
                "moe": {
                    "routing_mode": "soft_moe",
                    "num_experts": 4,
                    "expert_hidden_dim": 7,
                    "capacity_factor": 1.25,
                    "aux_loss_weight": 0.0,
                    "k_target": 1.25,
                    "learn_k": False,
                    "alpha_start": 4.0,
                    "alpha_end": 1.0,
                    "tau": 0.75,
                    "hard_threshold_coeff": 2.0,
                },
            },
        }
    )
    torch.manual_seed(seed=config.seed)
    module = build_classification_module(config=config)
    assert all(
        parameter.device.type == device.type
        for parameter in module.model.parameters()
    )
    budgets = module.model.layer_expert_budgets()
    torch.testing.assert_close(
        actual=budgets,
        expected=torch.full(size=(2,), fill_value=1.25, device=device),
    )
    assert not budgets.requires_grad
    assert not any(
        name.endswith(".eta") for name, _ in module.named_parameters()
    )
    module.to(device=device)
    module.eval()
    assert module.soft_alpha is not None
    torch.testing.assert_close(
        actual=module.soft_alpha,
        expected=torch.tensor(data=4.0, device=device),
    )
    images = (
        torch.arange(end=96, dtype=torch.float32, device=device).reshape(
            shape=(2, 3, 4, 4)
        )
        / 96.0
    )
    with torch.no_grad():
        module.soft_alpha.fill_(value=2.0)
        expected = module(x=images)
    assert expected.shape == (2, 3)
    assert torch.isfinite(input=expected).all()
    state = {
        name: tensor.detach().clone()
        for name, tensor in module.state_dict().items()
    }
    restored = build_classification_module(config=config).to(device=device)
    restored.load_state_dict(state_dict=state, strict=True)
    restored.eval()
    assert restored.soft_alpha is not None
    torch.testing.assert_close(
        actual=restored.soft_alpha,
        expected=torch.tensor(data=2.0, device=device),
    )
    with torch.inference_mode():
        actual = restored(x=images)
    assert actual.shape == (2, 3)
    assert torch.isfinite(input=actual).all()
    torch.testing.assert_close(actual=actual, expected=expected)
