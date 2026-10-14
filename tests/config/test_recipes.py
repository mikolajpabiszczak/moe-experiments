from pathlib import Path

import pytest
import torch

from moe_experiments.config.loader import load_config
from moe_experiments.models.vit import ViT

_CONFIGS: Path = Path(__file__).resolve().parents[2] / "configs"
_RECIPES: tuple[Path, ...] = tuple(sorted(_CONFIGS.glob(pattern="*.yaml")))


@pytest.mark.parametrize(
    argnames="path", argvalues=_RECIPES, ids=[path.stem for path in _RECIPES]
)
def test_shipped_recipe_is_valid(path: Path) -> None:
    load_config(path=path)


@pytest.mark.parametrize(
    argnames="suffix", argvalues=["", "-aa"], ids=["original", "autoaugment"]
)
@pytest.mark.parametrize(
    argnames=(
        "variant",
        "num_experts",
        "top_k",
        "expert_hidden_dim",
        "total_ratio",
        "active_ratio",
    ),
    argvalues=[
        ("dense", 1, 1, 768, 1, 1.0),
        ("moe2", 2, 1, 768, 2, 1.0),
        ("moe4", 4, 1, 768, 4, 1.0),
        ("moe8", 8, 1, 768, 8, 1.0),
        ("moe4_matched", 4, 1, 192, 1, 0.25),
        ("moe4_top2", 4, 2, 768, 4, 2.0),
    ],
    ids=["dense", "moe2", "moe4", "moe8", "moe4_matched", "moe4_top2"],
)
def test_comparison_family_preserves_settings_and_ffn_budgets(
    suffix: str,
    variant: str,
    num_experts: int,
    top_k: int,
    expert_hidden_dim: int,
    total_ratio: int,
    active_ratio: float,
) -> None:
    baseline = load_config(path=_CONFIGS / f"dense{suffix}.yaml")
    config = load_config(path=_CONFIGS / f"{variant}{suffix}.yaml")

    assert config.seed == baseline.seed
    assert config.model.model_dump(exclude={"moe"}) == (
        baseline.model.model_dump(exclude={"moe"})
    )
    assert config.data == baseline.data
    assert config.optim == baseline.optim
    assert config.runtime == baseline.runtime
    assert config.data.autoaugment is bool(suffix)
    assert config.optim.label_smoothing == (0.1 if suffix else 0.0)
    moe = config.model.moe
    if variant == "dense":
        assert moe is None
        actual_experts = actual_top_k = 1
        actual_width = config.model.ffn_hidden_dim
    else:
        assert moe is not None
        assert (moe.num_experts, moe.top_k, moe.expert_hidden_dim) == (
            num_experts,
            top_k,
            expert_hidden_dim,
        )
        assert moe.capacity_factor == 1.25
        assert moe.aux_loss_weight == 0.01
        actual_experts = moe.num_experts
        actual_top_k = moe.top_k
        actual_width = moe.expert_hidden_dim

    # Count only the two FFN weight matrices, not biases or router overhead.
    dense_weights = (
        2
        * baseline.model.d_model
        * baseline.model.ffn_hidden_dim
        * baseline.model.num_layers
    )
    expert_weights = (
        2 * config.model.d_model * actual_width * config.model.num_layers
    )
    assert dense_weights == 1_769_472
    assert actual_experts * expert_weights == total_ratio * dense_weights
    assert actual_top_k * expert_weights == active_ratio * dense_weights


@pytest.mark.parametrize(
    argnames=("variant", "k_target", "learn_k"),
    argvalues=[
        ("softmoe4_k1", 1.0, False),
        ("softmoe4_k1p25", 1.25, False),
        ("softmoe4_k1p25_learn_k", 1.25, True),
    ],
)
def test_soft_family_preserves_aa_settings_and_routing_contract(
    variant: str, k_target: float, learn_k: bool
) -> None:
    baseline = load_config(path=_CONFIGS / "dense-aa.yaml")
    config = load_config(path=_CONFIGS / f"{variant}-aa.yaml")
    assert config.name == f"{variant}_autoaugment_smoothing"
    assert config.seed == baseline.seed
    assert config.model.model_dump(exclude={"moe"}) == (
        baseline.model.model_dump(exclude={"moe"})
    )
    assert config.data == baseline.data
    assert config.optim == baseline.optim
    assert config.runtime == baseline.runtime
    moe = config.model.moe
    assert moe is not None
    assert moe.routing_mode == "soft_moe"
    assert (moe.num_experts, moe.expert_hidden_dim, moe.top_k) == (4, 768, 1)
    assert moe.k_target == k_target
    # Regression: a learned recipe left fixed loads successfully but cannot
    # redistribute the layer budgets.
    assert moe.learn_k is learn_k
    assert moe.capacity_factor == 1.25
    assert moe.aux_loss_weight == 0.0
    assert (moe.alpha_start, moe.alpha_end) == (1.0, 0.1)
    assert (moe.tau, moe.hard_threshold_coeff) == (1.0, 1.25)
    if learn_k:
        assert (
            1 <= k_target < 1 + (moe.num_experts - 1) / config.model.num_layers
        )
    else:
        assert 0 < k_target < moe.num_experts
    dense_weights = (
        2
        * baseline.model.num_layers
        * baseline.model.d_model
        * baseline.model.ffn_hidden_dim
    )
    soft_weights = (
        2
        * config.model.num_layers
        * moe.num_experts
        * config.model.d_model
        * moe.expert_hidden_dim
    )
    assert soft_weights == 7_077_888 == 4 * dense_weights


def test_equal_budget_pair_differs_only_in_name_and_allocation_learning() -> (
    None
):
    fixed = load_config(path=_CONFIGS / "softmoe4_k1p25-aa.yaml")
    learned = load_config(path=_CONFIGS / "softmoe4_k1p25_learn_k-aa.yaml")
    assert fixed.model_dump(
        exclude={"name": True, "model": {"moe": {"learn_k"}}}
    ) == learned.model_dump(
        exclude={"name": True, "model": {"moe": {"learn_k"}}}
    )


@pytest.mark.parametrize(
    argnames=("variant", "learn_k", "parameter_count"),
    argvalues=[
        ("softmoe4_k1p25", False, 8_041_276),
        ("softmoe4_k1p25_learn_k", True, 8_041_282),
    ],
)
def test_soft_parameter_counts_include_router_biases_and_allocation(
    variant: str, learn_k: bool, parameter_count: int
) -> None:
    config = load_config(path=_CONFIGS / f"{variant}-aa.yaml")
    settings = config.model
    moe = settings.moe
    assert moe is not None
    torch.manual_seed(seed=config.seed)
    with torch.device(device="cpu"):
        model = ViT(
            image_size=settings.image_size,
            patch_size=settings.patch_size,
            in_channels=settings.in_channels,
            num_classes=settings.num_classes,
            d_model=settings.d_model,
            num_layers=settings.num_layers,
            num_heads=settings.num_heads,
            ffn_hidden_dim=settings.ffn_hidden_dim,
            dropout=settings.dropout,
            attention_dropout=settings.attention_dropout,
            cls_init_std=settings.cls_init_std,
            num_experts=moe.num_experts,
            expert_hidden_dim=moe.expert_hidden_dim,
            capacity_factor=moe.capacity_factor,
            top_k=moe.top_k,
            k_target=moe.k_target,
            learn_k=moe.learn_k,
            tau=moe.tau,
            hard_threshold_coeff=moe.hard_threshold_coeff,
        )
    dense_ffn = settings.num_layers * (
        2 * settings.d_model * settings.ffn_hidden_dim
        + settings.ffn_hidden_dim
        + settings.d_model
    )
    expert_ffn = (
        settings.num_layers
        * moe.num_experts
        * (
            2 * settings.d_model * moe.expert_hidden_dim
            + moe.expert_hidden_dim
            + settings.d_model
        )
    )
    routers = settings.num_layers * moe.num_experts * (settings.d_model + 1)
    allocation = settings.num_layers if learn_k else 0
    expected = 2_710_948 - dense_ffn + expert_ffn + routers + allocation
    assert expected == parameter_count
    assert sum(parameter.numel() for parameter in model.parameters()) == (
        expected
    )
