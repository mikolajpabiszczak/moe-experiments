from pathlib import Path

import pytest

from moe_experiments.config.loader import load_config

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
