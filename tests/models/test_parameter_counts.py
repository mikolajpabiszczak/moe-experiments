import pytest
import torch
from torch import nn

from moe_experiments.models.ffn import DenseFFN
from moe_experiments.models.transformer_block import TransformerBlock
from moe_experiments.models.vit import ViT


def parameter_count(module: nn.Module) -> int:
    return sum(parameter.numel() for parameter in module.parameters())


def assert_linear_counts(
    layer: nn.Linear, in_features: int, out_features: int
) -> None:
    assert layer.weight.numel() == in_features * out_features
    assert layer.bias is not None
    assert layer.bias.numel() == out_features
    assert parameter_count(module=layer) == (
        in_features * out_features + out_features
    )


@pytest.mark.parametrize(
    argnames=(
        "image_size",
        "patch_size",
        "in_channels",
        "num_classes",
        "d_model",
        "num_layers",
        "num_heads",
        "ffn_hidden_dim",
        "expected_groups",
        "expected_total",
        "expected_ffn_weights",
    ),
    argvalues=[
        (
            4,
            2,
            1,
            3,
            4,
            2,
            2,
            7,
            {
                "attention": 160,
                "ffn": 134,
                "block_norms": 32,
                "patch_projection": 20,
                "cls": 4,
                "positions": 20,
                "final_norm": 8,
                "classifier": 15,
            },
            393,
            112,
        ),
        (
            32,
            4,
            3,
            100,
            192,
            6,
            3,
            768,
            {
                "attention": 889344,
                "ffn": 1775232,
                "block_norms": 4608,
                "patch_projection": 9408,
                "cls": 192,
                "positions": 12480,
                "final_norm": 384,
                "classifier": 19300,
            },
            2710948,
            1769472,
        ),
    ],
    ids=["small", "tiny-baseline"],
)
def test_exact_parameter_breakdown(
    device: torch.device,
    image_size: int,
    patch_size: int,
    in_channels: int,
    num_classes: int,
    d_model: int,
    num_layers: int,
    num_heads: int,
    ffn_hidden_dim: int,
    expected_groups: dict[str, int],
    expected_total: int,
    expected_ffn_weights: int,
) -> None:
    torch.manual_seed(seed=0)
    with device:
        model = ViT(
            image_size=image_size,
            patch_size=patch_size,
            in_channels=in_channels,
            num_classes=num_classes,
            d_model=d_model,
            num_layers=num_layers,
            num_heads=num_heads,
            ffn_hidden_dim=ffn_hidden_dim,
            dropout=0.0,
            attention_dropout=0.0,
            cls_init_std=0.02,
        )

    assert len(model.blocks) == num_layers
    blocks: list[TransformerBlock] = []
    ffns: list[DenseFFN] = []
    for block in model.blocks:
        assert isinstance(block, TransformerBlock)
        blocks.append(block)
        ffn = block.ffn
        assert isinstance(ffn, DenseFFN)
        ffns.append(ffn)
        assert_linear_counts(
            layer=block.attention.qkv,
            in_features=d_model,
            out_features=3 * d_model,
        )
        assert_linear_counts(
            layer=block.attention.proj,
            in_features=d_model,
            out_features=d_model,
        )
        assert parameter_count(module=block.attention) == (
            4 * d_model**2 + 4 * d_model
        )
        assert_linear_counts(
            layer=ffn.fc1,
            in_features=d_model,
            out_features=ffn_hidden_dim,
        )
        assert_linear_counts(
            layer=ffn.fc2,
            in_features=ffn_hidden_dim,
            out_features=d_model,
        )
        assert parameter_count(module=ffn) == (
            2 * d_model * ffn_hidden_dim + ffn_hidden_dim + d_model
        )
        for norm in (block.norm1, block.norm2):
            assert norm.weight.numel() == d_model
            assert norm.bias.numel() == d_model
            assert parameter_count(module=norm) == 2 * d_model

    projection = model.embedding.patch_embedding.proj
    assert projection.weight.numel() == d_model * in_channels * patch_size**2
    assert projection.bias is not None
    assert projection.bias.numel() == d_model
    assert model.embedding.cls_token.numel() == d_model
    assert model.embedding.position_embedding.numel() == (
        ((image_size // patch_size) ** 2 + 1) * d_model
    )
    assert model.norm.weight.numel() == d_model
    assert model.norm.bias.numel() == d_model
    assert_linear_counts(
        layer=model.head, in_features=d_model, out_features=num_classes
    )

    groups = {
        "attention": sum(
            parameter_count(module=block.attention) for block in blocks
        ),
        "ffn": sum(parameter_count(module=ffn) for ffn in ffns),
        "block_norms": sum(
            parameter_count(module=norm)
            for block in blocks
            for norm in (block.norm1, block.norm2)
        ),
        "patch_projection": parameter_count(module=projection),
        "cls": model.embedding.cls_token.numel(),
        "positions": model.embedding.position_embedding.numel(),
        "final_norm": parameter_count(module=model.norm),
        "classifier": parameter_count(module=model.head),
    }
    assert groups == expected_groups
    assert sum(groups.values()) == expected_total
    assert parameter_count(module=model) == expected_total
    assert (
        sum(ffn.fc1.weight.numel() + ffn.fc2.weight.numel() for ffn in ffns)
        == expected_ffn_weights
    )
    assert all(parameter.requires_grad for parameter in model.parameters())

    model.eval()
    images = torch.randn(
        size=(1, in_channels, image_size, image_size), device=device
    )
    with torch.no_grad():
        logits = model(x=images)

    assert logits.shape == (1, num_classes)
    assert torch.isfinite(input=logits).all()
