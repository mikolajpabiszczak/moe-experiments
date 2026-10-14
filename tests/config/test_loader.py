from pathlib import Path

import pytest
import yaml
from pydantic import ValidationError
from yaml.constructor import ConstructorError

from moe_experiments.config.experiment import ExperimentConfig
from moe_experiments.config.loader import load_config


@pytest.fixture
def complete_values() -> dict[str, object]:
    return {
        "name": "nondefault settings",
        "seed": 3,
        "model": {
            "image_size": 16,
            "patch_size": 2,
            "in_channels": 1,
            "num_classes": 5,
            "d_model": 12,
            "num_layers": 2,
            "num_heads": 4,
            "ffn_hidden_dim": 24,
            "dropout": 0.2,
            "attention_dropout": 0.1,
            "cls_init_std": 0.1,
            "moe": None,
        },
        "data": {
            "dataset": "cifar100",
            "train_size": 40000,
            "val_size": 10000,
            "batch_size": 16,
            "split_seed": 43,
            "crop_padding": 0,
            "horizontal_flip_prob": 1.0,
            "autoaugment": True,
            "num_workers": 1,
            "pin_memory": True,
            "train_drop_last": False,
        },
        "optim": {
            "optimizer": {
                "name": "adamw",
                "lr": 0.001,
                "weight_decay": 0.0,
                "betas": [0.8, 0.99],
                "eps": 0.00001,
            },
            "epochs": 3,
            "label_smoothing": 0.1,
            "warmup_epochs": 1,
            "min_lr": 0.0,
            "gradient_clip_val": 0.5,
            "accumulate_grad_batches": 2,
        },
        "runtime": {
            "device": "cuda",
            "precision": "32-true",
            "log_every_n_steps": 1,
            "limit_train_batches": 3,
            "limit_val_batches": 2,
        },
    }


@pytest.mark.parametrize(
    argnames="use_moe", argvalues=["dense", "top_k", "fixed", "learned"]
)
def test_load_preserves_nondefault_settings_and_round_trip(
    tmp_path: Path, complete_values: dict[str, object], use_moe: str
) -> None:
    if use_moe != "dense":
        model = complete_values["model"]
        assert isinstance(model, dict)
        model["moe"] = {
            "num_experts": 4,
            "expert_hidden_dim": 6,
            "top_k": 2 if use_moe == "top_k" else 1,
            "capacity_factor": 0.75,
            "aux_loss_weight": 0.02,
            "routing_mode": "top_k" if use_moe == "top_k" else "soft_moe",
            "k_target": None if use_moe == "top_k" else 1.5,
            "alpha_start": None if use_moe == "top_k" else 2.0,
            "alpha_end": None if use_moe == "top_k" else 1.0,
            "tau": None if use_moe == "top_k" else 0.0,
            "hard_threshold_coeff": None if use_moe == "top_k" else 1.0,
            "learn_k": use_moe == "learned",
        }
    path = tmp_path / "recipe.yaml"
    path.write_text(
        data=yaml.safe_dump(data=complete_values), encoding="utf-8"
    )

    config = load_config(path=path)

    assert config.model_dump(mode="json") == complete_values
    assert config.optim.optimizer.betas == (0.8, 0.99)
    resolved = tmp_path / "resolved.yaml"
    resolved.write_text(
        data=yaml.safe_dump(data=config.model_dump(mode="json")),
        encoding="utf-8",
    )
    assert load_config(path=resolved) == config
    assert (
        ExperimentConfig.model_validate_json(
            json_data=config.model_dump_json()
        )
        == config
    )


def test_load_partial_config_uses_defaults(tmp_path: Path) -> None:
    path = tmp_path / "partial.yaml"
    path.write_text(data="name: smoke\nseed: 2\n", encoding="utf-8")

    config = load_config(path=path)

    assert config.name == "smoke"
    assert config.seed == 2
    assert config.model.d_model == 192
    assert config.model.moe is None
    assert config.data.batch_size == 128
    assert config.data.split_seed == 42
    assert config.optim.optimizer.betas == (0.9, 0.999)
    assert config.runtime.device == "cpu"
    assert config.runtime.limit_train_batches is None
    assert config.runtime.limit_val_batches is None


def test_old_saved_config_defaults_new_fields(
    tmp_path: Path, complete_values: dict[str, object]
) -> None:
    data = complete_values["data"]
    optim = complete_values["optim"]
    assert isinstance(data, dict)
    assert isinstance(optim, dict)
    del data["autoaugment"]
    del optim["label_smoothing"]
    model = complete_values["model"]
    assert isinstance(model, dict)
    model["moe"] = {"num_experts": 4, "expert_hidden_dim": 16}
    path = tmp_path / "old.yaml"
    path.write_text(
        data=yaml.safe_dump(data=complete_values), encoding="utf-8"
    )

    config = load_config(path=path)

    assert config.data.autoaugment is False
    assert config.optim.label_smoothing == 0.0
    assert config.data.batch_size == 16
    assert config.optim.optimizer.lr == 0.001
    assert config.model.moe is not None
    assert config.model.moe.routing_mode == "top_k"
    assert config.model.moe.k_target is None
    assert config.model.moe.learn_k is False


@pytest.mark.parametrize(
    argnames="contents", argvalues=["", "null\n", "[]\n", "42\n"]
)
def test_load_rejects_non_mapping_documents(
    tmp_path: Path, contents: str
) -> None:
    path = tmp_path / "non_mapping.yaml"
    path.write_text(data=contents, encoding="utf-8")

    with pytest.raises(expected_exception=ValueError, match="mapping"):
        load_config(path=path)


@pytest.mark.parametrize(
    argnames="contents",
    argvalues=[
        "name: dense\nseed: [\n",
        "name: dense\nseed: 1\n---\nname: second\nseed: 2\n",
        "name: dense\nseed: !!python/tuple [1, 2]\n",
        "!!map []\n",
        "? [name]\n: dense\nseed: 1\n",
        "<<: {name: dense, seed: 1}\n",
    ],
    ids=[
        "malformed",
        "multiple-documents",
        "unsafe-tag",
        "invalid-map-tag",
        "unhashable-key",
        "merge-inheritance",
    ],
)
def test_load_preserves_yaml_errors(tmp_path: Path, contents: str) -> None:
    path = tmp_path / "invalid.yaml"
    path.write_text(data=contents, encoding="utf-8")

    with pytest.raises(expected_exception=yaml.YAMLError):
        load_config(path=path)


@pytest.mark.parametrize(
    argnames="contents",
    argvalues=[
        "name: dense\nseed: 1\nseed: 2\n",
        'name: dense\nseed: 1\n"seed": 2\n',
        (
            "name: dense\nseed: 1\noptim:\n  optimizer:\n"
            "    lr: 0.0003\n    lr: 0.001\n"
        ),
    ],
    ids=["root", "quoted-key", "nested-optimizer"],
)
def test_load_rejects_duplicate_mapping_keys(
    tmp_path: Path, contents: str
) -> None:
    path = tmp_path / "duplicate.yaml"
    path.write_text(data=contents, encoding="utf-8")

    with pytest.raises(
        expected_exception=ConstructorError, match="duplicate"
    ) as error:
        load_config(path=path)

    assert error.value.problem_mark is not None


@pytest.mark.parametrize(
    argnames=("contents", "field"),
    argvalues=[
        ("seed: 1\n", "name"),
        ("name: dense\nseed: 1\nunknown: 1\n", "unknown"),
        (
            "name: dense\nseed: 1\nruntime:\n  limit_val_batches: 1.0\n",
            "limit_val_batches",
        ),
        (
            "name: dense\nseed: 1\noptim:\n  optimizer:\n    lr: 3e-4\n",
            "lr",
        ),
    ],
)
def test_load_preserves_validation_errors(
    tmp_path: Path, contents: str, field: str
) -> None:
    path = tmp_path / "invalid_settings.yaml"
    path.write_text(data=contents, encoding="utf-8")

    with pytest.raises(expected_exception=ValidationError, match=field):
        load_config(path=path)


def test_load_preserves_missing_file_error(tmp_path: Path) -> None:
    with pytest.raises(expected_exception=FileNotFoundError):
        load_config(path=tmp_path / "missing.yaml")


def test_load_preserves_directory_error(tmp_path: Path) -> None:
    with pytest.raises(expected_exception=IsADirectoryError):
        load_config(path=tmp_path)


def test_load_preserves_utf8_decoding_error(tmp_path: Path) -> None:
    path = tmp_path / "invalid_encoding.yaml"
    path.write_bytes(data=b"\xff")

    with pytest.raises(expected_exception=UnicodeDecodeError):
        load_config(path=path)
