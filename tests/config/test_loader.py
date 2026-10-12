from pathlib import Path

import pytest
import yaml
from pydantic import ValidationError
from yaml.constructor import ConstructorError

from moe_experiments.config.experiment import ExperimentConfig
from moe_experiments.config.loader import load_config


@pytest.mark.parametrize(argnames="enabled", argvalues=[None, False, True])
def test_autoaugment_yaml_json_roundtrip(
    tmp_path: Path, enabled: bool | None
) -> None:
    data = {} if enabled is None else {"autoaugment": enabled}
    path = tmp_path / "autoaugment.yaml"
    path.write_text(
        data=yaml.safe_dump(
            data={"name": "autoaugment", "seed": 0, "data": data}
        ),
        encoding="utf-8",
    )
    config = load_config(path=path)
    assert config.data.autoaugment is (False if enabled is None else enabled)
    assert (
        ExperimentConfig.model_validate_json(
            json_data=config.model_dump_json()
        )
        == config
    )


@pytest.mark.parametrize(argnames="epsilon", argvalues=[0.0, 0.1, 1.0])
def test_smoothing_yaml_json_roundtrip(tmp_path: Path, epsilon: float) -> None:
    path = tmp_path / "smoothing.yaml"
    path.write_text(
        data=yaml.safe_dump(
            data={
                "name": "smoothing",
                "seed": 0,
                "optim": {"label_smoothing": epsilon},
            }
        ),
        encoding="utf-8",
    )
    config = load_config(path=path)
    assert config.optim.label_smoothing == epsilon
    assert (
        ExperimentConfig.model_validate_json(
            json_data=config.model_dump_json()
        )
        == config
    )


def test_old_saved_config_defaults_smoothing_to_zero(tmp_path: Path) -> None:
    config = ExperimentConfig(name="old", seed=0).model_dump(mode="json")
    del config["optim"]["label_smoothing"]
    path = tmp_path / "old.yaml"
    path.write_text(data=yaml.safe_dump(data=config), encoding="utf-8")
    assert load_config(path=path).optim.label_smoothing == 0.0


@pytest.mark.parametrize(
    argnames="value",
    argvalues=[-0.1, 1.1, float("nan"), float("inf"), True, "0.1", None],
)
def test_yaml_rejects_invalid_smoothing(tmp_path: Path, value: object) -> None:
    path = tmp_path / "invalid-smoothing.yaml"
    path.write_text(
        data=yaml.safe_dump(
            data={
                "name": "invalid",
                "seed": 0,
                "optim": {"label_smoothing": value},
            }
        ),
        encoding="utf-8",
    )
    with pytest.raises(
        expected_exception=ValidationError, match="label_smoothing"
    ):
        load_config(path=path)


@pytest.fixture
def complete_config_path(tmp_path: Path) -> Path:
    path = tmp_path / "complete.yaml"
    path.write_text(
        data="""name: dense
seed: 1
model:
  image_size: 32
  patch_size: 4
  in_channels: 3
  num_classes: 100
  d_model: 192
  num_layers: 6
  num_heads: 3
  ffn_hidden_dim: 768
  dropout: 0.0
  attention_dropout: 0.0
  cls_init_std: 0.02
  moe: null
data:
  dataset: cifar100
  crop_padding: 4
  horizontal_flip_prob: 0.5
  num_workers: 0
  pin_memory: false
  train_drop_last: true
  split_seed: 42
  train_size: 45000
  val_size: 5000
  batch_size: 128
optim:
  optimizer:
    name: adamw
    lr: 0.0003
    weight_decay: 0.05
    betas: [0.9, 0.999]
    eps: 0.00000001
  epochs: 200
  warmup_epochs: 10
  min_lr: 0.000001
  gradient_clip_val: 1.0
  accumulate_grad_batches: 1
runtime:
  device: cpu
  precision: 32-true
  log_every_n_steps: 50
  limit_train_batches: null
  limit_val_batches: null
""",
        encoding="utf-8",
    )
    return path


def test_load_complete_yaml_matches_expected_settings(
    complete_config_path: Path,
) -> None:
    config = load_config(path=complete_config_path)

    assert config.model_dump(mode="json") == {
        "name": "dense",
        "seed": 1,
        "model": {
            "image_size": 32,
            "patch_size": 4,
            "in_channels": 3,
            "num_classes": 100,
            "d_model": 192,
            "num_layers": 6,
            "num_heads": 3,
            "ffn_hidden_dim": 768,
            "dropout": 0.0,
            "attention_dropout": 0.0,
            "cls_init_std": 0.02,
            "moe": None,
        },
        "data": {
            "dataset": "cifar100",
            "crop_padding": 4,
            "horizontal_flip_prob": 0.5,
            "autoaugment": False,
            "num_workers": 0,
            "pin_memory": False,
            "train_drop_last": True,
            "split_seed": 42,
            "train_size": 45000,
            "val_size": 5000,
            "batch_size": 128,
        },
        "optim": {
            "optimizer": {
                "name": "adamw",
                "lr": 0.0003,
                "weight_decay": 0.05,
                "betas": [0.9, 0.999],
                "eps": 0.00000001,
            },
            "label_smoothing": 0.0,
            "epochs": 200,
            "warmup_epochs": 10,
            "min_lr": 0.000001,
            "gradient_clip_val": 1.0,
            "accumulate_grad_batches": 1,
        },
        "runtime": {
            "device": "cpu",
            "precision": "32-true",
            "log_every_n_steps": 50,
            "limit_train_batches": None,
            "limit_val_batches": None,
        },
    }


def test_complete_yaml_load_preserves_explicit_settings(
    complete_config_path: Path,
) -> None:
    with complete_config_path.open(encoding="utf-8") as stream:
        values = yaml.safe_load(stream=stream)
    resolved = load_config(path=complete_config_path).model_dump(mode="json")

    values["optim"]["label_smoothing"] = 0.0
    values["data"]["autoaugment"] = False
    assert values == resolved


def test_load_partial_config_uses_defaults(tmp_path: Path) -> None:
    path = tmp_path / "partial.yaml"
    path.write_text(data="name: smoke\nseed: 2\n", encoding="utf-8")

    config = load_config(path=path)

    assert config.name == "smoke"
    assert config.seed == 2
    assert config.model.d_model == 192
    assert config.data.batch_size == 128
    assert config.data.split_seed == 42
    assert config.optim.optimizer.betas == (0.9, 0.999)
    assert config.runtime.device == "cpu"
    assert config.runtime.limit_train_batches is None
    assert config.runtime.limit_val_batches is None


@pytest.mark.parametrize(
    argnames="use_moe", argvalues=[False, True], ids=["dense", "moe"]
)
def test_yaml_round_trip_preserves_resolved_config(
    tmp_path: Path, use_moe: bool, complete_config_path: Path
) -> None:
    if use_moe:
        original = ExperimentConfig.model_validate(
            obj={
                "name": "small-moe",
                "seed": 3,
                "model": {
                    "image_size": 16,
                    "patch_size": 4,
                    "d_model": 8,
                    "num_heads": 2,
                    "num_layers": 1,
                    "ffn_hidden_dim": 16,
                    "moe": {
                        "num_experts": 4,
                        "expert_hidden_dim": 4,
                        "top_k": 2,
                        "capacity_factor": 1.5,
                        "aux_loss_weight": 0.02,
                    },
                },
                "data": {
                    "batch_size": 16,
                    "dataset": "cifar100",
                    "crop_padding": 0,
                    "horizontal_flip_prob": 1.0,
                    "num_workers": 1,
                    "pin_memory": True,
                    "train_drop_last": False,
                },
                "optim": {
                    "optimizer": {"lr": 0.001, "betas": [0.8, 0.99]},
                    "epochs": 2,
                    "warmup_epochs": 0,
                    "min_lr": 0.0,
                    "accumulate_grad_batches": 8,
                },
                "runtime": {
                    "device": "cuda",
                    "precision": "32-true",
                    "log_every_n_steps": 1,
                    "limit_train_batches": 3,
                    "limit_val_batches": 2,
                },
            }
        )
    else:
        original = load_config(path=complete_config_path)
    resolved = original.model_dump(mode="json")
    path = tmp_path / "resolved.yaml"
    path.write_text(data=yaml.safe_dump(data=resolved), encoding="utf-8")

    restored = load_config(path=path)

    assert restored == original
    assert restored.model_dump(mode="json") == resolved
    assert restored.optim.optimizer.betas == original.optim.optimizer.betas


@pytest.mark.parametrize(
    argnames="contents",
    argvalues=["", "# empty\n", "null\n", "[]\n", "- name: dense\n", "42\n"],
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
        "name: dense\nseed: 1\nmodel:\n  d_model: 256\n  d_model: 128\n",
        (
            "name: dense\nseed: 1\noptim:\n  optimizer:\n"
            "    lr: 0.0003\n    lr: 0.001\n"
        ),
    ],
    ids=["root", "quoted-key", "model", "optimizer"],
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
        ("name: dense\n", "seed"),
        ("name: dense\nseed: true\n", "seed"),
        ("name: dense\nseed: 1\nunknown: 1\n", "unknown"),
        ("name: dense\nseed: 1\nmodel:\n  num_heads: 7\n", "model"),
        ("name: dense\nseed: 1\ndata:\n  batch_size: 0\n", "data"),
        ("name: dense\nseed: 1\noptim:\n  warmup_epochs: 200\n", "optim"),
        ("name: dense\nseed: 1\nruntime:\n  device: auto\n", "runtime"),
        (
            "name: dense\nseed: 1\nruntime:\n  limit_val_batches: 1.0\n",
            "limit_val_batches",
        ),
        (
            "name: dense\nseed: 1\noptim:\n  optimizer:\n    name: muon\n",
            "optimizer",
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
