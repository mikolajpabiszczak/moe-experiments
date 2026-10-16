import re
import subprocess
from pathlib import Path

import pytest
import torch
import yaml
from mlflow.tracking.client import MlflowClient

from moe_experiments.config.experiment import ExperimentConfig
from tests.training.test_tracking import (
    capture_sqlalchemy_deprecation as capture_sqlalchemy_deprecation,
)

_ROOT: Path = Path(__file__).resolve().parents[2]


def test_evaluate_defaults_resolve_original_artifact_read_only(
    tmp_path: Path,
) -> None:
    database = tmp_path / "tracking" / "mlflow.db"
    database.parent.mkdir()
    client = MlflowClient(tracking_uri=f"sqlite:///{database}")
    experiment_id = client.create_experiment(
        name="resolver", artifact_location=(tmp_path / "artifacts").as_uri()
    )
    run = client.create_run(experiment_id=experiment_id)
    original = (
        _ROOT / "models" / tmp_path.name / "model with spaces" / "best.ckpt"
    )
    config = ExperimentConfig.model_validate(
        obj={
            "name": "not-the-directory",
            "seed": 7,
            "optim": {"epochs": 1, "warmup_epochs": 0},
        }
    )
    client.log_dict(
        run_id=run.info.run_id,
        dictionary=config.model_dump(mode="json"),
        artifact_file="config/resolved.json",
    )
    checkpoint = tmp_path / "best.ckpt"
    score = torch.tensor(data=0.5)
    torch.save(
        obj={
            "epoch": 0,
            "global_step": 1,
            "optimizer_states": [{}],
            "lr_schedulers": [{}],
            "state_dict": {},
            "callbacks": {
                "selection": {
                    "monitor": "val_accuracy",
                    "best_model_path": str(object=original),
                    "best_model_score": score,
                    "best_k_models": {str(object=original): score},
                }
            },
        },
        f=checkpoint,
    )
    metadata = tmp_path / "metadata.yaml"
    metadata.write_text(
        data=yaml.safe_dump(
            data={
                "original_filename": "best.ckpt",
                "score": 0.5,
                "Checkpoint": {
                    "monitor": "val_accuracy",
                    "mode": "max",
                    "save_last": False,
                    "save_top_k": 1,
                    "save_weights_only": False,
                    "_every_n_train_steps": 0,
                },
            }
        ),
        encoding="utf-8",
    )
    for artifact in (checkpoint, metadata):
        client.log_artifact(
            run_id=run.info.run_id,
            local_path=str(object=artifact),
            artifact_path="best",
        )
    client.log_metric(
        run_id=run.info.run_id, key="val_accuracy", value=0.5, step=0
    )
    client.set_terminated(run_id=run.info.run_id, status="FINISHED")
    arguments = [
        "task",
        "--taskfile",
        str(object=_ROOT / "Taskfile.yml"),
        "--dry",
        "evaluate",
        f"RUN_ID={run.info.run_id}",
        f"TRACKING_DIR={database.parent}",
    ]
    first = subprocess.run(
        args=arguments,
        cwd=tmp_path,
        capture_output=True,
        text=True,
        check=False,
    )
    assert first.returncode == 0, first.stderr
    text = first.stdout + first.stderr
    expected = original.parent / "test.json"
    assert f'--output "{expected}"' in text
    assert '--root "data/cifar100"' in text
    assert '--checkpoint-artifact "best/best.ckpt"' in text
    label = re.search(pattern=r"evaluate:[0-9a-f]{64}", string=text)
    assert label is not None
    assert not original.parent.exists()
    assert (
        "evaluation_run_id"
        not in client.get_run(run_id=run.info.run_id).data.tags
    )
    # Freshness resolution must also work after a successful reservation.
    client.set_tag(
        run_id=run.info.run_id, key="evaluation_run_id", value="reserved"
    )
    second = subprocess.run(
        args=arguments,
        cwd=tmp_path,
        capture_output=True,
        text=True,
        check=False,
    )
    assert second.returncode == 0, second.stderr
    assert label.group() in second.stdout + second.stderr
    override = subprocess.run(
        args=[*arguments, "DIR=explicit directory"],
        cwd=tmp_path,
        capture_output=True,
        text=True,
        check=False,
    )
    assert override.returncode == 0, override.stderr
    assert (
        '--output "explicit directory/test.json"'
        in override.stdout + override.stderr
    )
    assert label.group() not in override.stdout + override.stderr


def test_evaluate_task_declares_explicit_inputs_and_no_unsafe_dependencies(
    tmp_path: Path,
) -> None:
    definition = yaml.safe_load(
        stream=(_ROOT / "Taskfile.yml").read_text(encoding="utf-8")
    )
    evaluate = definition["tasks"]["evaluate"]
    resolver = evaluate["vars"]["OUTPUT"]["sh"]
    assert "uv run moe-experiments evaluate" in resolver
    assert "--resolve-output" in resolver
    assert evaluate["method"] == "checksum"
    assert evaluate["generates"] == ["{{.OUTPUT}}"]
    assert not evaluate.get("deps")
    assert "{{.TRACKING_DIR}}/mlflow.db" not in evaluate["sources"]
    for variable in (
        "RUN_ID",
        "CHECKPOINT_ARTIFACT",
        "OUTPUT",
        "TRACKING_DIR",
    ):
        assert f".{variable}" in evaluate["label"]
    assert "sha256sum" in evaluate["label"]
    assert set(evaluate["requires"]["vars"]) == {"RUN_ID"}
    for path in (
        "{{.ROOT}}/cifar-100-python/test",
        "{{.ROOT}}/cifar-100-python/meta",
    ):
        assert path in evaluate["sources"]
    result = subprocess.run(
        args=[
            "task",
            "--taskfile",
            str(object=_ROOT / "Taskfile.yml"),
            "--dry",
            "evaluate",
            "RUN_ID=training-run",
            "CHECKPOINT_ARTIFACT=best model/best model.ckpt",
            f"ROOT={tmp_path / 'data files'}",
            f"OUTPUT={tmp_path / 'test results.json'}",
            "DIR=ignored directory",
            f"TRACKING_DIR={tmp_path / 'tracking files'}",
        ],
        cwd=tmp_path,
        capture_output=True,
        text=True,
        check=False,
    )
    assert result.returncode == 0, result.stderr
    output = result.stdout + result.stderr
    assert "uv run moe-experiments evaluate" in output
    assert re.search(pattern=r"evaluate:[0-9a-f]{64}", string=output)
    assert '--checkpoint-artifact "best model/best model.ckpt"' in output
    assert f'--output "{tmp_path / "test results.json"}"' in output
    assert f'--root "{tmp_path / "data files"}"' in output
    for forbidden in (
        "uv run moe-experiments train",
        "uv run moe-experiments data split",
        "uv run moe-experiments data download",
        "uv run python -m moe_experiments",
    ):
        assert forbidden not in output


@pytest.mark.parametrize("missing", ["RUN_ID"])
def test_evaluate_task_requires_each_stage_input(
    tmp_path: Path, missing: str
) -> None:
    inputs = {
        "RUN_ID": "training-run",
        "CHECKPOINT_ARTIFACT": "best/best.ckpt",
        "ROOT": str(object=tmp_path / "data"),
        "OUTPUT": str(object=tmp_path / "results.json"),
    }
    result = subprocess.run(
        args=[
            "task",
            "--taskfile",
            str(object=_ROOT / "Taskfile.yml"),
            "--dry",
            "evaluate",
            *(
                f"{key}={value}"
                for key, value in inputs.items()
                if key != missing
            ),
        ],
        cwd=tmp_path,
        capture_output=True,
        text=True,
        check=False,
    )
    assert result.returncode != 0
    assert missing in result.stderr


def test_forced_evaluate_task_cannot_overwrite_existing_result(
    tmp_path: Path,
) -> None:
    output = tmp_path / "test.json"
    output.write_text(data="preserve", encoding="utf-8")
    result = subprocess.run(
        args=[
            "task",
            "--taskfile",
            str(object=_ROOT / "Taskfile.yml"),
            "--force",
            "evaluate",
            "RUN_ID=source",
            "CHECKPOINT_ARTIFACT=best/best.ckpt",
            f"ROOT={tmp_path / 'missing dataset'}",
            f"OUTPUT={output}",
            f"TRACKING_DIR={tmp_path / 'missing tracking'}",
        ],
        cwd=tmp_path,
        capture_output=True,
        text=True,
        check=False,
    )
    assert result.returncode != 0
    assert "FileExistsError" in result.stderr
    assert output.read_text(encoding="utf-8") == "preserve"
    assert not (tmp_path / "missing tracking").exists()
    assert not (tmp_path / "missing dataset").exists()
