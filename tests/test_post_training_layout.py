import ast
from pathlib import Path

_ROOT = Path(__file__).resolve().parents[1]
_SOURCE = _ROOT / "src" / "moe_experiments"


def test_post_training_workflows_are_importable_from_dedicated_packages() -> (
    None
):
    from moe_experiments.evaluation.inference import prepare_inference
    from moe_experiments.evaluation.staged import (
        evaluate,
        recover_evaluation,
    )
    from moe_experiments.routing.capture import capture_routing

    assert (
        prepare_inference.__module__ == "moe_experiments.evaluation.inference"
    )
    assert evaluate.__module__ == "moe_experiments.evaluation.staged"
    assert recover_evaluation.__module__ == "moe_experiments.evaluation.staged"
    assert capture_routing.__module__ == "moe_experiments.routing.capture"


def test_training_build_does_not_depend_on_publication() -> None:
    path = _SOURCE / "training" / "build.py"
    tree = ast.parse(source=path.read_text(encoding="utf-8"))
    imports = {
        alias.name
        for node in ast.walk(tree)
        if isinstance(node, ast.ImportFrom) and node.module is not None
        for alias in node.names
    }

    assert "PublishedTraining" not in imports
    assert not any(
        node.module == "moe_experiments.training.publication"
        for node in ast.walk(tree)
        if isinstance(node, ast.ImportFrom)
    )


def test_post_training_files_are_not_retained_in_training() -> None:
    training = _SOURCE / "training"

    assert not (training / "staged_evaluation.py").exists()
    assert not (training / "_evaluation_eligibility.py").exists()
    assert not (training / "routing_capture.py").exists()
    assert not (training / "_routing_trace.py").exists()
    assert "def prepare_inference" not in (training / "build.py").read_text(
        encoding="utf-8"
    )
