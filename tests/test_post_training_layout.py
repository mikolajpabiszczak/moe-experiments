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

    assert callable(prepare_inference)
    assert callable(evaluate)
    assert callable(recover_evaluation)
    assert callable(capture_routing)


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
