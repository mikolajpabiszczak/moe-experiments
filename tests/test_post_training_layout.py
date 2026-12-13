import ast
from pathlib import Path

_TRAINING = (
    Path(__file__).resolve().parents[1]
    / "src"
    / "moe_experiments"
    / "training"
)


def _imports(*, path: Path) -> set[str]:
    tree = ast.parse(source=path.read_text(encoding="utf-8"))
    package = "moe_experiments.training"
    names: set[str] = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            names.update(alias.name for alias in node.names)
        elif isinstance(node, ast.ImportFrom):
            if node.level:
                parts = package.split(".")[: 1 - node.level]
                module = (
                    ".".join([*parts, node.module]) if node.module else package
                )
            else:
                module = node.module or ""
            names.add(module)
            names.update(
                f"{module}.{alias.name}" if module else alias.name
                for alias in node.names
            )
    return names


def test_training_dependencies_point_toward_training_artifacts() -> None:
    post_training = (
        "moe_experiments.evaluation",
        "moe_experiments.routing",
    )
    for path in _TRAINING.rglob(pattern="*.py"):
        imports = _imports(path=path)
        assert not any(
            name == prefix or name.startswith(f"{prefix}.")
            for name in imports
            for prefix in post_training
        ), path

    publication = "moe_experiments.training.publication"
    assert not any(
        name == publication or name.startswith(f"{publication}.")
        for name in _imports(path=_TRAINING / "build.py")
    )
