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
                parts = package.split(".")
                base = parts[: max(0, len(parts) - node.level + 1)]
                module = (
                    ".".join([*base, node.module])
                    if node.module
                    else ".".join(base)
                )
            else:
                module = node.module or ""
            names.add(module)
            names.update(
                f"{module}.{alias.name}" if module else alias.name
                for alias in node.names
            )
    return names


def test_relative_imports_resolve_to_full_modules(tmp_path: Path) -> None:
    cases = (
        (
            "from .publication import PublishedTraining",
            "moe_experiments.training.publication.PublishedTraining",
        ),
        ("from .. import evaluation", "moe_experiments.evaluation"),
        ("from ..routing import capture", "moe_experiments.routing.capture"),
    )

    for index, (source, expected) in enumerate(cases):
        path = tmp_path / f"case_{index}.py"
        path.write_text(data=source, encoding="utf-8")

        assert expected in _imports(path=path)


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
