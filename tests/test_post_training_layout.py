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


def test_checkpoint_and_publication_helpers_are_consolidated() -> None:
    assert (_TRAINING / "checkpoints.py").is_file()
    assert (_TRAINING / "published.py").is_file()
    assert not (_TRAINING / "_checkpoint_format.py").exists()
    assert not (_TRAINING / "_checkpoint_evidence.py").exists()
    assert not (_TRAINING / "_publication_manifest.py").exists()

    for path in _TRAINING.rglob(pattern="*.py"):
        imports = _imports(path=path)
        assert "moe_experiments.training._checkpoint_format" not in imports
        assert "moe_experiments.training._checkpoint_evidence" not in imports
        assert "moe_experiments.training._publication_manifest" not in imports
        assert not any(
            name.endswith("._local_training_run") for name in imports
        )


def test_read_only_publication_consumers_avoid_write_side_module() -> None:
    expected = {
        "moe_experiments.training.published.PublishedTraining",
        "moe_experiments.training.published.verify_published_training",
    }
    for relative in (
        Path("evaluation/inference.py"),
        Path("evaluation/staged.py"),
        Path("routing/capture.py"),
        Path("training/entrypoint.py"),
    ):
        imports = _imports(path=_TRAINING.parents[0] / relative)
        if relative.name == "inference.py":
            assert expected & imports == {
                "moe_experiments.training.published.PublishedTraining"
            }
        elif relative.as_posix() == "training/entrypoint.py":
            assert (
                "moe_experiments.training.published.verify_published_training"
                in imports
            )
        else:
            assert expected <= imports

        publication = "moe_experiments.training.publication"
        if relative.as_posix() == "training/entrypoint.py":
            assert not any(
                name
                in {
                    f"{publication}.PublishedTraining",
                    f"{publication}.verify_published_training",
                }
                for name in imports
            )
        else:
            assert not any(
                name == publication or name.startswith(f"{publication}.")
                for name in imports
            )
