from collections.abc import Hashable
from pathlib import Path
from typing import override

import yaml
from yaml.constructor import ConstructorError

from moe_experiments.config.experiment import ExperimentConfig


class _ConfigLoader(yaml.SafeLoader):
    """Load safe YAML without duplicate mapping keys or merge inheritance."""

    @override
    def construct_mapping(
        self, node: yaml.Node, deep: bool = False
    ) -> dict[object, object]:
        """Check mapping keys before delegating to safe YAML construction.

        Args:
            node: YAML node to construct as a mapping.
            deep: Whether to fully construct nested objects immediately.

        Returns:
            The safely constructed mapping.

        Raises:
            ConstructorError: If the node is not a mapping or a key is
                unhashable, duplicated or a YAML merge key.
        """
        if isinstance(node, yaml.MappingNode):
            keys: set[Hashable] = set()
            for key_node, _ in node.value:
                if key_node.tag == "tag:yaml.org,2002:merge":
                    raise ConstructorError(
                        context="while constructing a mapping",
                        context_mark=node.start_mark,
                        problem="YAML merge-key inheritance is not supported",
                        problem_mark=key_node.start_mark,
                    )
                key = self.construct_object(node=key_node, deep=deep)
                if not isinstance(key, Hashable):
                    raise ConstructorError(
                        context="while constructing a mapping",
                        context_mark=node.start_mark,
                        problem="found unhashable key",
                        problem_mark=key_node.start_mark,
                    )
                if key in keys:
                    raise ConstructorError(
                        context="while constructing a mapping",
                        context_mark=node.start_mark,
                        problem=f"found duplicate mapping key {key!r}",
                        problem_mark=key_node.start_mark,
                    )
                keys.add(key)
        return super().construct_mapping(node=node, deep=deep)


def load_yaml_mapping(*, path: Path) -> dict[object, object]:
    """Read a standalone UTF-8 YAML mapping with strict key handling.

    Args:
        path: Path to a UTF-8 YAML file.

    Returns:
        The parsed mapping, without schema validation or execution.

    Raises:
        OSError: If the file cannot be opened or read.
        UnicodeDecodeError: If the file is not valid UTF-8.
        yaml.YAMLError: If YAML parsing or safe construction fails, including
            duplicate keys and unsupported merge-key inheritance.
        ValueError: If the document is not a mapping.
    """
    with path.open(encoding="utf-8") as stream:
        values = yaml.load(stream=stream, Loader=_ConfigLoader)
    if not isinstance(values, dict):
        raise ValueError(f"Configuration in {path} must be a YAML mapping")
    return values


def load_config(path: Path) -> ExperimentConfig:
    """Read a standalone UTF-8 YAML mapping and validate its run settings.

    Args:
        path: Path to the experiment's UTF-8 YAML file.

    Returns:
        Validated experiment settings, including defaults for omitted fields.
        Loading does not seed randomness, build models or launch training.

    Raises:
        OSError: If the file cannot be opened or read.
        UnicodeDecodeError: If the file is not valid UTF-8.
        yaml.YAMLError: If YAML parsing or safe construction fails, including
            duplicate keys and unsupported merge-key inheritance.
        ValueError: If the document is not a mapping.
        pydantic.ValidationError: If settings fail schema validation.
    """
    return ExperimentConfig.model_validate(obj=load_yaml_mapping(path=path))
