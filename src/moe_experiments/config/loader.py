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
        """Check mapping keys before delegating to safe YAML construction."""
        if isinstance(node, yaml.MappingNode):
            keys: set[Hashable] = set()
            for key_node, _ in node.value:
                if key_node.tag == "tag:yaml.org,2002:merge":
                    raise ConstructorError(
                        "while constructing a mapping",
                        node.start_mark,
                        "YAML merge-key inheritance is not supported",
                        key_node.start_mark,
                    )
                key = self.construct_object(key_node, deep=deep)
                if not isinstance(key, Hashable):
                    raise ConstructorError(
                        "while constructing a mapping",
                        node.start_mark,
                        "found unhashable key",
                        key_node.start_mark,
                    )
                if key in keys:
                    raise ConstructorError(
                        "while constructing a mapping",
                        node.start_mark,
                        f"found duplicate mapping key {key!r}",
                        key_node.start_mark,
                    )
                keys.add(key)
        return super().construct_mapping(node, deep=deep)


def load_config(path: Path) -> ExperimentConfig:
    """Read a standalone UTF-8 YAML mapping and validate its run settings."""
    with path.open(encoding="utf-8") as stream:
        values = yaml.load(stream, Loader=_ConfigLoader)
    if not isinstance(values, dict):
        raise ValueError(f"Configuration in {path} must be a YAML mapping")
    return ExperimentConfig.model_validate(values)
