# moe-experiments

Small-scale experiments comparing dense Vision Transformers with sparse
Mixture-of-Experts (MoE) variants on CIFAR-100. The experiment design is in
[docs/experiment_spec.md](docs/experiment_spec.md); the
implementation steps are in [docs/implementation_plan.md](docs/implementation_plan.md).
The [original conversation](docs/moe_cifar100_conversation.md) is historical
background, not the source of truth.

## Experiment configuration

Tracked recipes live in `configs/`. The initial
[dense recipe](configs/dense.yaml) explicitly lists all currently approved
settings. From the repository root:

```python
from pathlib import Path

from moe_experiments.config.loader import load_config

config = load_config(path=Path("configs/dense.yaml"))
```

Each experiment requires a descriptive `name` and an integer run `seed`.
Omitted model, data or optimization settings use the validated schema defaults.
Optimizer parameters are nested under `optim.optimizer`.

The loader rejects unknown fields, invalid values, duplicate YAML keys and
merge-key inheritance. File, decoding, YAML and validation errors propagate;
invalid files never fall back to a default experiment. Use decimal notation
for YAML floats, such as `0.0003`: PyYAML treats `3e-4` as a string.

To serialize resolved settings, pass `config.model_dump(mode="json")` to
`yaml.safe_dump`; reloading preserves their values. Loading does not seed,
construct a model, download data or launch training. Pipeline paths and other
settings deferred to later phases are not part of these recipes yet.

## Developer setup

### Tools to install yourself

These are not project dependencies.

| Tool | Used for | Install |
| --- | --- | --- |
| [uv](https://docs.astral.sh/uv/) | Python, dependencies, running everything | see the uv documentation |
| [pre-commit](https://pre-commit.com/) | git hooks: lint, format, type check, secret scan | `uv tool install pre-commit` |
| [commitizen](https://commitizen-tools.github.io/commitizen/) | [Conventional Commits](https://www.conventionalcommits.org/en/v1.0.0/) messages (`cz commit`), version bumps | `uv tool install commitizen` |

### Installed by `uv sync`

[ruff](https://docs.astral.sh/ruff/) (lint, format),
[ty](https://docs.astral.sh/ty/) (type check) and
[pytest](https://docs.pytest.org/) (tests) with
[pytest-cov](https://pytest-cov.readthedocs.io/) (coverage).

### One-time setup

```bash
uv sync
pre-commit install   # installs the pre-commit and commit-msg hooks
```

The commit-msg hook rejects messages that are not Conventional Commits, for
example `feat(models): add dense FFN`. Commands for day-to-day work are listed
in [AGENTS.md](AGENTS.md).

### Code-quality checks

Ruff checks Google-style docstrings and explicitly enables the preview rules
`DOC201` (missing return sections) and `DOC501` (missing directly raised
exceptions). Test docstrings are exempt. `FBT003` catches positional boolean
literals, but Ruff cannot require keyword arguments for every call or verify
complete, accurate documentation. Those remain review responsibilities; see
[AGENTS.md](AGENTS.md) for the full standards and verification commands.

Every `uv run pytest` invocation also measures statement coverage of the
`moe_experiments` source package and reports uncovered lines in the terminal.
No minimum threshold is enforced. Targeted runs report the fraction exercised
by their selected tests; run the full suite for overall coverage. Coverage
artifacts are gitignored.
