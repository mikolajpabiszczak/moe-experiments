# moe-experiments

Small-scale experiments comparing dense Vision Transformers with sparse
Mixture-of-Experts (MoE) variants on CIFAR-100. The experiment design is in
[docs/experiment_spec.md](docs/experiment_spec.md); the
implementation steps are in [docs/implementation_plan.md](docs/implementation_plan.md).
The [original conversation](docs/moe_cifar100_conversation.md) is historical
background, not the source of truth.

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
[pytest](https://docs.pytest.org/) (tests).

### One-time setup

```bash
uv sync
pre-commit install   # installs the pre-commit and commit-msg hooks
```

The commit-msg hook rejects messages that are not Conventional Commits, for
example `feat(models): add dense FFN`. Commands for day-to-day work are listed
in [AGENTS.md](AGENTS.md).
