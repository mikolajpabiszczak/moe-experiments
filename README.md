# moe-experiments

Small-scale dense Vision Transformer / sparse Mixture-of-Experts experiments
on CIFAR-100 using PyTorch, Lightning and MLflow. Models are implemented locally;
only the Transformer FFN slot changes between compared architectures.

**Status:** dense and top-k MoE training, routing diagnostics, best-validation
checkpoints and separate once-only test evaluation are implemented.
The full six-variant, three-seed comparison remains to be run.

- [Experiment specification](docs/experiment_spec.md): authoritative contracts and open decisions.
- [Implementation plan](docs/implementation_plan.md): steps and completion status.
- [Agent workflow](AGENTS.md): coding standards and approval gates.
- [Observations](OBSERVATIONS.md): history, evidence and library gotchas.
- [Original conversation](docs/moe_cifar100_conversation.md): historical background.

## Setup

Install these external tools (not project dependencies):

| Tool | Purpose | Installation |
| --- | --- | --- |
| [uv](https://docs.astral.sh/uv/) | Python/environment management | See its documentation |
| [Task](https://taskfile.dev/) | Pipeline/developer commands | [Installation guide](https://taskfile.dev/docs/installation) |
| [pre-commit](https://pre-commit.com/) | Git hooks | `uv tool install pre-commit` |
| [commitizen](https://commitizen-tools.github.io/commitizen/) | Conventional Commits/versioning | `uv tool install commitizen` |

From the repository root:

```bash
uv sync
pre-commit install
```

The project uses Python 3.14. uv installs runtime dependencies and Ruff, ty,
pytest and pytest-cov. Hooks check quality, secrets and Conventional Commits.

## Configuration

[configs/](configs/) contains complete YAML recipes. The dense baseline uses
width 192, six layers, three heads, FFN width 768 and batch size 128.
All comparison recipes use **seed 1, CPU, 200 epochs and all batches**;
they are not smoke runs. MoE capacity factor is 1.25 and auxiliary weight 0.01.
See the [configuration contract](docs/experiment_spec.md#configuration) for
defaults, validation, variant ratios and parameter counts.

Edit YAML explicitly: no CLI seed/device overrides or inheritance. Match shared
settings across variants; devices are `cpu`/`mps`/`cuda`, no fallback, float32.
Use `0.0003`, not `3e-4`. Run seed is independent of `data.split_seed=42`.
Numbers come from YAML; paths from Task/CLI inputs.

Task shares `ROOT=data/cifar100`, `SPLIT=data/splits/cifar100.json`,
`EXPERIMENT=cifar100-comparison`, and `CHECKPOINT_ARTIFACT=best/best.ckpt`.
Override any of these explicitly when needed; quote values containing spaces.

## Prepare data

Run this yourself when ready to download CIFAR-100:

```bash
task data:download CONFIG=configs/dense.yaml
```

It downloads/repairs and checksum-verifies train, test and metadata files.
Downloading test files is not evaluation. Separate offline operations:

```bash
task data:verify CONFIG=configs/dense.yaml
task data:split CONFIG=configs/dense.yaml
```

Verification never repairs/downloads; splitting needs no images and may replace
its output. Split OUTPUT defaults to SPLIT, the same file training consumes;
explicit OUTPUT takes precedence. Preserve the shared 45,000/5,000 split;
see the [data contract](docs/experiment_spec.md#data).

## Train

### Bounded smoke check

With data prepared:

```bash
task train \
  CONFIG=configs/dense_smoke.yaml ROOT=data/cifar100 \
  SPLIT=data/splits/cifar100-smoke.json \
  CHECKPOINT=models/dense-smoke/best.ckpt \
  EXPERIMENT=dense-smoke TRACKING_DIR="$(pwd)/mlflow/smoke"
```

[dense_smoke.yaml](configs/dense_smoke.yaml) uses the full backbone on **MPS**,
batch 2, two epochs and three train/two validation batches per epoch (six updates).
It fails without MPS; choose another device explicitly in a bounded recipe.
Batch caps are per epoch, not a total-update limit. Smoke accuracy is not model quality.

### Launching all six comparison variants

These are owner-launched full runs. Use the same prepared data, split, tracking
store, device and shared model/data/optimization settings for every variant.

| Variant/recipe | Experts | Expert width | Top-k |
| --- | ---: | ---: | ---: |
| [dense](configs/dense.yaml) | - | 768 | - |
| [moe2](configs/moe2.yaml) | 2 | 768 | 1 |
| [moe4](configs/moe4.yaml) | 4 | 768 | 1 |
| [moe8](configs/moe8.yaml) | 8 | 768 | 1 |
| [moe4_matched](configs/moe4_matched.yaml) | 4 | 192 | 1 |
| [moe4_top2](configs/moe4_top2.yaml) | 4 | 768 | 2 |

For example:

```bash
task train \
  CONFIG=configs/moe4_top2.yaml DIR=models/moe4_top2-seed1
```

Substitute each variant's recipe and `models/<variant>-seed1` directory.
CONFIG and either DIR or CHECKPOINT are required. CHECKPOINT defaults to
DIR/best.ckpt; an explicit CHECKPOINT wins, so existing explicit commands work.
Task verifies data/refreshes the split without downloading. Training logs config/
provenance/metrics and saves best validation accuracy (earliest tie), running all
epochs. Use new paths: no file/symlink overwrite, resume or `--force` bypass.
Training never tests; see the [training contract](docs/experiment_spec.md#dense-training).

### Preparing seeds 2 and 3

Copy complete recipes to `configs/<variant>_seed2.yaml`/`configs/<variant>_seed3.yaml`
without overwrite. Edit existing `seed` to 2/3 and optionally `name`; keep all else,
especially split seed 42. No duplicate keys. Pass copies as CONFIG with distinct
`models/<variant>-seed<seed>/best.ckpt` and `test.json`; preserve recipes/run IDs.
Change devices consistently in every recipe. MPS MoE warns about nondeterministic
indexing/reduction; see [reproducibility](docs/experiment_spec.md#execution-and-reproducibility).

## Final test evaluation (owner-launched)

Use Loguru's training run ID. Confirm FINISHED in MLflow, inspect resolved config
and `best/best.ckpt`/`best/metadata.yaml`; artifact presence is not success.
After validation-based selection and training settings are settled:

```bash
task evaluate RUN_ID="<successful-training-run-id>"
```

Use the training tracking directory (override TRACKING_DIR if not the default).
Output precedence is explicit OUTPUT, then DIR/test.json, then test.json beside
the original best checkpoint path saved in the artifact's callback state.
The original local checkpoint need not exist. Inference accepts only paths
inside this repository's models directory, including symlink resolution; moved
or outside paths require explicit DIR or OUTPUT. It never guesses from recipe
names or run IDs, nor uses an artifact download directory.

The Python CLI likewise supports optional `--output` and `--dir`; its other
explicit inputs remain unchanged. Task's read-only `--resolve-output` plumbing
resolves before checksum freshness, without reserving a run or overwriting
results. The resolved path remains part of the Task label and generated output;
repeating an unchanged successful Task invocation remains up-to-date.

Evaluation
verifies selected weights/uses saved config, not current YAML. It tests all
**10,000** examples regardless of training caps, without training/download/split.
Check the linked run is FINISHED, with local results and `evaluation/results.json`.

**Once only:** preflight errors do not reserve; inference reserves the source,
even on later failure. New outputs/`--force` cannot repeat testing. Removing the
reservation needs reviewed recovery; sequential single-owner use only.
See the [evaluation contract](docs/experiment_spec.md#final-test-evaluation).

Collect 18 successful train/evaluate pairs (six variants, seeds 1/2/3).
Report test-accuracy mean/std per variant; multiply fractions by 100 for percentages.
Do not silently replace missing results or use test results to tune/select models.
Aggregation and additional compute/throughput/memory measurements are not automated.

## Tracking and artifacts

```bash
task tracking:ui                          # http://127.0.0.1:5000
task tracking:ui PORT=5001 TRACKING_DIR="$(pwd)/mlflow/smoke"
```

UI is foreground (Ctrl-C stops it). Absolute TRACKING_DIR defaults to `mlflow/`
with `mlflow.db`/`artifacts/`. Runs store config, git provenance, epoch metrics and
sampled LR; retrieve artifacts by run ID/path. Training Ctrl-C is KILLED, errors FAILED.
Gitignored `data/`/`models/`/`mlflow/` are not backups; preserve database/artifacts/
checkpoints. See the [tracking contract](docs/experiment_spec.md#tracking).

## Development checks

```bash
task                          # list targets; never starts training
task check                    # lint, format verification and types
task test -- --no-cov tests/config/test_data.py
uv run pytest                 # full suite; never downloads data
```

Prefer targeted checks without coverage for routine development. The default
full-suite command still reports statement coverage unless `--no-cov` is
supplied; there is no minimum threshold and coverage is not an acceptance
criterion. Tests support `--device=cpu|mps|cuda` (default CPU); accelerator
verification targets numerical/model behavior, not configuration or filesystem
tests. See the [testing policy](AGENTS.md#testing) and
[commands](AGENTS.md#commands).
Configuration unit tests use temporary, self-contained recipes. Separate
[recipe-conformance tests](tests/config/test_recipes.py) load the shipped YAML
files and check shared comparison settings and FFN weight budgets without
building models or training.
Direct CLI options: `uv run python -m moe_experiments.training.entrypoint --help`
or `uv run python -m moe_experiments.training.evaluate --help`.
