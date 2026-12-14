# moe-experiments

Dense Vision Transformer / sparse Mixture-of-Experts experiments on CIFAR-100
with locally implemented PyTorch models, Lightning and MLflow. Compared models
differ only in the Transformer FFN slot.

Training, routing diagnostics, fingerprinted MLflow storage, best-validation
selection and once-only MLflow test evaluation are implemented; full
comparisons remain owner-launched.

- [Specification](docs/experiment_spec.md): current contracts and future requirements.
- [Implementation plan](docs/implementation_plan.md): steps and status.
- [Agent instructions](AGENTS.md): safeguards and mandatory policy documents.
- [Observations](OBSERVATIONS.md): reasoning, results and library gotchas.
- [Original conversation](docs/moe_cifar100_conversation.md): historical background.

## Setup

Install [uv](https://docs.astral.sh/uv/) and
[Task](https://taskfile.dev/docs/installation). For development, install
[pre-commit](https://pre-commit.com/) and
[commitizen](https://commitizen-tools.github.io/commitizen/):

```bash
uv tool install pre-commit
uv tool install commitizen
uv sync
pre-commit install
```

Python 3.14; uv manages project dependencies. Hooks check quality, secrets and
Conventional Commits.

## Model source

[Model components](src/moe_experiments/models/) share one ViT backbone.
[MoE components](src/moe_experiments/models/moe/) group the expert bank,
discrete and soft routers, dispatch, balancing loss and soft top-k operator.
The shared dense FFN also implements each expert.

Import components from their defining modules, for example
`from moe_experiments.models.moe.ffn import MoEFFN`; the former flat MoE
module paths are not supported.

## Package CLI

The package provides one CLI, also used by Task:

```bash
uv run moe-experiments --help
uv run moe-experiments data --help
uv run moe-experiments train --help
uv run moe-experiments evaluate --help
uv run moe-experiments capture-routing --help
uv run moe-experiments analyze-routing --help
uv run moe-experiments recover publish --help
uv run moe-experiments recover evaluation --help
```

`uv run python -m moe_experiments` runs the same application. The former
implementation-module CLIs are no longer supported. Direct commands take
explicit inputs; Task retains the defaults and preparation dependencies used
below. See the [CLI contract](docs/experiment_spec.md#package-command-line-interface).

The `train` command now creates staged-v1 attempts. `recover publish` can
publish a verified completed attempt or repeat verification-only cleanup; it
does not resume training. Before recovery, inspect the run and confirm that no
process is still writing it:

```bash
uv run moe-experiments recover publish --tracking-dir mlflow \
  --run-id "<staged-training-run-id>" --confirm-not-running
```

See the [publication contract](docs/experiment_spec.md#standalone-training-publication-and-recovery-s124-contract)
for required evidence and remaining limits.

## Prepare data

Run the download yourself when ready; verification/splitting are offline:

```bash
task data:download CONFIG=configs/dense.yaml
task data:verify CONFIG=configs/dense.yaml
task data:split CONFIG=configs/dense.yaml
```

Task defaults: dataset `data/cifar100`, shared split `data/splits/cifar100.json`,
tracking `mlflow/`. Override ROOT/SPLIT/TRACKING_DIR explicitly; TRACKING_DIR
must be absolute, and any in-repository tracking directory must be gitignored
(external directories are also allowed). Downloading test files is not evaluation.

## Train

### Bounded smoke check

With data prepared:

```bash
task train CONFIG=configs/dense_smoke.yaml \
  SPLIT=data/splits/cifar100-smoke.json \
  EXPERIMENT=dense-smoke TRACKING_DIR="$(pwd)/mlflow/smoke"
```

Full backbone on MPS, batch 2, two epochs, six updates; caps apply per epoch.
It fails without MPS. Checkpoints are staged and published to MLflow, not saved
under `models/`. Smoke accuracy is not model-quality evidence.

<a id="configuration"></a>

### Launching all six comparison variants

| Original recipe | AutoAugment + smoothing recipe |
| --- | --- |
| [dense](configs/dense.yaml) | [dense-aa](configs/dense-aa.yaml) |
| [moe2](configs/moe2.yaml) | [moe2-aa](configs/moe2-aa.yaml) |
| [moe4](configs/moe4.yaml) | [moe4-aa](configs/moe4-aa.yaml) |
| [moe8](configs/moe8.yaml) | [moe8-aa](configs/moe8-aa.yaml) |
| [moe4_matched](configs/moe4_matched.yaml) | [moe4_matched-aa](configs/moe4_matched-aa.yaml) |
| [moe4_top2](configs/moe4_top2.yaml) | [moe4_top2-aa](configs/moe4_top2-aa.yaml) |

These are **full runs**: seed 1, MPS/float32, all batches.

```bash
task train CONFIG=configs/moe4_top2.yaml
```

Training verifies data and refreshes the split without downloading, and never
evaluates the test set. Repeating unchanged inputs verifies the matching MLflow
artifacts and skips training. Use `NEW_ATTEMPT=true` only to intentionally
repeat a verified successful job; it cannot bypass an incomplete or invalid
attempt. Training does not write a permanent checkpoint under `models/`.

### SoftMoE comparison variants

| Soft AA recipe | Continuous mean budget |
| --- | --- |
| [softmoe4_k1-aa](configs/softmoe4_k1-aa.yaml) | 1.0, fixed |
| [softmoe4_k1p25-aa](configs/softmoe4_k1p25-aa.yaml) | 1.25, fixed |
| [softmoe4_k1p25_learn_k-aa](configs/softmoe4_k1p25_learn_k-aa.yaml) | 1.25, learned |

Also full seed-1 MPS runs, using the AA baseline's shared training settings:

```bash
task train CONFIG=configs/softmoe4_k1p25_learn_k-aa.yaml
```

The k=1.25 pair isolates allocation learning. See the
[soft comparison contract](docs/experiment_spec.md#softmoe-comparison-family)
for routing settings, budgets and the soft/discrete auxiliary-loss difference.

<a id="preparing-seeds-2-and-3"></a>

For final comparisons, copy complete recipes for seeds 2/3, changing only
`seed` and optionally `name`; keep split seed 42 and shared settings identical.
Apply device changes consistently through YAML, not CLI overrides.
MPS MoE is not exactly reproducible; see
[configuration and recipes](docs/experiment_spec.md#configuration) and
[reproducibility](docs/experiment_spec.md#execution-and-reproducibility).

<a id="final-test-evaluation-owner-launched"></a>

## Final test evaluation

After validation-based selection and training settings are settled, evaluate a
FINISHED staged-v1 training run from the same tracking directory:

```bash
task evaluate RUN_ID="<successful-training-run-id>"
```

Evaluation verifies the published training run, then tests its Best checkpoint
with the saved configuration on all 10000 test examples. Results are stored
only in MLflow, in an evaluation child run with `evaluation/results.json`.
Legacy (non-staged) training runs are not supported.

**Once only:** preflight errors reserve nothing, but the first attempt reserves
the source even if it later fails. Rerunning a verified evaluation skips it;
an incomplete one stops. After inspecting it and confirming that no process is
still writing, recover the latest attempt:

```bash
uv run moe-experiments recover evaluation --tracking-dir "$(pwd)/mlflow" \
  --run-id "<latest-evaluation-attempt-id>" --confirm-not-running
```

This publishes staged results without inference. Only if no results were
staged, `--retry-inference --root data/cifar100 --repository .` creates a new,
disclosed attempt. An unreserved orphan attempt also stops evaluation and
requires manual owner inspection and resolution; this recovery command cannot
recover it. See [evaluation rules](docs/experiment_spec.md#final-test-evaluation).

For the chosen comparison family, collect seeds 1/2/3 and report test-accuracy
mean/std, never tune on test results. Comparison aggregation and whole-training
compute measurements are not automated.

## Offline routing analysis

After a successful capture, analyze the verified trace without loading test
images or creating another MLflow run:

```bash
task capture:routing RUN_ID="<successful-training-run-id>"
task analyze:routing RUN_ID="<routing-capture-run-id>" \
  OUTPUT_DIR="mlflow/plots/routing" -- --classes 0,1
```

`capture-routing` is the separate full-test routing pass; `analyze-routing`
performs no inference and does not depend on official evaluation. Plot files
use one shared `plotly.min.js` bundle in the output directory, remain fully
offline, and can be regenerated from the same capture. The command computes all
valid routing views; select token scope, router choices, assignment scope,
denominators, weighting, class, layer and flow rank from the dashboard sidebar.

The usage heatmap shows each true class's expert share minus overall usage in
the same model and layer. The Sankey follows the same images through adjacent
layers and counts **images**, not patch trajectories; `winner` means the
within-image patch-usage winner, not the router's first choice. The rank-by-expert
heatmap shows how often each expert, tie, or no-assignment state occupies a rank;
hover to see the mean patch share. For top-2 traces, the pair heatmap compares
unordered same-token expert pairs with overall pair usage, with requested and
executed definitions kept explicit by the selected view.

<a id="tracking-and-artifacts"></a>
<a id="development-checks"></a>

## Tracking and development

```bash
task tracking:ui               # localhost:5000; foreground, Ctrl-C stops it
task                          # list targets; never trains
task check                    # lint, format verification, types
task test -- --no-cov tests/config/test_data.py
```

MLflow stores training configuration, provenance, metrics, the selected Best
checkpoint and the Latest recovery checkpoint, plus test evaluation attempts as
child runs. Incomplete attempts retain their local staging workspace under
TRACKING_DIR; successful staging is cleaned after verified publication. Training
requires a clean repository and fingerprints its entire tracked Git tree, so
committed documentation and recipe changes identify a different training job.
Back up `mlflow.db` and `artifacts/` together; local data and tracking directories
are not off-machine backups. See
[storage and recovery](docs/experiment_spec.md#mlflow-owned-storage-and-recovery),
[development commands](docs/agent_workflow.md#commands) and [testing policy](docs/testing_policy.md).
Prefer targeted tests without coverage; coverage is diagnostic, not acceptance.
Tests default to CPU; selected numerical checks accept `--device=mps|cuda`.
