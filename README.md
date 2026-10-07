# moe-experiments

Small-scale experiments comparing a custom dense Vision Transformer with sparse
Mixture-of-Experts (MoE) variants on CIFAR-100, using PyTorch, Lightning and MLflow.
Only the Transformer FFN slot changes between compared architectures.

**Current status:** the dense model, data pipeline, training CLI and local
tracking work, including a bounded real-data smoke check. Parameterized top-k
MoE is integrated into the model and training CLI, with training-only
auxiliary-loss composition and per-layer routing metrics logged to MLflow.
All five MoE comparison recipes are available, including matched-parameter
and top-2 variants. Training selects the best-validation-accuracy checkpoint
and uploads it to the MLflow run. A separate final-evaluation command verifies
that selection and evaluates the full official test set once per training run.

- [Experiment specification](docs/experiment_spec.md): authoritative contracts
  and open decisions.
- [Implementation plan](docs/implementation_plan.md): steps and completion status.
- [Agent workflow](AGENTS.md): coding standards, tests and approval gates.
- [Observations](OBSERVATIONS.md): decisions, evidence and library gotchas.
- [Original conversation](docs/moe_cifar100_conversation.md): historical background.

## Setup

Install the external tools below; they are not project dependencies.

| Tool | Purpose | Installation |
| --- | --- | --- |
| [uv](https://docs.astral.sh/uv/) | Python and project environment | See its documentation |
| [Task](https://taskfile.dev/) | Pipeline and developer commands | [Installation guide](https://taskfile.dev/docs/installation) |
| [pre-commit](https://pre-commit.com/) | Git hooks | `uv tool install pre-commit` |
| [commitizen](https://commitizen-tools.github.io/commitizen/) | Conventional Commits and versioning | `uv tool install commitizen` |

From the repository root:

```bash
uv sync
pre-commit install
```

The project uses Python 3.14. `uv sync` installs runtime dependencies and
[ruff](https://docs.astral.sh/ruff/), [ty](https://docs.astral.sh/ty/),
[pytest](https://docs.pytest.org/) and [pytest-cov](https://pytest-cov.readthedocs.io/).
Hooks include quality/secret checks and a commit-message check for
[Conventional Commits](https://www.conventionalcommits.org/en/v1.0.0/).

## Configuration

Recipes live in [configs/](configs/). [dense.yaml](configs/dense.yaml) lists the
baseline defaults: a 2,710,948-parameter ViT, batch size 128 and 200 epochs.
[dense_smoke.yaml](configs/dense_smoke.yaml) is explicitly bounded for smoke use.

The top-1 comparison recipes [moe2.yaml](configs/moe2.yaml),
[moe4.yaml](configs/moe4.yaml) and [moe8.yaml](configs/moe8.yaml) use two,
four and eight experts per block, respectively. Each expert has hidden width
768; capacity factor is 1.25 and auxiliary-loss weight is 0.01. All shared
settings match the dense baseline, including seed 1, CPU and the full 200-epoch
budget. These are not smoke recipes. Total expert linear weights are 2x/4x/8x
the dense FFN weights, while nominal selected expert weights per token are 1x;
these ratios exclude biases, routers, shared attention and capacity dropping.

[moe4_matched.yaml](configs/moe4_matched.yaml) uses four width-192 experts with
top-k 1: total expert linear weights match dense exactly, but nominal selected
expert weights per token are only 0.25x. Its 2,719,036 whole-model parameters
slightly exceed dense because of expert biases and the router.
[moe4_top2.yaml](configs/moe4_top2.yaml) uses four width-768 experts with top-k 2:
total expert linear weights are 4x dense and nominal selected weights are 2x.
It has the same 8,041,276 parameters as top-1 `moe4`; top-k changes dispatch,
not stored parameters. Both recipes retain the same capacity factor,
auxiliary-loss weight and shared baseline settings above. Dense-reference
`ffn_hidden_dim` stays 768; `expert_hidden_dim` sets the actual expert width.
The same weight-ratio caveats apply, and neither recipe is bounded for smoke use.

- Each recipe requires `name` and a run `seed`. The independent
  `data.split_seed=42` fixes the shared 45,000/5,000 train/validation partition.
- Numerical settings come only from YAML; stage paths are explicit Task/CLI
  inputs. Omitted settings use validated schema defaults.
- `runtime.device` selects `cpu` (default), `mps` or `cuda`, with no automatic
  choice or fallback. Execution checks availability. Precision is `32-true`.
- Positive integer `runtime.limit_train_batches` and `limit_val_batches` cap
  batches **per epoch**; `null` uses all batches. Limits do not change the split,
  epochs or warmup. Set a complete bounded recipe, not just batch limits.
- Unknown fields, invalid values, duplicate YAML keys and merge-key inheritance
  fail explicitly. Use decimal YAML floats such as `0.0003`, not `3e-4`.

The [configuration contract](docs/experiment_spec.md#configuration) describes
validation and defaults; [load_config](src/moe_experiments/config/loader.py)
loads recipes without downloading data or starting training.

## Prepare data

Run this yourself when ready to download the official CIFAR-100 archive:

```bash
task data:download CONFIG=configs/dense.yaml ROOT=data/cifar100
```

This prepares and checksum-verifies training, test and metadata files.
Valid files are reused; missing/corrupt files are repaired from a valid cached
archive or downloaded again. Downloading the test files is not evaluation.

Verification and split generation are also available separately:

```bash
task data:verify CONFIG=configs/dense.yaml ROOT=data/cifar100
task data:split CONFIG=configs/dense.yaml OUTPUT=data/splits/cifar100.json
```

Verification never downloads or repairs. Split generation needs no image files:
it persists ordered indices and the fixed split seed, without using test images.
When executed, it can replace the supplied split file; preserve existing splits
with experiment records. See the [data contract](docs/experiment_spec.md#data).

## Train

### Bounded smoke check

With the dataset prepared, run from the repository root:

```bash
task train \
  CONFIG=configs/dense_smoke.yaml ROOT=data/cifar100 \
  SPLIT=data/splits/cifar100-smoke.json \
  CHECKPOINT=models/dense-smoke/best.ckpt \
  EXPERIMENT=dense-smoke TRACKING_DIR="$(pwd)/mlflow/smoke"
```

The smoke recipe uses the full dense backbone on **MPS**, batch size 2, two epochs
with one warmup epoch, and three training/two validation batches per epoch.
It makes six optimizer updates: 12 training-image and eight validation-image
presentations. The partition stays 45,000/5,000. It fails if MPS is unavailable;
choose device/settings explicitly in your recipe for other hardware.
Smoke accuracy is integration evidence, not a model-quality result.

### Full dense training (owner-launched)

The baseline runs **200 epochs and all batches**. Agents do not launch this:

```bash
task train \
  CONFIG=configs/dense.yaml ROOT=data/cifar100 \
  SPLIT=data/splits/cifar100.json \
  CHECKPOINT=models/dense-seed1/best.ckpt \
  EXPERIMENT=cifar100-comparison
```

Task verifies prepared data without downloading and creates/refreshes the explicit
split. It declares stage dependencies, inputs and checkpoint output; checksums
skip unchanged successful work. Training seeds before model initialization and
uses the YAML device, precision, budget, accumulation, clipping and logging cadence.
It does not construct or evaluate the official-test dataset. A non-null
`model.moe` constructs independent MoE FFNs in every block using the
configured expert count, expert width, capacity factor and `top_k`.
Every `1 <= top_k <= num_experts` is supported. Selected expert outputs use
raw softmax gates without renormalization, including after overflow.
Per-expert capacity is `ceil(top_k * T / num_experts * capacity_factor)`,
where T is the batch's token count including CLS. All selection ranks compete
for that capacity by raw probability; ties favor the earliest token position.
Rejected assignments contribute zero without rerouting. MoE training minimizes
cross-entropy plus `aux_loss_weight` times the **mean** per-layer balancing loss,
including pre-capacity assignments for dropped tokens. Zero weight keeps the
objective classification-only; routing diagnostics are still computed.
Validation/test loss remains cross-entropy.
Enabled MoE training logs `train_classification_loss` and unweighted
`train_aux_loss` alongside the combined `train_loss`; dense/zero-weight
classification metric names remain unchanged. All classification loss metrics
use sample-weighted epoch aggregation.
The ordinary model forward still returns logits only; the explicit
`forward_with_aux_loss` path returns logits and the unweighted mean loss
without cached routing state. When reconstructing a training module for
checkpoint loading, pass the recipe's auxiliary weight along with its other
explicit training settings. Resume remains unsupported by the CLI.
MoE train/validation steps and explicitly invoked test steps log all six
per-layer routing metrics from the same forward as their logits. Epoch-only
names use `{stage}_moe_layer_{block}_{metric}`, appending `_expert_{i}` for
`expert_fraction`, `mean_router_prob` and `capacity_overflow`. Block/expert
indices start at zero; stages are `train`, `val` and `test`.
Fractions, mean probabilities, natural-log entropy and unweighted per-layer
auxiliary loss use token-weighted epoch means, including CLS and overflow.
Dropped tokens and per-expert capacity overflow use epoch sums (counts, not
rates). Expert fractions divide pre-capacity assignment counts by `top_k * T`,
keeping balanced auxiliary loss at one for every top-k. A dropped token has
no surviving assignment; capacity overflow counts rejected assignments,
so its sum can exceed the dropped-token count when top-k is greater than one.
Zero auxiliary weight still logs these diagnostics; dense steps emit
none. Ordinary training does not evaluate the official test set.
Running the full comparison experiments remains future work.

### Launching all six comparison variants

Run from the repository root. Each row below supplies explicit inputs to
`task train` and, after successful training, `task evaluate`. The tracked
recipes use **seed 1, CPU, 200 epochs and all batches**; none is a smoke run.
Use the same `ROOT=data/cifar100`, `SPLIT=data/splits/cifar100.json`,
`EXPERIMENT=cifar100-comparison` and absolute `TRACKING_DIR` for the comparison.

| Variant | Training `CONFIG` | Training `CHECKPOINT` | Evaluation `OUTPUT` |
| --- | --- | --- | --- |
| dense | [configs/dense.yaml](configs/dense.yaml) | `models/dense-seed1/best.ckpt` | `models/dense-seed1/test.json` |
| moe2 | [configs/moe2.yaml](configs/moe2.yaml) | `models/moe2-seed1/best.ckpt` | `models/moe2-seed1/test.json` |
| moe4 | [configs/moe4.yaml](configs/moe4.yaml) | `models/moe4-seed1/best.ckpt` | `models/moe4-seed1/test.json` |
| moe8 | [configs/moe8.yaml](configs/moe8.yaml) | `models/moe8-seed1/best.ckpt` | `models/moe8-seed1/test.json` |
| moe4_matched | [configs/moe4_matched.yaml](configs/moe4_matched.yaml) | `models/moe4_matched-seed1/best.ckpt` | `models/moe4_matched-seed1/test.json` |
| moe4_top2 | [configs/moe4_top2.yaml](configs/moe4_top2.yaml) | `models/moe4_top2-seed1/best.ckpt` | `models/moe4_top2-seed1/test.json` |

For example, launch the top-2 variant yourself when ready:

```bash
task train \
  CONFIG=configs/moe4_top2.yaml ROOT=data/cifar100 \
  SPLIT=data/splits/cifar100.json \
  CHECKPOINT=models/moe4_top2-seed1/best.ckpt \
  EXPERIMENT=cifar100-comparison TRACKING_DIR="$(pwd)/mlflow"
```

For another variant, substitute its `CONFIG` and `CHECKPOINT` from the table;
keep the other inputs unchanged. Record the training run ID reported by
Loguru. In the [tracking UI](#tracking-and-artifacts), confirm that this exact
run is `FINISHED`, inspect `config/resolved.json` for the intended variant/seed,
and confirm the native `best/best.ckpt` and `best/metadata.yaml` artifacts.
Artifact presence alone does not prove that training succeeded.

Once validation-based selection and all training settings are settled,
evaluate that run's selected checkpoint:

```bash
task evaluate \
  RUN_ID="<successful-moe4_top2-seed1-training-run-id>" \
  CHECKPOINT_ARTIFACT=best/best.ckpt \
  ROOT=data/cifar100 OUTPUT=models/moe4_top2-seed1/test.json \
  TRACKING_DIR="$(pwd)/mlflow"
```

Replace the placeholder with the actual training run ID; use the row's
`OUTPUT` for other variants. All examples name the checkpoint `best.ckpt`,
so their run-relative artifact path is `best/best.ckpt`. Local checkpoint
paths are not MLflow artifact paths. Evaluation reads the source run's saved
configuration, not the current YAML file. Confirm the linked evaluation run
is `FINISHED` and both its `evaluation/results.json` artifact and local JSON
exist. See [final test evaluation](#final-test-evaluation-owner-launched)
for the once-only reservation and failure policy.

### Preparing seeds 2 and 3

The final comparison is **six variants times three seeds: 18 training runs
and one final evaluation per successful training run**. The six tracked
recipes supply seed 1 only. Prepare standalone copies manually for seeds
2 and 3; this documentation step does not add those recipes or generate them.
There is no CLI seed/device override or YAML inheritance.

For example, copy the complete top-2 recipe without overwriting existing copies:

```bash
cp -n configs/moe4_top2.yaml configs/moe4_top2_seed2.yaml
cp -n configs/moe4_top2.yaml configs/moe4_top2_seed3.yaml
```

Edit the **existing** top-level `seed` field to `2` or `3`, respectively.
Optionally edit `name` to `moe4_top2-seed2` or `moe4_top2-seed3` for clearer
MLflow labels; names do not select behavior. Do not append duplicate keys.
Keep every other field unchanged, especially `data.split_seed: 42`.
Repeat for `dense`, `moe2`, `moe4`, `moe8` and `moe4_matched`, using
`configs/<variant>_seed2.yaml` and `configs/<variant>_seed3.yaml`.
These are explicit recipe files to preserve with your experiment records,
not automatically discovered inputs.

For a seed-2 top-2 run, the training inputs become:

```bash
task train \
  CONFIG=configs/moe4_top2_seed2.yaml ROOT=data/cifar100 \
  SPLIT=data/splits/cifar100.json \
  CHECKPOINT=models/moe4_top2-seed2/best.ckpt \
  EXPERIMENT=cifar100-comparison TRACKING_DIR="$(pwd)/mlflow"
```

Evaluate its actual successful run ID using
`OUTPUT=models/moe4_top2-seed2/test.json`. Apply the same explicit substitutions
for each variant and seed 3. Always use `CHECKPOINT_ARTIFACT=best/best.ckpt`
and the same tracking directory as that training run.

**Before launching each run:**

- Verify prepared data and the shared 45,000/5,000 split; `train` verifies data
  and refreshes the explicit split, but never downloads it.
- Check the YAML seed against the intended output paths. Directory names do
  not set the seed. Keep split seed 42 for every run.
- Keep shared model/data/augmentation/optimizer/schedule settings, epochs,
  batch size and accumulation identical across variants. Leave both batch
  caps `null`; comparison recipes are full-budget, not bounded smoke recipes.
- Use one device and software stack for all compared runs. If choosing MPS
  or CUDA instead of CPU, edit `runtime.device` consistently in every recipe
  before launching; do not change devices between seeds or for evaluation.
  MPS MoE still has the [exact-replay limitation](#reproducibility-and-the-mps-limitation).
- Choose unused checkpoint and result paths, including for retries after a
  failed training run. Existing files/symlinks are protected; `--force` does
  not enable overwrite, resume or repeat test evaluation.
- Preserve each exact recipe, source/evaluation run IDs, git provenance and
  resolved config. Back up the tracking database, artifacts and checkpoints.

After the planned final evaluations, collect the 18 successful JSON results
and report test-accuracy mean/std across seeds 1, 2, 3 for each variant.
`test_accuracy` is a fraction; multiply by 100 when reporting percentages,
including the standard deviation. Do not pool seeds across variants, replace
missing results silently, or use test results to tune settings or choose
checkpoints. Aggregation and additional compute/throughput/memory measurements
are not automated by these launch commands.

### Reproducibility and the MPS limitation

Training seeds model initialization, augmentation and data loading from the
recipe's `seed`. The independent `data.split_seed=42` keeps the shared
train/validation partition unchanged. Final comparisons still use seeds 1, 2, 3;
the small reproducibility tests use only seed 67.

Lightning runs with `deterministic="warn"` and `benchmark=False`, equivalent
to `torch.use_deterministic_algorithms(True, warn_only=True)` with cuDNN
benchmarking disabled. Deterministic implementations are used where available;
unsupported operations emit warnings and continue. Warnings are not suppressed
in production, and there is no CPU indexing fallback or routing change.

In the current PyTorch build, MPS MoE dispatch/indexing backward uses
`index_put_with_accumulate_mps`, and top-k gather backward uses
`scatter_reduce_mps`. Neither has a deterministic implementation. Warning-only
mode lets MPS MoE training proceed, but **exact replay is not guaranteed**.
Strict mode would instead stop those runs with a RuntimeError.

Tests enforce exact fresh-run model-state and metric-history replay on CPU for
dense, top-1 and top-2 models, and on MPS for the tiny dense model. Only the MPS
MoE exact-replay cases are reported as expected failures without execution.
Ordinary MPS MoE training tests still run and assert the specific backend warnings.
Seeded loader/augmentation replay is checked with zero and one worker across
two epochs. These bounded checks do not promise identical results across
devices, hardware or library versions, or certify full-run reproducibility.

**Checkpoint safety:** use a new `.ckpt` path without template braces. Existing
paths and symlinks are rejected before tracking starts, even after inputs change
or with `task --force`. There is no overwrite or resume. After each validation
epoch, a strictly higher sample-weighted `val_accuracy` replaces the same
output. Ties keep the earliest best epoch; validation loss is not a
selection criterion. All configured epochs still run, with no early stopping.
The file contains the **best-validation epoch**, including model/optimizer/
scheduler state, so its epoch/global step may precede training completion.
The final in-memory model is not automatically restored to those weights.
There is no separate last/final checkpoint (`save_last=False`).

Training also shows Lightning's native model summary at startup and terminal
progress bars for training and validation, so progress is visible without
opening MLflow. Loss, accuracy and routing metrics remain epoch-only in MLflow.

Native MLflow logging uploads the retained checkpoint during finalization.
For `best.ckpt`, retrieve `best/best.ckpt` by run ID; `best/metadata.yaml`
records the selected accuracy and callback settings, and `best/aliases.txt`
contains native aliases. This is a checkpoint artifact, not a registered
MLflow model. A failed run may retain/upload its best completed checkpoint;
check run status and retry with a new local output path.
Existing `final.ckpt` smoke outputs predate this selection policy and are
not rewritten; the new smoke example uses `best.ckpt`.

Task resolves relative paths from the repository root; direct Python CLIs use
the caller's working directory. The direct training CLI requires prepared data
and an existing split. List its explicit options without starting a run:

```bash
uv run python -m moe_experiments.training.entrypoint --help
```

See the [training contract](docs/experiment_spec.md#dense-training) and
[Taskfile](Taskfile.yml) for the stage interfaces.

## Final test evaluation (owner-launched)

After training finishes successfully, use its MLflow run ID and explicit
best-checkpoint artifact path:

```bash
task evaluate \
  RUN_ID="<training-run-id>" CHECKPOINT_ARTIFACT=best/best.ckpt \
  ROOT=data/cifar100 OUTPUT=models/dense-seed1/test.json
```

Use the same absolute `TRACKING_DIR` as training if it was overridden.
The task never launches training, creates a split or downloads data.
The direct CLI is `uv run python -m moe_experiments.training.evaluate --help`.

Evaluation loads the source run's resolved configuration and verifies native
selection metadata, checkpoint state and validation history before inference.
It uses the recorded seed/device/precision/batch size; there is no separate
evaluation recipe or device fallback. It evaluates all **10,000** official
test examples, retaining the final incomplete batch and ignoring
training/validation batch caps. It does not construct an optimizer or load
training/validation images.

A separate evaluation run is linked to the training run. It records evaluation
git provenance, the full resolved config, sample-weighted test cross-entropy
and accuracy, and MoE routing diagnostics when applicable. The explicit new
JSON output and `evaluation/results.json` artifact contain both run IDs,
checkpoint artifact path/SHA-256, selected epoch/global step, actual sample
count and all test metrics. Training checkpoint bytes and training metrics
are not changed.

**Once-only safety:** preflight failures do not consume evaluation. Before
inference, the source run is reserved with its `evaluation_run_id` tag.
After reservation, another output path or `task --force` cannot repeat testing.
A later failure marks the evaluation run failed and retains the reservation;
do not delete the tag to retry without an explicitly reviewed recovery decision.
This guard assumes sequential, single-owner operation, not concurrent launches.
Existing output files/symlinks are never overwritten. Check run status as well
as result/artifact presence: success requires all result writes to complete.
Task freshness keys include run ID, checkpoint artifact, output and tracking
directory. The mutable tracking database is not a checksum source; dataset,
code and toolchain inputs are. Unchanged successful Task work can be skipped,
but freshness is not a substitute for the evaluation reservation.

## Tracking and artifacts

```bash
task tracking:ui                          # http://127.0.0.1:5000
task tracking:ui PORT=5001
task tracking:ui TRACKING_DIR="$(pwd)/mlflow/smoke"
```

The UI runs in the foreground; stop it with Ctrl-C. `TRACKING_DIR` must be an
absolute local directory and defaults to the repository's `mlflow/`. SQLite
metadata lives in `mlflow.db`, separately from files in `artifacts/`.

Each training run records the full resolved config as `config/resolved.json`,
`git_commit`/`git_dirty` tags, epoch loss/top-1 accuracy and sampled learning rates.
LR sampling follows `runtime.log_every_n_steps`, not necessarily every update.
Loguru reports the checkpoint path and run ID; Lightning finalizes run status.

Local outputs are gitignored: [data/](data/) for datasets/splits,
[models/](models/) for checkpoints, and [mlflow/](mlflow/) for tracking.
Retrieve logged artifacts through MLflow by run ID and artifact path, not its
internal directory layout. Local storage is not an off-machine backup:
preserve the database, artifact files and local checkpoints.
See the [tracking contract](docs/experiment_spec.md#tracking).

## Development checks

```bash
task                          # list targets; never starts training
task check                    # lint, format verification and type checks
task test -- tests/config/test_data.py --device=cpu
uv run pytest                 # full suite; never downloads data
```

Tests support `--device=cpu|mps|cuda` (default CPU). Every pytest run reports
statement coverage and uncovered lines for `moe_experiments`; no minimum is
enforced. Targeted coverage reflects only selected tests; generated reports are
gitignored. See [AGENTS.md](AGENTS.md) for detailed standards and commands.
