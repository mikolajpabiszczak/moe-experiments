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
The independent `data.split_seed` defaults to 42 and must stay identical
across compared runs; changing the run seed does not change the partition.
`data.dataset` currently accepts only `cifar100`. It selects hardcoded
dataset-specific normalization; mean and standard deviation are not editable
recipe fields. Other datasets will be selectable only when their data support
and normalization constants are implemented together.
Omitted model, data, optimization or runtime settings use the validated
schema defaults.
Optimizer parameters are nested under `optim.optimizer`.

`runtime.device` explicitly selects `cpu` (default), `mps` or `cuda`; there
is no automatic choice or fallback. Loading configuration does not check device
availability. Initial `runtime.precision` accepts only `32-true` (float32).
`runtime.log_every_n_steps` defaults to 50 and controls native Trainer logging
cadence; classification loss/accuracy remain epoch metrics.

`runtime.limit_train_batches` and `runtime.limit_val_batches` default to
`null` (all batches). A positive integer caps batches **per epoch**, not the
dataset partition or total optimizer updates. Fractions and zero are rejected.
For a bounded smoke run, also set epochs and warmup explicitly under `optim`;
batch limits never silently shorten either. Keep execution settings and
optimization budgets identical across compared variants.

The loader rejects unknown fields, invalid values, duplicate YAML keys and
merge-key inheritance. File, decoding, YAML and validation errors propagate;
invalid files never fall back to a default experiment. Use decimal notation
for YAML floats, such as `0.0003`: PyYAML treats `3e-4` as a string.

To serialize resolved settings, pass `config.model_dump(mode="json")` to
`yaml.safe_dump`; reloading preserves their values. Loading does not seed,
construct a model, download data or launch training. Stage input/output paths
remain explicit CLI/Task inputs, not recipe fields. Runtime settings are defined
at S4.6a; the training entry point will wire them in S4.6b.

## Pipeline and artifacts

The approved pipeline approach is [Task](https://taskfile.dev/) + MLflow.
The root [Taskfile](Taskfile.yml) provides working verification and local
tracking targets:

```bash
task                          # list targets; never starts training
task check                    # lint, format verification and type checks
task test -- tests/config/test_data.py --device=cpu
task tracking:ui               # MLflow at http://127.0.0.1:5000
task tracking:ui PORT=5001     # explicit port override
```

The UI runs in the foreground; stop it with Ctrl-C. It creates SQLite
metadata at `mlflow/mlflow.db` and separate artifact files under
`mlflow/artifacts/`, relative to the repository root rather than your shell's
working directory. To override storage, pass `TRACKING_DIR` as an absolute
local directory on the Task command line. The target rejects relative paths.
It uses one server worker and direct local artifact access, without an
artifact proxy.

The dense training target is available. Official-test evaluation remains a
separate later stage; ordinary training never invokes it.

### Dense training entry point

The following is an **owner-launched full-training example**: the dense recipe
defaults to 200 epochs and all batches. Agents do not run this command. A smoke
run must use a separate explicitly bounded recipe with short epochs/warmup,
small batch size and positive runtime batch limits; the bounded recipe below
provides the S4.7 smoke check.

```bash
task train \
  CONFIG=configs/dense.yaml ROOT=data/cifar100 \
  SPLIT=data/splits/cifar100.json \
  CHECKPOINT=models/dense-seed1/final.ckpt \
  EXPERIMENT=cifar100-comparison
```

Task first verifies the prepared dataset without downloading and creates or
refreshes the explicit split through `data:split`. Those prerequisites are
independent. Configuration, split, dataset files, source code and toolchain are
declared inputs; the checkpoint is the declared output. Checksums skip unchanged
successful work. Changed inputs or `task --force` never bypass output protection:
if retraining is needed, choose a new checkpoint path.

The equivalent direct CLI requires an existing split and resolves paths from
your shell's working directory:

```bash
uv run python -m moe_experiments.training.entrypoint \
  --config configs/dense.yaml --root data/cifar100 \
  --split data/splits/cifar100.json \
  --checkpoint models/dense-seed1/final.ckpt \
  --tracking-database mlflow/mlflow.db \
  --artifact-root mlflow/artifacts \
  --experiment-name cifar100-comparison --repository .
```

There are no numerical CLI overrides, automatic device fallbacks, downloads
or split generation in this command. It seeds before model initialization and
uses the configured single device, float32 precision, epochs, batch limits,
accumulation, gradient-norm clipping and LR logging cadence. MoE recipes fail
explicitly until integration is implemented.

Existing checkpoint paths and symlinks are rejected before tracking starts.
Checkpoint names must end in `.ckpt` and must not contain metric-template
braces. A native unmonitored callback saves each completed epoch to that path;
on success the file contains the **final epoch**, not the best validation
checkpoint. It includes model, optimizer and scheduler state. A failed run can
leave its last completed epoch's checkpoint; use a new path when retrying.
Loguru reports the output and MLflow run ID. No checkpoint bytes are
automatically uploaded to MLflow yet.

Only fit setup is used: verification checks archive files, but no official-test
dataset is constructed or evaluated. Best-validation selection remains S7.2,
and single final test evaluation remains S7.3.

To verify preparation independently:

```bash
task data:verify CONFIG=configs/dense.yaml ROOT=data/cifar100
```

### Bounded real-data smoke check

[dense_smoke.yaml](configs/dense_smoke.yaml) uses the full dense backbone on
explicit MPS, with batch size 2, two epochs, one warmup epoch, three training
and two validation batches per epoch. It makes six optimizer updates, with
12 training-image and eight validation-image presentations. The persisted
partition remains 45000/5000; only iteration is capped. Smoke metrics are
integration evidence, not meaningful accuracy results.

With the dataset already prepared, run from the repository root:

```bash
task train \
  CONFIG=configs/dense_smoke.yaml ROOT=data/cifar100 \
  SPLIT=data/splits/cifar100-smoke.json \
  CHECKPOINT=models/dense-smoke/final.ckpt \
  EXPERIMENT=dense-smoke TRACKING_DIR="$(pwd)/mlflow/smoke"
```

Metadata is stored in `mlflow/smoke/mlflow.db`, config artifacts in
`mlflow/smoke/artifacts/`, and the final checkpoint at the explicit path above.
These outputs are gitignored and retained locally, not committed. The command
verifies preparation without downloading and never evaluates official-test
images. It fails if MPS is unavailable rather than falling back to CPU.

Repeating the unchanged command skips training via checksums. If inputs change,
choose a new checkpoint path: existing outputs are never silently overwritten,
even with `task --force`. Checkpoint bytes are not uploaded to MLflow.

To inspect this separate smoke store:

```bash
task tracking:ui TRACKING_DIR="$(pwd)/mlflow/smoke"
```

### Dense training tracking

The training tracking helper starts a new MLflow run with explicit local
storage and read-only git provenance:

```python
from pathlib import Path

from lightning.pytorch.callbacks import LearningRateMonitor

from moe_experiments.training.tracking import build_mlflow_logger

tracking_logger = build_mlflow_logger(
    database_path=Path("mlflow/mlflow.db"),
    artifact_root=Path("mlflow/artifacts"),
    experiment_name="cifar100-comparison",
    run_name=config.name,
    repository_path=Path("."),
    resolved_config=config.model_dump(mode="json"),
)
lr_monitor = LearningRateMonitor(logging_interval="step")
```

These paths and labels are caller choices, not Python defaults. Relative
paths resolve from the caller's working directory. Reusing an experiment
requires its artifact location to match; a mismatch raises rather than silently
sending files to an older location. Each helper call creates a distinct run.

Pass `tracking_logger` as the Trainer's `logger` and include `lr_monitor` in
its callbacks. Lightning writes the existing epoch loss/accuracy metrics and
finalizes successful or failed training runs. LR sampling follows the Trainer's
logging cadence; it is not guaranteed to produce exactly one record per
optimizer update. Metric writes are synchronous. Automatic checkpoint artifact
logging is disabled until checkpoint-stage integration.

The full resolved configuration is stored as `config/resolved.json`, not
flattened or truncated parameter strings. Tags `git_commit` and `git_dirty`
record HEAD and whether staged, unstaged or untracked non-ignored changes
existed when the helper was called. Missing git provenance and storage/tracking
errors propagate; no placeholder commit or fallback store is used.

Retrieve configuration through MLflow rather than its internal folder layout:

```python
client = tracking_logger.experiment
run_id = tracking_logger.run_id
if run_id is None:
    raise RuntimeError("MLflow run was not initialized")
downloaded_path = client.download_artifacts(
    run_id=run_id,
    path="config/resolved.json",
)
```

Training CLI and Task wiring remain for S4.6; this helper does not construct a
model, load data, train or evaluate the official test set.

### Download and verify the official dataset

The following command downloads the official CIFAR-100 archive, containing
both the training pool and the official test set. Run it yourself when ready
to download, with explicit recipe and dataset-root paths:

```bash
task data:download CONFIG=configs/dense.yaml ROOT=data/cifar100
```

Relative Task paths resolve from the repository root. The stage declares the
recipe, implementation and toolchain inputs plus the extracted training,
test and metadata files as outputs. It checks their official torchvision
checksums before treating existing data as complete; file existence alone
does not suffice.

Valid extracted files are reused without downloading or extracting again.
Missing/corrupt files are repaired from a valid cached archive when available;
an absent/corrupt archive is fetched again. All extracted files, including
metadata, are verified afterward. No images are loaded or evaluated by
preparation.

The direct CLI also supports verification without downloading:

```bash
uv run python -m moe_experiments.data.download download \
  --config configs/dense.yaml --root data/cifar100
uv run python -m moe_experiments.data.download verify \
  --config configs/dense.yaml --root data/cifar100
```

Direct CLI paths resolve from your shell's working directory. Verification
fails if data is missing or corrupt and does not fetch or repair anything.
There are no production URL/checksum overrides. Official test-set evaluation
remains a separate S7.3 action, not part of dataset preparation.

### Persist the training/validation split

The split stage needs no downloaded images. From the repository root, provide
both the recipe and output path explicitly:

```bash
task data:split CONFIG=configs/dense.yaml OUTPUT=data/splits/cifar100.json
```

Task resolves relative paths from the repository root. It declares the
recipe, implementation and toolchain inputs and skips unchanged work using
checksums; changed inputs or a deleted output trigger rebuilding. Use
`task --force data:split CONFIG=... OUTPUT=...` to regenerate explicitly.

The equivalent direct command resolves relative paths from your current
working directory:

```bash
uv run python -m moe_experiments.data.split \
  --config configs/dense.yaml --output data/splits/cifar100.json
```

The stage creates output parent directories and replaces the explicitly
supplied file when it executes. JSON stores `split_seed`, `train_indices` and
`val_indices`, preserving their shuffled order. A private
`random.Random(data.split_seed)` shuffles all 50,000 training indices; the
default partition is 45,000 training and 5,000 validation examples. It is
not stratified and does not change global random state. Keep the persisted
indices when preserving experiments; regeneration depends on the recorded
Python/toolchain.

Load a persisted split through its validated public interface:

```python
from pathlib import Path

from moe_experiments.data.split import load_split

split = load_split(path=Path("data/splits/cifar100.json"))
```

Loading rejects invalid index types and bounds, incomplete coverage,
duplicates, overlap, empty partitions, invalid seeds and unknown fields.
File, decoding and validation errors propagate without defaults.

The official 10,000-example CIFAR-100 test set is not split or used here.
Its download is included in the dataset preparation command above; final
evaluation remains a separate S7.3 action using the best-validation
checkpoint.

### Image transforms

The transform factories use torchvision v2 and accept PIL RGB images or
channel-first uint8 image tensors:

```python
from moe_experiments.data.transforms import (
    build_eval_transform,
    build_train_transform,
)

train_transform = build_train_transform(
    image_size=config.model.image_size,
    dataset=config.data.dataset,
    crop_padding=config.data.crop_padding,
    horizontal_flip_prob=config.data.horizontal_flip_prob,
)
eval_transform = build_eval_transform(dataset=config.data.dataset)
```

Configuration belongs to schemas/loaders and orchestration (CLI commands,
pipeline assembly and training entry points). Callers extract individual
validated values, as above; implementations receive required, explicit
keyword-only settings, never config objects. Recipe defaults and strict scalar
validation remain in configuration, while components retain operational checks.

Training crops to 32x32 for the baseline after constant-zero padding
(`data.crop_padding=4`), then flips horizontally with
`data.horizontal_flip_prob=0.5`. Evaluation applies neither augmentation.
Both paths convert pixels to float32, scale uint8 values to `[0, 1]`, and
normalize each RGB channel. Neither path resizes images.

For CIFAR-100, the shared dataset table uses mean
`(0.5071, 0.4867, 0.4408)` and standard deviation
`(0.2675, 0.2565, 0.2761)`. These are approved fixed recipe values, not
statistics computed during a run. Validation and official-test evaluation
use the same deterministic transform. Training randomness is controlled by
run/worker seeding, not a seed reset inside the transform.

### Lightning data integration

After preparing the dataset and persisting a split, construct the DataModule
with both paths explicitly:

```python
from pathlib import Path

from moe_experiments.data.datamodule import CIFAR100DataModule

data_module = CIFAR100DataModule(
    root=Path("data/cifar100"),
    split_path=Path("data/splits/cifar100.json"),
    seed=config.seed,
    image_size=config.model.image_size,
    in_channels=config.model.in_channels,
    num_classes=config.model.num_classes,
    dataset=config.data.dataset,
    train_size=config.data.train_size,
    val_size=config.data.val_size,
    split_seed=config.data.split_seed,
    crop_padding=config.data.crop_padding,
    horizontal_flip_prob=config.data.horizontal_flip_prob,
    batch_size=config.data.batch_size,
    num_workers=config.data.num_workers,
    pin_memory=config.data.pin_memory,
    train_drop_last=config.data.train_drop_last,
)
data_module.prepare_data()  # verification only; never downloads
data_module.setup(stage="fit")
train_loader = data_module.train_dataloader()
validation_loader = data_module.val_dataloader()
```

These example paths are caller choices, not DataModule defaults. Invalid or
missing data/split files fail explicitly; there is no automatic download or
split generation. Native CIFAR-100 requires model image size 32, three
channels and 100 classes. The persisted split's seed and sizes must match
the supplied settings.

Fit setup loads only the training pool, with separate dataset instances for
training augmentation and deterministic validation transforms.
`setup(stage="validate")` prepares validation only. `setup(stage="test")`
loads the unchanged official test set without reading the training split;
use it only in the separate final-evaluation stage. Repeated setup reuses
prepared datasets. Calling a loader before its corresponding setup fails.

All loaders use `data.batch_size`. Training shuffles and defaults to
`data.train_drop_last=True`; validation/test preserve persisted/source order
and never drop examples. With the baseline 45,000 training examples and batch
size 128, each epoch has 351 full batches (44,928 examples), omitting 72
shuffled examples. Set `train_drop_last=False` to include the final partial
batch, keeping the same policy across model variants.

`data.num_workers=0` and `data.pin_memory=False` are the defaults; persistent
workers are disabled. Each loader owns an independent run-seeded generator
whose state advances rather than resetting each epoch. Workers use
Lightning's seed initialization at single-device rank 0. The DataModule does
not seed global RNGs: with zero workers, the caller must seed the main process
once before iteration to reproduce training augmentation. Basic run seeding
will be wired in the S4.6b entry point; deterministic-execution checks and
multi-seed comparisons remain S7.1 work.

Task dependencies will declare the DAG explicitly, while `sources` and
`generates` describe file inputs and outputs for checksum-based freshness
checks. Stage paths come from the pipeline definition or validated config,
not inferred experiment names or environment overrides. Ordinary training
will not automatically invoke official-test evaluation.

Local run artifacts belong in gitignored top-level directories:

- `data/`: downloaded data and persisted train/validation splits.
- `models/`: local checkpoint outputs.
- `mlflow/`: SQLite run metadata and separate MLflow artifact files.

The tracking target configures its locations explicitly; experiment-stage
path fields remain deferred to their implementation steps.
SQLite stores metadata, not checkpoint bytes. Logged artifacts are retrieved
through MLflow by run ID and artifact path; its internal directory layout is
not a pipeline interface. Local storage is not an off-machine backup:
preserve both the database and artifact files.

See the [pipeline contract](docs/experiment_spec.md#pipeline-and-local-artifact-contract)
for the approved requirements and remaining stage-specific decisions.

## Developer setup

### Tools to install yourself

These are not project dependencies.

| Tool | Used for | Install |
| --- | --- | --- |
| [uv](https://docs.astral.sh/uv/) | Python, dependencies, running everything | see the uv documentation |
| [pre-commit](https://pre-commit.com/) | git hooks: lint, format, type check, secret scan | `uv tool install pre-commit` |
| [commitizen](https://commitizen-tools.github.io/commitizen/) | [Conventional Commits](https://www.conventionalcommits.org/en/v1.0.0/) messages (`cz commit`), version bumps | `uv tool install commitizen` |

[Task](https://taskfile.dev/) is also an external developer tool, not a Python
dependency; see its [installation instructions](https://taskfile.dev/docs/installation).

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
