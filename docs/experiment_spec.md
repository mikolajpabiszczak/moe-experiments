# CIFAR-100 experiment specification

This authoritative specification describes current dense ViT / sparse MoE contracts
and separate future requirements/open decisions. Record approved changes here before
implementation; unresolved choices are not permission to guess.

The [implementation plan](implementation_plan.md) schedules work,
[AGENTS.md](../AGENTS.md) defines the workflow, and
[OBSERVATIONS.md](../OBSERVATIONS.md) records history, evidence and library gotchas.
The [original conversation](moe_cifar100_conversation.md) is historical background.
Completed-stage sections describe behavior, not decision chronology.

**Implemented:** configuration, dense and parameterized top-k MoE ViTs, data
preparation/loading, Task orchestration, training and local MLflow tracking,
routing diagnostics, best-validation checkpoints and separate once-only final
evaluation. A bounded dense real-data smoke check exists; the full comparison
and additional compute measurements remain future work.

## Goal and comparison

Compare a shared ViT backbone with dense FFNs or sparse experts in every block.
Only the FFN slot changes; attention, data, augmentation, optimizer, schedule,
optimization steps and nominal effective batch size stay identical. Do not tune
variants separately; preserve loader and accumulation-tail policies across runs.

Distinguish matched active compute from approximately matched total FFN parameters;
expert-only ratios exclude router overhead and do not imply equal whole-model
FLOPs, throughput or wall-clock cost. Implement complete models locally with
PyTorch blocks, not imported models. Use one CPU, MPS or CUDA device, not
distributed execution. Agents run approved smoke checks; the owner runs full training.

## Configuration

Schemas/loaders and orchestration extract config values. Implementations take
explicit, required keyword-only settings, not configs, replacement containers,
compatibility wrappers or extra factories. Keep operational checks, not duplicated
schema validation. `DataSplit`/resolved JSON are domain objects, not settings containers.

Fields have Pydantic descriptions/validated defaults; unknown fields fail.
Integers reject booleans/strings/floats; floats reject booleans/strings, accept
integers and must be finite. Boolean fields are strict.

### Defaults and constraints

| Schema | Settings | Constraints |
| --- | --- | --- |
| `ExperimentConfig` | Required `name`, `seed`; independent default `model`, `data`, `optim`, `runtime` instances | Name contains non-whitespace text; run seed in `[0, 4294967295]`. Name is a label, not a path or behavior selector. |
| `ModelConfig` | `image_size=32`, `patch_size=4`, `in_channels=3`, `num_classes=100`, `d_model=192`, `num_layers=6`, `num_heads=3`, `ffn_hidden_dim=768` | Positive dimensions/counts; square images/patches; image size divisible by patch size, embedding width by heads. Smaller test and larger configured models are supported. |
| `ModelConfig` | `dropout=0.0`, `attention_dropout=0.0`, `cls_init_std=0.02`, `moe=None` | Dropout in `[0, 1]`; CLS standard deviation positive. `None` selects dense FFNs. |
| `MoEConfig` | Required `num_experts`, `expert_hidden_dim`; `top_k=1`, `capacity_factor=1.25`, `aux_loss_weight=0.01` | Positive counts/width, `1 <= top_k <= num_experts`, positive capacity factor, nonnegative auxiliary weight. Zero weight or capacity below one is valid, not recommended for comparison. |
| `DataConfig` | `dataset="cifar100"`, `train_size=45000`, `val_size=5000`, `batch_size=128`, `split_seed=42` | Only CIFAR-100; positive sizes/batch size; split sizes total 50000; split seed in `[0, 4294967295]`, independent of run seed. |
| `DataConfig` | `crop_padding=4`, `horizontal_flip_prob=0.5`, `num_workers=0`, `pin_memory=False`, `train_drop_last=True` | Nonnegative padding/workers; flip probability in `[0, 1]`; normalization is dataset-specific, not editable. |
| `AdamWConfig` | `name="adamw"`, `lr=0.0003`, `weight_decay=0.05`, `betas=(0.9, 0.999)`, `eps=1e-8` | Only AdamW; positive LR/epsilon, nonnegative decay; exactly two finite betas in `[0, 1)`. Tuple/list accepted with only list-to-tuple normalization. |
| `OptimConfig` | Independent default `optimizer=AdamWConfig`; `epochs=200`, `warmup_epochs=10`, `min_lr=1e-6`, `gradient_clip_val=1.0`, `accumulate_grad_batches=1` | Positive epochs/accumulation/clipping; `0 <= warmup_epochs < epochs`; `0 <= min_lr <= optimizer.lr`. |
| `RuntimeConfig` | `device="cpu"`, `precision="32-true"`, `log_every_n_steps=50` | Device is `cpu`, `mps` or `cuda`; no automatic selection/fallback; availability checked at execution. Only float32; positive logging cadence. |
| `RuntimeConfig` | `limit_train_batches=None`, `limit_val_batches=None` | `None` uses all batches; otherwise positive integer caps per epoch, not fractions or total-update limits. Neither zero nor disabling validation is supported. |

Optimizer schemas live in [config/optimization/](../src/moe_experiments/config/optimization/),
nested under `optim.optimizer`. Further optimizers need typed recipes and a
name-discriminated union, not dictionaries/registries; Muon may need a hybrid
recipe with explicit parameter selection rather than a new name alone.

MoE settings apply to every block: `expert_hidden_dim` sets expert width,
`ffn_hidden_dim` the dense reference; neither is inferred from names/matching flags.
Nominal effective batch size is `data.batch_size * optim.accumulate_grad_batches`
(default 128); incomplete accumulation groups can be smaller. Caps change neither
persisted split nor epochs/warmup.

### Recipes and YAML loading

The six complete [recipes](../configs/) use seed 1, CPU, 200 epochs/all batches,
differing only in `name`/`model.moe` from [dense.yaml](../configs/dense.yaml).
MoE capacity factor is 1.25, auxiliary weight 0.01.

Ratios count two linear weight matrices only, excluding biases/routers/shared
attention/dropping. Active weights/token proxy matrix compute, not whole-model FLOPs.

| Recipe | Experts | Top-k | Expert width | Total FFN weights | Active FFN weights/token | Whole-model parameters |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| [dense](../configs/dense.yaml) | 1 | - | 768 | 1x | 1x | 2,710,948 |
| [moe2](../configs/moe2.yaml) | 2 | 1 | 768 | 2x | 1x | 4,488,496 |
| [moe4](../configs/moe4.yaml) | 4 | 1 | 768 | 4x | 1x | 8,041,276 |
| [moe8](../configs/moe8.yaml) | 8 | 1 | 768 | 8x | 1x | 15,146,836 |
| [moe4_matched](../configs/moe4_matched.yaml) | 4 | 1 | 192 | 1x | 0.25x | 2,719,036 |
| [moe4_top2](../configs/moe4_top2.yaml) | 4 | 2 | 768 | 4x | 2x | 8,041,276 |

A dense FFN has `2 * 192 * 768 = 294,912` linear weights/block, 1,769,472
across six blocks. Four width-192 experts match total linear weights, not active
compute; biases/routers make whole-model parameter matching approximate.
Top-k changes dispatch, not stored parameters.

[load_config](../src/moe_experiments/config/loader.py) safely reads UTF-8 YAML
mappings; partial recipes use defaults. Reject duplicate keys at any depth,
merge inheritance, includes and arbitrary Python objects. Empty/non-mappings
raise `ValueError`; file/decoding/YAML/validation errors propagate without fallback.
Use `0.0003`, not `3e-4` (PyYAML reads it as a string). Config round-trips through
`model_dump(mode="json")`/`yaml.safe_dump`, with beta lists restored to tuples.
Loading never seeds, builds models, downloads or trains. Numbers come from YAML;
stage paths come from CLI/Task inputs and approved defaults, not recipe names
or environment overrides.

## Dense model

The baseline uses RGB 32 x 32 images, 4 x 4 patches (64 patches plus CLS),
six pre-norm blocks, width 192, three heads (head width 64), FFN width 768,
learnable positions and zero dropout. All parameters are trainable.
Public signatures and constructor arguments are documented in
[models/](../src/moe_experiments/models/).

| Component | Contract |
| --- | --- |
| [MultiHeadSelfAttention](../src/moe_experiments/models/attention.py) | Biased combined QKV, noncausal PyTorch scaled-dot-product attention with inverse-square-root head scaling, head merge and biased output projection. Training-only `attention_dropout` on probabilities; independent `dropout` on output. No masks, weight reporting, normalization or residuals. Shared by dense and MoE models. |
| [DenseFFN](../src/moe_experiments/models/ffn.py) | Biased Linear(D, F), exact GELU (`approximate="none"`), hidden dropout, biased Linear(F, D), output dropout. Independent tokens; no normalization, residual, routing or auxiliary loss. |
| [TransformerBlock](../src/moe_experiments/models/transformer_block.py) | Supplied interchangeable `ffn` accepts `x` by keyword and preserves `(B, L, D)`. Independent LayerNorms over D, `eps=1e-5`, learnable scale/bias. Components own dropout; block dropout controls attention output, not the FFN. No FFN registry, extra dropout, final norm or classifier. |
| [PatchEmbedding](../src/moe_experiments/models/embedding.py) | Biased Conv2d with kernel/stride equal to patch size; output `(B, P, D)`, `P=(image_size/patch_size)^2`. Patches ordered left-to-right then top-to-bottom. Fixed channels/square size; no resizing, padding or positional interpolation. |
| [ViTEmbedding](../src/moe_experiments/models/embedding.py) | Prepend expanded CLS `(1, 1, D)`, add learnable positions `(1, P+1, D)`, then dropout. CLS initialized once from mean-zero normal with `cls_init_std`; positions start at zero. Output `(B, L, D)`, `L=P+1`. |
| [ViT](../src/moe_experiments/models/vit.py) | Embedding, independent blocks, final default LayerNorm, CLS selection, biased classifier. Images `(B, C, IH, IW)` map to raw logits `(B, N)`, `N=num_classes`, without softmax. |

The block computes:

```text
y = x + attention(norm1(x))
output = y + ffn(norm2(y))
```

Linear, convolution and classifier initialization use PyTorch defaults without
model-wide reinitialization. Dropout is disabled in evaluation.
Token components preserve `(B, L, D)`, `D=d_model`; incompatible widths or
image sizes/channels raise `ValueError`. Test-only jaxtyping/beartype checks
annotations; wrong-rank attention raises `jaxtyping.TypeCheckError`.

ViT's `num_experts`, `expert_hidden_dim`, `capacity_factor` all omitted/None
preserve dense construction; all supplied select fresh MoE FFNs per block;
partial combinations raise `ValueError`. `top_k` defaults to one, with every
validated value supported by the CLI. Dropout is shared; ordinary forward is logits-only.

### Dense parameter accounting

For D=192, F=768 and six blocks, counts include biases and LayerNorm scales:

| Component | Formula | Parameters |
| --- | --- | ---: |
| Attention, six blocks | `6 * (4 * D^2 + 4 * D)` | 889,344 |
| FFNs, six blocks | `6 * (2 * D * F + F + D)` | 1,775,232 |
| Block LayerNorms | `6 * 4 * D` | 4,608 |
| Patch projection | `D * 3 * 4^2 + D` | 9,408 |
| CLS token | `D` | 192 |
| Positional embeddings | `65 * D` | 12,480 |
| Final LayerNorm | `2 * D` | 384 |
| Classifier | `D * 100 + 100` | 19,300 |
| **Total** | Sum of disjoint groups | **2,710,948** |

FFNs contain 1,769,472 linear weights and 5,760 biases. Independent
[parameter-count tests](../tests/models/test_parameter_counts.py) cover tiny
and baseline models, groups, blocks, weights and biases.

## MoE model

### Routing and capacity

[TopKRouter](../src/moe_experiments/models/router.py) applies default-initialized
biased linear projection/softmax to normalized `(B,L,D)` tokens. Select
`1<=K=top_k<=E=num_experts` distinct experts by descending probability, lower
expert index on ties. Return probabilities `(B,L,E)`, int64 indices/raw gates
`(B,L,K)`; [Top1Router](../src/moe_experiments/models/router.py) keeps `(B,L)`
indices/gates. Width mismatches raise `ValueError`. No normalization, capacity,
expert execution, loss, noise or state in routers.

[ExpertBank](../src/moe_experiments/models/experts.py) is an `nn.ModuleList` of
independent DenseFFNs with explicit expert width/shared dropout. No copied
parameters, seed resets or bank forward; standard PyTorch indexing/state applies.

[MoEFFN](../src/moe_experiments/models/moe.py) routes all `T=B*L` tokens,
including CLS. In training and evaluation, each expert retains at most
`C=ceil(K*T/E*capacity_factor)` assignments. Pool all selection ranks per
expert, keep highest raw probabilities, and break ties by earliest flattened
batch/token position. Do not reserve capacity for first choices.
Positive factors below one are valid; a factor at least E/K ensures no dropping.

Gather retained tokens, execute each nonempty expert once as `(1, selected_tokens, D)`,
multiply by raw gates and scatter to original positions. Output is:

```text
output[t] = sum_{i in retained selected experts(t)} p[t, i] * Expert_i(x[t])
```

Preserve token order/noncontiguous-input support. No renormalization before/after
filtering, rerouting, normalization or residual. Rejections are not executed and
contribute zero; fully dropped tokens preserve the surrounding residual and have
no task gradient through this FFN. Task gradients use retained gates/expert outputs,
not discrete selection/ranking. Identical experts without dropping yield
`sum_selected(p)*DenseFFN(x)` (top-1: `p_selected*DenseFFN(x)`); only K=E guarantees
dense equivalence.

### Load-balancing loss and forward interfaces

[load_balancing_loss](../src/moe_experiments/models/load_balancing.py) uses
the original probabilities and top-1/top-k indices over all pre-capacity tokens,
including overflow:

```text
f_i = requested assignments to expert i / (K*T)
P_i = mean probability for expert i over T tokens
aux_loss = E * sum_i(f_i * P_i)
```

Gradients flow through probabilities, including overflow, not counts. Balanced
fractions give one; at K=E loss is identically one with zero router gradient.
Reject empty/incompatible shapes. Invalid indices raise `RuntimeError` before
one-hot encoding, synchronizing to avoid asynchronous MPS scatter failure;
dtype/device errors propagate.

Ordinary forwards remain tensor-only and compute no auxiliary loss or metrics.
Explicit paths share dispatch/backbone behavior and execute routers/experts once;
no hooks, cached losses or retained routing state:

| Method | MoEFFN | TransformerBlock | ViT |
| --- | --- | --- | --- |
| `forward_with_aux_loss(x)` | Tokens and differentiable unweighted scalar loss | Residual-updated tokens and loss, or None for dense | Logits and unweighted mean MoE-layer loss, or None for dense |
| `forward_with_metrics(x)` | Tokens, differentiable loss and frozen `RoutingMetrics` | Residual-updated tokens, loss and metrics; latter two None for dense | Logits, mean loss and metrics dictionary keyed by zero-based MoE block index; None/empty for dense |

Empty MoE inputs are rejected on these explicit paths.

### Routing metrics and logging

[RoutingMetrics](../src/moe_experiments/metrics/routing.py) contains detached
tensors on the input device, separate from the differentiable auxiliary return:

| Field | Shape/type | Definition | Epoch aggregation |
| --- | --- | --- | --- |
| `expert_fraction` | float `(E,)` | Pre-capacity assignment counts / (K*T), including overflow | Token-weighted mean |
| `mean_router_prob` | float `(E,)` | Mean full softmax probability per expert over T tokens | Token-weighted mean |
| `router_entropy` | float scalar | Mean `-sum_i(p_i*log(p_i))`, natural-log units; zero probabilities contribute zero | Token-weighted mean |
| `tokens_dropped` | int64 scalar | Tokens with no retained assignment | Sum |
| `capacity_overflow` | int64 `(E,)` | Assignments actually rejected per expert | Sum |
| `aux_loss` | float scalar | Detached, unweighted pre-capacity balancing loss | Token-weighted mean |
| `token_count` | Python int | T, including CLS and overflow | Not logged |
| `capacity` | Python int | C | Not logged |

At K=1, total overflow equals dropped tokens; at K>1 it can exceed that count.
The epoch auxiliary mean averages forward-level losses, not a loss recomputed
from pooled epoch fractions/probabilities.

Classification steps collect diagnostics from the same logits forward in train,
validation and explicitly invoked test, even with `aux_loss_weight=0`.
Log epoch-only scalars through Lightning's native MLflow logger:
`{stage}_moe_layer_{block}_{metric}`, appending `_expert_{i}` for vector entries.
Stage is `train`, `val` or `test`; block/expert indices are zero-based.
Lightning resets aggregation between epochs and keeps stages independent.
Dense steps use ordinary forward and emit no routing metrics.

## Data

Use 45,000/5,000 of the 50,000 official training examples by default.
Keep all 10,000 official test examples untouched until final evaluation;
preparation downloads files but does not evaluate them.

### Persisted training split

[create_split](../src/moe_experiments/data/split.py) privately shuffles `0..49999`
with `random.Random(split_seed)`; first `train_size` indices train, rest validate.
No stratification/global RNG changes. Positive sizes must total 50000; alternate
partitions are supported. Persisted order is authoritative; record toolchain/Python
for regeneration.

`DataSplit` requires `split_seed`, `train_indices`, `val_indices`, covering the pool once.
Reject unknown fields, invalid seeds/types (including boolean indices), out-of-range/
missing/duplicate/overlapping indices and empty partitions. Save/load ordered,
indented UTF-8 JSON with final newline; file/decoding/JSON/validation errors propagate.
The CLI requires `--config`, `--output`; Task `data:split` defaults OUTPUT to
the shared SPLIT and declares recipe/code/
toolchain inputs and JSON output, creates parents and may replace the explicit
file without needing images.

### Transforms and preparation

[Transforms](../src/moe_experiments/data/transforms.py) use torchvision v2 on
PIL RGB/channel-first uint8: image tensor, float32 scaling to `[0,1]`, normalization.
Fixed rounded CIFAR-100 mean `(0.5071,0.4867,0.4408)`, std `(0.2675,0.2565,0.2761)`
are neither editable nor run-computed. New datasets need loaders/normalization/
constraints together. Training adds RandomCrop(32, constant-zero padding=4) and
horizontal flip (0.5) before scaling; padding/flip are configurable. Evaluation
preserves size/order without augmentation/RNG consumption. Output `(3,32,32)`,
no resizing, seed resets, Mixup or CutMix.

[download_cifar100](../src/moe_experiments/data/download.py) uses torchvision's
official metadata/utilities at an explicit root. Reuse valid files, repair from
valid cached archives or refetch corrupt/missing archives. Verify train/test/meta
before reuse/after extraction; train/test-only checks are insufficient.
`verify_cifar100` never downloads, extracts or loads images. Neither operation
constructs subsets/transforms/loaders/evaluation. CLI actions require config/root,
validate dataset before touching data and expose no URL/checksum overrides.
Task declares outputs and checks integrity, not existence/freshness alone.

### Lightning data integration

[CIFAR100DataModule](../src/moe_experiments/data/datamodule.py) takes explicit
paths/settings; no defaults/downloads/automatic splits/evaluation. Preparation
verifies files; setup isolates fit, validate and test, reusing datasets/split.
Unsupported stages/loaders before setup fail. Require dimensions/classes (32,3,100),
official lengths (50000/10000) and compatible split seed/lengths; backbone sizes
remain configurable. Required `split_path` accepts None only for test.

Train/validation have separate pool instances/transforms (roughly 150 MB duplication)
and persisted indices. Only training shuffles/drops tails; validation/test retain
order/all examples. Default batch 128 gives 351 batches/44928 images/72 shuffled
omissions per epoch. Reject zero training batches; match tail policy across variants.
Workers/pinning are configurable, persistent workers disabled. Independent
run-seeded loader generators advance without reset; workers use Lightning rank-0
seeding. No DataModule global seeding; zero-worker augmentation uses the main process.

## Dense training

The shared [ClassificationModule](../src/moe_experiments/training/module.py) wraps
an explicit ViT and takes optimization settings. Forward is raw logits; steps accept tuple/
default-collated image/int64-label batches. [classification_loss](../src/moe_experiments/training/loss.py)
returns differentiable batch-mean cross-entropy from `(B,N)` logits, `(B,)` targets
in `[0,N)`; no softmax or class weights. Its required keyword-only
`label_smoothing` setting uses PyTorch's uniform mixture:
`q = (1 - epsilon) * one_hot(target) + epsilon / N`.
`optim.label_smoothing` is a strict finite float in `[0,1]`, defaulting to
`0.0` (including old saved configurations without the field). Only training
uses the configured value; validation and test explicitly use zero.
ClassificationModule requires this keyword-only setting; training and
evaluation reconstruction both supply it. It adds no state-dict keys.
Accuracy and the once-weighted auxiliary objective are unchanged.

Positive-weight MoE training minimizes
`cross_entropy + aux_loss_weight * mean(layer_aux_losses)`, weighting once in the
module, not per layer/model. Zero-weight MoE computes diagnostics but remains
classification-only, as do dense training/all validation/test. CLI passes MoE
weight or zero for dense.

Log epoch-only `{train,val,test}_{loss,accuracy}`, plus `train_classification_loss`
and unweighted layer-mean `train_aux_loss` for enabled MoE training. Losses are
sample-weighted; routing aggregation is separate. Accuracy is a `[0,1]` fraction
from independent registered TorchMetrics `MulticlassAccuracy` objects (micro/top-1),
classes inferred from logits including one-class ViTs. Log objects for Lightning
compute/reset, not manual hooks; TorchMetrics is a direct dependency.

### AdamW and optimizer-update schedule

Native automatic optimization uses one all-parameter AdamW group including
bias/norm, accumulation/global norm clipping, no custom hooks; scheduler interval
step/frequency 1. Require finite positive integer estimated updates/training batches.
Updates/epoch are `ceil(num_training_batches/accumulate_grad_batches)` using actual
capped batches; Lightning flushes tails each epoch. Warmup updates multiply this
by `warmup_epochs`.

[build_lr_scheduler](../src/moe_experiments/training/schedule.py) uses `LambdaLR`.
For S=total steps, W=warmup steps, base rate a, absolute minimum m and zero-based
upcoming update s, require S>0, `0<=W<S`, a>0 and `0<=m<=a`; otherwise `ValueError`:

| Phase | Rate |
| --- | --- |
| Warmup, `s < W` | `a * (s + 1) / W` |
| Decay with warmup | `m + (a - m) * (1 + cos(pi * (s - W + 1) / (S - W))) / 2` |
| No warmup, `S > 1` | `m + (a - m) * (1 + cos(pi * s / (S - 1))) / 2` |
| One-update schedule, or after completion | `m` |

Warmup starts nonzero/ends at a; decay falls below a when m<a. Without warmup,
start at a unless S=1; final rate m holds. Construction prepares first rate;
step after updates, not minibatches. Only LR changes. Restore original base rates/
config settings before optimizer/scheduler states; CLI resume is unsupported.

### Execution and reproducibility

The [training CLI](../src/moe_experiments/training/entrypoint.py) requires config,
root, split, checkpoint, tracking-database, artifact-root, experiment-name and
repository options. Validate config/top-k, prepared data/split, device and output
safety before tracking; no download/split generation. Seed before initialization/
iteration; use configured single-device budget, precision, clipping, accumulation,
caps/cadence. Native summary/progress are enabled; fit never loads official test images.

Lightning uses `deterministic="warn"` and `benchmark=False`: deterministic
algorithms where available, visible warnings otherwise. No suppression, device
fallback, CPU indexing or routing change. Seeding does not guarantee exact replay
when nondeterministic operations run, or across hardware/devices/library versions.
Fresh bounded seed-67 runs must exactly replay model state and metric histories
on the same stack for CPU dense/top-1/top-2 and dense MPS. Loader shuffle and
augmentation replay across runs and advance across epochs with zero/one worker.
MPS MoE cannot guarantee exact replay: this build lacks deterministic
`index_put_with_accumulate_mps` and `scatter_reduce_mps`. Only its exact-replay
checks are expected failures without execution; ordinary training still runs
and asserts the specific warnings. Final comparison seeds remain 1, 2, 3.

### Checkpoints and smoke checks

Require a new `.ckpt` path without template braces; reject existing files/symlinks
before tracking. No overwrite, resume or version-suffixed names, even with changed
Task inputs or `--force`.
Native `ModelCheckpoint` monitors sample-weighted epoch `val_accuracy`,
`mode="max"`, `save_top_k=1`, `save_on_train_epoch_end=False`.
Strict improvement replaces the same output after validation; ties keep the
earliest best epoch. Loss/diagnostics do not select or break ties.
All epochs run; no early stopping or automatic reload into the final in-memory model.
Save the selected epoch's full model/optimizer/scheduler/callback state.
Its epoch/global step may precede training completion. `save_last=False`;
failed runs may retain their best checkpoint, and retries require a new path.

[dense_smoke.yaml](../configs/dense_smoke.yaml) keeps the full backbone,
augmentation, optimizer and clipping, seed 1 and split 45000/5000 with seed 42.
It uses MPS float32, batch 2, two epochs/one warmup epoch, accumulation 1,
logging cadence 1, three train/two validation batches per epoch: six updates,
12 training-image and eight validation-image presentations.
Use prepared data and explicit gitignored smoke split/checkpoint/tracking paths.
Check changed seeded parameters, reloadable finite `(2,100)` logits, exact
config/provenance, finite metrics, successful status and byte-identical artifact
retrieval. Unchanged Task work preserves bytes/mtime without a new run; changed
inputs targeting the same output fail before overwrite/tracking.
No test evaluation or full run; smoke accuracy is not model-quality evidence.
Historical smoke artifacts/results remain unchanged in the observations log.

## Tracking

[build_mlflow_logger](../src/moe_experiments/training/tracking.py) uses native
Lightning MLflow logging with explicit SQLite database, separate local artifact
root, names, repository and resolved JSON. Resolve paths against caller directory,
create parents, reject experiment artifact-location mismatches; always a new run.
Recursive `JsonValue` supports primitives/lists/string-keyed dictionaries.

Log full nested `config/resolved.json`, not flattened/truncated strings. Read-only
git records `git_commit`/lowercase `git_dirty`, counting staged/unstaged/untracked
non-ignored files. Missing repository/HEAD or tracking/storage errors propagate.
Initialization failure marks created runs FAILED; cleanup errors are logged without
replacing the original. Writes are synchronous. Lightning forwards metrics and
finalizes FINISHED on success, FAILED on errors, KILLED on Ctrl+C with nonzero exit/
native checkpoint upload. No mid-epoch saving or SIGTERM/force-kill handling.

Native step LR monitoring samples at Trainer cadence, not necessarily every update.
`MLFlowLogger(log_model=True)` uploads retained checkpoints at finalization, not
every improvement/to the registry. Errors propagate; no success message on failure.
Artifacts: `<stem>/<stem>.ckpt`, `<stem>/metadata.yaml`, `<stem>/aliases.txt`.
Metadata records score/filename/callback settings; aliases are not checkpoints.
Retrieve by run ID/path, not storage layout; failed-run artifacts do not prove success.

### Final test evaluation

The [evaluation CLI](../src/moe_experiments/training/evaluate.py) requires
tracking-database, run-id, checkpoint-artifact, root and repository options.
Output precedence is explicit `--output`, then `--dir` plus `test.json`, then
the parent of the original checkpoint callback's `best_model_path` plus
`test.json`. Inference reads the validated selected MLflow artifact, not its
download destination or recipe name. The original checkpoint need not exist.
Inferred paths must belong to the current repository's models directory after
symlink resolution; moved/outside paths require an explicit override. Explicit
overrides preserve caller-relative paths and existing no-overwrite semantics.
Require successful training/native best artifact; verify metadata/full callback
state/history before inference: one valid accuracy/epoch, sorted strictly increasing
steps, earliest maximum matching epoch/global step. Duplicates cannot replace missing
epochs. Build from source `config/resolved.json`, strictly load checkpoint weights;
no separate recipe, device/batch override or optimizer restoration.

Use recorded seed/device/float32/batch size and warning-only determinism; test
all 10000 examples in original order, eval transforms, retaining tails/ignoring
train/val caps. Count actual samples; no fit/optimizer/split/download/train-val
images. Test-only setup uses `split_path=None`, not a dummy.

Link evaluation in the source experiment by `mlflow.parentRunId`/`source_run_id`,
preserving config/evaluation provenance, disabling checkpoint uploads. CLI/logger
reject evaluation children as sources before creation/reservation; None preserves
ordinary training. Reserve source with `evaluation_run_id` before inference:
no repeats via new paths/`--force`. Preflight failures do not reserve; later failures
mark evaluation failed and keep reservation. No automatic retry/release; recovery
needs approval. Sequential single-owner only, not concurrent/distributed safety.

Reuse sample-weighted test cross-entropy/accuracy and routing diagnostics. New
`.json` output/artifact `evaluation/results.json` contain run IDs, checkpoint path/
SHA-256, selected epoch/global step, actual samples/all metrics. Never overwrite
files/symlinks; success requires all metric/artifact/local writes. Preserve source
bytes/status/metrics. Agents test synthetic models/local tracking, not official test data.

### Pipeline and local artifacts

[Taskfile.yml](../Taskfile.yml) provides explicit stages/dependencies and MLflow
provides metadata/retrievable artifacts. Use `sources`/`generates` with checksum
freshness over recipe, code and toolchain inputs. Dependencies may run concurrently;
ordering needs edges, not list order. Freshness is not provenance or tracking.

Download, split, train and evaluate are separate stages, not placeholders.
Shared defaults are ROOT=data/cifar100, SPLIT=data/splits/cifar100.json,
EXPERIMENT=cifar100-comparison and CHECKPOINT_ARTIFACT=best/best.ckpt.
`data:split` OUTPUT defaults to SPLIT; explicit OUTPUT wins.
`train` requires CONFIG and either DIR or explicit CHECKPOINT. CHECKPOINT
defaults to DIR/best.ckpt; explicit CHECKPOINT wins. Training depends on
independent verification-only `data:verify` and `data:split`; no download/test.
`evaluate` requires only RUN_ID, with no train,
split or download dependencies. Its checksum sources are immutable dataset/code/
toolchain inputs, not the database it updates. Hash the quoted run/artifact/output/
tracking identity into a bounded label for separate freshness keys.
Resolve output read-only before checksum freshness using the CLI's
`--resolve-output` flag: OUTPUT > DIR/test.json > saved callback directory.
Resolution neither reserves a run nor performs model inference, and works after
reservation so repeated successful invocations retain freshness. Track the
resolved destination in both the label and generated output.
Freshness skips unchanged successful work but never bypasses output/reservation guards.

Every stage path comes from explicit inputs or approved defaults, never names.
Relative Task paths
resolve from repository root; direct CLI paths from the caller's working directory.
Default Task action lists targets, never trains. `check` is nonmutating;
`test` forwards arguments after `--`. `tracking:ui` uses localhost, one worker,
SQLite and direct artifacts without proxy. TRACKING_DIR must be absolute/local;
PORT must be valid. Defaults: repository `mlflow/`, port 5000, `mlflow.db`, `artifacts/`.

Run artifacts live in gitignored `data/` (dataset/splits), `models/` (checkpoints)
and `mlflow/` (metadata/artifacts); these conventions are not paths code may invent.
New stage paths/formats need approval. Configure tracking URIs/artifact locations
explicitly; local checkpoint outputs differ from run-linked artifacts.
Data/splits are rebuildable from explicit inputs. Local storage is not an
off-machine backup: preserve database, artifact files and checkpoints.

## Verification requirements

[AGENTS.md](../AGENTS.md#testing) defines test design, fixtures, dependency
substitutes, device selection and verification workflow. This section defines
the experiment behaviors that need protection, not a required number or
arrangement of tests.

- Model mathematics: attention layout/scaling, patch order, residual and
  normalization placement, CLS classification and parameter independence.
- MoE behavior: approved raw-gate formulas, top-k selection and ties,
  per-expert capacity, partial/full dropping, token order, and separate
  task/auxiliary gradients, including overflow contributions.
- Data correctness: complete disjoint persisted partitions, image/label
  alignment, training-only augmentation, deterministic evaluation, and
  reproducible loader sequences that advance between epochs.
- Training correctness: configured loss composition, actual optimizer-update
  scheduling and accumulation tails, clipping, correctly weighted metrics,
  and isolation/reset of stage and epoch state.
- Learning capability: tiny dense and MoE models fit a fixed, balanced,
  multi-class input-dependent dataset. Require both substantial loss
  reduction and high training accuracy within a bounded, justified budget.
  Single-class loss reduction or parameter movement alone is insufficient.
- Artifacts and lifecycle: correct best-validation checkpoint selection,
  reload equivalence, resolved configuration and provenance, tracking
  failure/interrupt handling, and preservation of existing outputs.
- Final evaluation: saved configuration and selected weights are used,
  every test example is counted, and the approved once-only protocol holds.
- Comparison recipes: shipped variants preserve the approved shared settings
  and satisfy their intended architecture and parameter-budget relationships.

Tests use synthetic or temporary inputs, not external downloads or owner
training artifacts. Selected integration tests verify real checkpoint and
tracking boundaries. Full-cardinality checks are retained where cardinality
is the requirement, not repeated across unrelated settings.

Verification must distinguish tested behavior, untested behavior and known
backend limitations. Test instrumentation must not substitute for promised
production behavior. Coverage percentages are not acceptance criteria.

This policy revision does not itself prune or replace existing tests.
Test-suite changes, including numerical learning criteria and update budgets,
require a separate approved implementation step.

### Synthetic learning smoke contract

The approved test-only recipe below checks learnability, not CIFAR accuracy
or convergence of an experiment run:

- Six RGB images of size 4x4, two per class. The target identifies the only
  nonzero RGB channel, filled with intensity 0.5 or 1.0 for the two examples
  of each class. The dataset is fixed and balanced.
- Both models use patch size 2, width 8, one block, two heads, three classes,
  zero embedding/FFN/attention dropout and CLS initialization scale 0.02.
  The dense FFN has hidden width 16. The MoE variant changes only that slot:
  two experts of hidden width 16, top-1 routing and capacity factor 2.0.
  Capacity equals the token count, so overflow does not obscure this check;
  separate component tests protect overflow behavior.
- Both use seed 0, full six-example batches and exactly 40 optimizer updates.
  AdamW uses LR 0.03, zero weight decay, betas (0.9, 0.999) and epsilon 1e-8.
  Warmup is zero and minimum LR equals base LR, keeping LR constant through
  the existing scheduler. Training label smoothing is zero. Gradient
  clipping uses norm 1.0. Auxiliary weight is 0.01 and contributes only for
  the MoE model.
- Measure unsmoothed classification cross-entropy and accuracy independently
  from logged metrics, with dropout disabled. Initial and final loss must
  be finite; final loss must be at most 25% of initial loss and final accuracy
  at least 95%. Evaluate the final model with reordered examples. With six
  examples, this accuracy criterion requires all six correct; a constant
  predictor cannot exceed one-third accuracy.
- CPU verification is required. Selected MPS verification, including both
  variants, uses the same recipe when available; it is not an exact-replay
  guarantee. Report other unexecuted backends explicitly.

Do not weaken the criteria or tune one variant separately to obtain a pass.
A failure requires investigation or a separately approved recipe revision.

### Existing compatibility allowances

- Existing localhost CIFAR archive fixtures, dataset-constructor substitutes
  using lazy torchvision `FakeData`, and tracking initialization failure
  injection remain permitted. Further boundary substitutes follow the
  Plan-gate policy in [AGENTS.md](../AGENTS.md#testing).
- Separately approved loading smoke checks may read a few prepared owner
  train/validation batches with an explicit temporary split; no download,
  training or official-test loading.
- Known Lightning missing-Trainer, low-worker and unused-GPU advisories,
  Lightning/PyTorch `LeafSpec` and MLflow SQLAlchemy `noload` deprecations,
  and MPS determinism warnings may be handled narrowly in tests. Their
  occurrence, full wording and source filenames are not experiment contracts.
- MPS MoE exact-replay cases remain approved expected failures without
  execution because `index_put_with_accumulate_mps` and `scatter_reduce_mps`
  lack deterministic implementations. Ordinary MPS MoE training remains
  tested in warning-only mode; CPU, dense MPS and loader replay remain enforced.
- Six line-specific `# ty: ignore[missing-argument]` annotations cover verified
  false missing-self diagnostics on wrapped TorchMetrics update/compute calls.
  No other type rules are suppressed.

No production suppression, global filter or dependency change is authorized
by this revision. Existing warning handling and type exceptions remain in
place until separately reviewed maintenance changes them. Revisit allowances
when dependencies fix APIs/typing. The native JSON alias and private typed
target-shape constant preserve runtime checking without exemptions; historical
evidence/rationale remain in [OBSERVATIONS.md](../OBSERVATIONS.md).

## Future comparison and open decisions

These requirements remain approved but are not claims of implemented behavior.

### Approximate CIFAR-oriented alignment

S8.1 approves approximate alignment with
[ViT-CIFAR at ab9043e](https://github.com/omihub777/ViT-CIFAR/tree/ab9043ea44cfe8311d30295fc0e0467d676187f1),
not exact reproduction or a promised accuracy target. This future contract
does not change current implementation, configuration defaults or recipes.
Feature settings and candidate recipes require their own later Plan gates.

Preserve native RGB 32x32 inputs, 4x4 pixel patches and 64 patches plus CLS.
The reference's patch=8 denotes eight patches per side, not eight-pixel patches.
Keep the existing convolutional patch projection and locally implemented ViT.
Retain the fixed 45000/5000 split with split_seed=42, model selection only by
validation accuracy and the separate once-only official-test protocol.

Retain these implementation choices for the core alignment:

- Standard attention scaling by the inverse square root of head width.
- The existing FFN with GELU only between its two linear maps.
- Current initialization: CLS uses configured cls_init_std, positions start
  at zero and linear/convolution layers use PyTorch defaults.
- Configured global gradient-norm clipping, currently 1.0 in full recipes.
- Float32 execution and the existing optimizer-update-indexed linear
  warmup/cosine schedule, including its endpoint and accumulation-tail rules.
- Existing MoE gating, capacity, auxiliary-loss and diagnostic contracts.

The reference instead scales attention by embedding width's square root,
adds a second FFN GELU, initializes CLS/positions from standard normal,
configures no explicit clipping, uses mixed precision on its reported GPU
and advances warmup/cosine per epoch. These are documented differences, not
changes authorized by core alignment. Its attention scaling, second GELU
and token initialization remain deferred to separately approved one-factor
ablations.

Preserve existing recipes/defaults and historical run artifacts; create
separately named comparison recipes. The owner skipped S8.4 (Adam support)
and S8.5 (the proposed Adam-based dense recipe) and specified the current
[dense-aa recipe](../configs/dense-aa.yaml) as the full S8.6 baseline.
This user-specified baseline replaces the enlarged-backbone proposal: retain
d_model=192, num_layers=6, num_heads=3, ffn_hidden_dim=768 and all shared
recipe settings. Keep AdamW (lr=0.0003, weight_decay=0.05, betas=(0.9, 0.999),
eps=1e-8), 200 epochs, 10 warmup epochs, min_lr=0.000001, clipping 1.0,
accumulation 1, AutoAugment and training smoothing 0.1. Retain the 45k/5k
split with split_seed=42, batch size 128, seed 1, MPS/float32 and remaining
recipe settings. This is an owner choice, not a claim of optimal settings.
Within each dense/MoE family, only the FFN slot differs: share attention, data,
augmentation, optimizer, schedule, optimization steps, nominal effective batch
size and loader/accumulation-tail policies. Never tune shared settings per variant.

The reference reports 66.54% CIFAR-100 accuracy, trains on all 50000 training
images and uses official test images for validation throughout training.
Keep our held-out validation protocol instead. Equal epochs do not match its
training budget; report protocol, capacity and budget differences, and do not
claim an individual change caused an improvement without a controlled comparison.

S8.2 approved: `data.autoaugment` is a strict boolean defaulting to `False`,
including when omitted from old saved configurations. When enabled, training
uses torchvision v2 AutoAugment with the fixed CIFAR10 policy, NEAREST
interpolation and fill 0, after crop/flip on uint8 images and before float32
scaling and normalization. No other policy or options are exposed. Validation
and final test evaluation never use AutoAugment. Disabling it preserves the
existing transform sequence and RNG consumption.

### Approved S8.6 AutoAugment comparison family

The original recipes remain unchanged and separate from this AA/smoothing
family. The user-supplied `configs/dense-aa.yaml`, added in this PR before
S8.6, is its dense member. S8.6 reuses it unchanged rather than creating a
duplicate. Five standalone MoE YAML recipes copy every explicit baseline
setting, changing only `name` and `model.moe`; all six AA recipes are new
relative to the PR base:

| Recipe in `configs/` | Run name | Experts / top-k / expert width | Model parameters | Total FFN linear weights | Total / active FFN weight ratios |
| --- | --- | --- | --- | --- | --- |
| `dense-aa.yaml` | `dense_autoaugment_smoothing` | dense / — / 768 | 2,710,948 | 1,769,472 | 1 / 1 |
| `moe2-aa.yaml` | `moe2_autoaugment_smoothing` | 2 / 1 / 768 | 4,488,496 | 3,538,944 | 2 / 1 |
| `moe4-aa.yaml` | `moe4_autoaugment_smoothing` | 4 / 1 / 768 | 8,041,276 | 7,077,888 | 4 / 1 |
| `moe8-aa.yaml` | `moe8_autoaugment_smoothing` | 8 / 1 / 768 | 15,146,836 | 14,155,776 | 8 / 1 |
| `moe4_matched-aa.yaml` | `moe4_matched_autoaugment_smoothing` | 4 / 1 / 192 | 2,719,036 | 1,769,472 | 1 / 0.25 |
| `moe4_top2-aa.yaml` | `moe4_top2_autoaugment_smoothing` | 4 / 2 / 768 | 8,041,276 | 7,077,888 | 4 / 2 |

All MoE recipes set capacity_factor=1.25 and aux_loss_weight=0.01.
Shared settings include native 32x32 RGB images, 100 classes, patch size 4,
65 tokens, width 192, six blocks, three heads, dense FFN width 768, both
dropouts 0 and cls_init_std=0.02. Data retain crop padding 4, flip probability
0.5, num_workers=0, pin_memory=false and train_drop_last=true.
All use the baseline's MPS device, `32-true` precision, logging every 50
steps and null train/validation batch limits, alongside the seed, split,
AutoAugment, smoothing, optimizer and schedule settings above.

Model totals include biases and routers. FFN linear-weight counts and ratios
exclude biases and routers: total weights are
`6 * E * 2 * 192 * expert_hidden_dim`, and nominal active weights substitute
top-k for E, before capacity dropping. Four width-192 experts exactly match
dense FFN linear weights but only approximately match whole-model parameters
(8,088 extra parameters), with one quarter of the nominal active FFN weights.
The shared backbone does not grow; wider stored expert banks intentionally
increase model totals. These ratios do not claim equal whole-model FLOPs,
throughput or wall-clock compute.

The owner skipped S8.7's optional additional smoke verification and S8.8's
separate launch/reporting documentation update. This is not a claim that
combined MoE/AutoAugment/smoothing training was exercised in S8.6. Existing
launch instructions apply with AA recipe paths and distinct output directories;
the comparison and final-evaluation safeguards below remain unchanged.
No Adam support or larger backbone is planned. Phase 9 records deferred ideas only: longer
training, dropout/smoothing ablations, MixUp, CutMix, EMA weights and optional
flip-based test-time augmentation. The owner is not implementing them now;
none is part of the S8.6 baseline or authorized behavior. Their settings and
contracts require future approval. No new dependencies, downloads or training
are authorized by this roadmap revision.

### Future routing

The owner intends to implement overflow rerouting in a future, separately
approved step. Fallback selection, allocation order, gate weighting and
exhausted-capacity behavior remain undecided; no rerouting occurs currently.

Routing has no added noise in training or evaluation. The owner intends to
implement noisy routing in a future, separately approved step; its distribution,
magnitude and train/evaluation policy remain undecided.

### Comparison runs and measurements

- Keep the shared baseline optimizer, schedule and budget, with fixed
  `aux_loss_weight=0.01` for all MoE variants. Exploration may use one seed;
  final comparisons use seeds 1, 2, 3 and report test-accuracy mean/std.
- Launch dense, moe2, moe4, moe8, moe4_matched and moe4_top2 as described in the
  [launch guide](../README.md#launching-all-six-comparison-variants).
  Tracked recipes provide seed 1. Prepare standalone seed-2/seed-3 copies manually,
  changing only the top-level run seed and optionally descriptive name; preserve
  split seed 42 and other settings. Any owner-selected device change applies
  consistently to all recipes before launching. No CLI seed/device overrides,
  automatic recipe discovery, recipe generator or multi-run scheduler.
  Supply each recipe and distinct checkpoint/result paths explicitly, sharing
  prepared data, persisted split and tracking store. Preserve experiment recipes.
- Select each run's best-validation checkpoint and evaluate it once on the
  official test set; ordinary training never invokes this.
  Preserve resolved config, git provenance, classification and per-layer routing
  metrics according to the current tracking contract.
- Record total/active parameters, experts/top-k, FFN sizes, FLOPs per token/sample,
  training/inference compute, training throughput and device memory. Track load
  imbalance and routing stability across epochs with train/validation loss and
  final test accuracy. Launch instructions do not automate aggregation or these
  additional measurements.
