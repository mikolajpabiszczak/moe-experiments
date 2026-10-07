# CIFAR-100 experiment specification

This is the authoritative specification for the dense ViT / sparse MoE comparison.
It supersedes the [historical conversation](moe_cifar100_conversation.md).
The [implementation plan](implementation_plan.md) schedules work;
[AGENTS.md](../AGENTS.md) defines the workflow;
[OBSERVATIONS.md](../OBSERVATIONS.md) records history, evidence and library gotchas.
Record approved requirement changes here before implementation. Later approved
revisions supersede earlier proposals; unresolved choices are not permission to
guess. Completed-stage sections describe current contracts, not decision history.

**Implemented:** validated configuration, dense ViT, data preparation/loading,
Task orchestration, dense training and local MLflow logging, with a real-data smoke
check. MoE configuration, parameterized top-k routing, independent experts and capacity-limited
MoE FFN dispatch exist and are integrated into ViT and the training CLI.
MoE training composes cross-entropy with the weighted mean of per-layer
load-balancing losses; validation/test remain classification-only.
Explicit per-layer routing-metric collection exists; S6.4's approved logging
contract is below. Routing supports every configured 1 <= top_k <= num_experts.
Best-validation checkpoint selection and run-linked checkpoint artifacts exist.
A separate final-evaluation stage verifies and evaluates the selected checkpoint
once over the full official test set.

## Goal and comparison

Compare a shared ViT backbone with dense FFNs or sparse experts in every block.
Only the FFN slot changes; attention, data, augmentation, optimizer, schedule,
optimization steps and nominal effective batch size stay identical. Do not tune
variants separately; preserve loader and accumulation-tail policies across runs.

Distinguish matched active expert compute from approximately matched total FFN parameters.
Measure whole-model parameters, compute and throughput: expert-only ratios omit router
overhead and do not imply equal wall-clock cost.
Implement complete models locally with PyTorch building blocks, not imported
whole models. Execution is single-device (CPU, MPS or CUDA), not distributed.
Agents run only approved smoke runs; the owner launches full training.

## Configuration

Schemas/loaders and orchestration (CLI, pipeline assembly, entry points) handle
configs and extract validated values. Implementations receive explicit, required
keyword-only settings, not configs, replacement containers or compatibility wrappers;
no extra factory layer. Retain operational checks without duplicating schema validation.
Domain objects (`DataSplit`, resolved JSON payloads) are not config containers.

All fields have Pydantic descriptions and validated defaults. Unknown fields are
rejected. Integers reject booleans, strings and floats; floating-point fields
reject booleans/strings, accept integer numeric values and require finite values.
Boolean settings are strict booleans.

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

Optimizer parameters are nested under `optim.optimizer`; optimization schemas
live in [config/optimization/](../src/moe_experiments/config/optimization/).
Further optimizers require typed recipes and a name-discriminated union when
implemented, not arbitrary dictionaries or a registry. Muon may need a hybrid
recipe with explicit parameter selection, not merely a new name.

MoE settings apply to every block's FFN. Expert width is explicit, not inferred
from a variant name or matching flag: `moe4_matched` uses width 192.
`ffn_hidden_dim` remains the dense reference width; experts use
`expert_hidden_dim`. Configuration does not resolve open routing choices.

Per-step batch size is `data.batch_size`; nominal effective batch size is
`data.batch_size * optim.accumulate_grad_batches` (default 128). Complete groups
can preserve it through accumulation; a flushed final group can be smaller.
Runtime caps do not change the persisted split, epochs or warmup. All execution
settings and optimization budgets stay identical across compared variants.

### YAML loading

Tracked [recipes](../configs/) include baseline settings and seed 1 in
[dense.yaml](../configs/dense.yaml). Numbers come from YAML; dataset/split/checkpoint/
tracking/repository paths are explicit CLI/Task inputs, not recipes or environment overrides.

S6.6 adds complete explicit [moe2.yaml](../configs/moe2.yaml),
[moe4.yaml](../configs/moe4.yaml) and [moe8.yaml](../configs/moe8.yaml) recipes.
They differ from the dense baseline only in `name` and `model.moe`: two/four/eight
experts, width 768, top-k 1, capacity factor 1.25 and auxiliary weight 0.01.
Seed 1 and all shared model, data, optimization and runtime settings remain
identical, including CPU, 200 epochs and no batch caps.

S6.7 adds complete explicit [moe4_matched.yaml](../configs/moe4_matched.yaml)
and [moe4_top2.yaml](../configs/moe4_top2.yaml) recipes with the same shared
baseline settings, capacity factor 1.25 and auxiliary weight 0.01. Both use
four experts: matched uses width 192/top-k 1; top-2 uses width 768/top-k 2.
Dense-reference `ffn_hidden_dim` remains 768 in both. Expert linear-weight
ratios to dense are 1x total/0.25x nominal active for matched and 4x total/2x
nominal active for top-2, excluding biases/routers and capacity dropping.
Whole-model parameter counts are 2,719,036 and 8,041,276, respectively;
matched is only approximately parameter-matched once biases/routers are included.

`load_config(path: Path) -> ExperimentConfig` reads UTF-8 YAML safely and requires
a top-level mapping. Partial recipes use schema defaults. Duplicate keys at any
depth, merge-key inheritance, includes and arbitrary Python-object construction
are rejected. Empty/non-mapping documents raise `ValueError`; file, decoding,
YAML and validation errors propagate without fallback.

Use decimal floats such as `0.0003`: PyYAML reads `3e-4` as a string. Resolved
configuration round-trips through `model_dump(mode="json")` and `yaml.safe_dump`;
beta lists validate back to tuples. Loading does not seed, construct models,
download data or train. Tests define temporary YAML, never editable recipes.

## Dense model

The baseline has RGB 32 x 32 images, 4 x 4 patches (64 patch tokens plus CLS),
six pre-norm blocks, width 192, three heads (width 64), FFN width 768, learnable
positions and zero dropout. Finish with LayerNorm, CLS and a biased 192-to-100
classifier. All parameters are trainable.

Constructors take explicit validated settings; `forward(x=...)` returns tensors,
not routing/loss containers. Token components preserve `(B, L, D)`, `D=d_model`;
incompatible widths raise `ValueError`. Images use `(B, C, IH, IW)`. Test-only
jaxtyping/beartype checks annotations; wrong-rank attention raises `jaxtyping.TypeCheckError`.

### Attention and FFN

- `MultiHeadSelfAttention(*, d_model: int, num_heads: int, dropout: float,
  attention_dropout: float)` uses a biased combined QKV projection, splits into
  heads, applies noncausal PyTorch scaled-dot-product attention with standard
  inverse-square-root head scaling, merges heads and applies a biased output
  projection. Attention probabilities use `attention_dropout` only in training;
  output uses `dropout`. No normalization, residuals, masks or weight reporting.
  Dense and MoE backbones share this implementation.
- `DenseFFN(*, d_model: int, ffn_hidden_dim: int, dropout: float)` applies biased
  Linear(D, F), exact GELU (`approximate="none"`), hidden dropout, biased
  Linear(F, D), then output dropout. Tokens are independent. It owns no
  normalization, residual, routing or auxiliary loss.
- Both use PyTorch's default linear initialization. Dropout is disabled in
  evaluation; attention-probability and output dropout are independent.

### Transformer block

`TransformerBlock(*, d_model: int, num_heads: int, dropout: float,
attention_dropout: float, ffn: nn.Module)` registers the supplied swappable `ffn`,
which must accept `x` by keyword and return the same shape. It computes:

```text
y = x + attention(norm1(x))
output = y + ffn(norm2(y))
```

The independent LayerNorms normalize D with `eps=1e-5`, learnable scale/bias.
The block forwards attention settings; its `dropout` controls attention output,
not the independently configured FFN. Components own dropout. No internal FFN
selection/registry, extra dropout, final norm or classifier. Ordinary forward
does not collect auxiliary loss.

### Embedding and ViT

- `PatchEmbedding(*, image_size: int, patch_size: int, in_channels: int,
  d_model: int)` uses a biased Conv2d with kernel/stride equal to patch size and
  PyTorch default initialization. Output `(B, P, D)`, where
  `P=(image_size / patch_size)^2`, orders patches left-to-right then top-to-bottom.
  Input channels/fixed square size must match or raise `ValueError`; no resizing,
  padding or positional interpolation.
- `ViTEmbedding(*, image_size: int, patch_size: int, in_channels: int,
  d_model: int, dropout: float, cls_init_std: float)` owns patch embedding, CLS
  `(1, 1, D)`, positions `(1, P+1, D)` and dropout. Expand/prepend CLS, add
  positions to all tokens, then apply dropout: output `(B, L, D)`, `L=P+1`.
  CLS is initialized once from a mean-zero normal with `cls_init_std`; positions
  start at zero and remain learnable.
- `ViT(*, image_size: int, patch_size: int, in_channels: int, num_classes: int,
  d_model: int, num_layers: int, num_heads: int, ffn_hidden_dim: int,
  dropout: float, attention_dropout: float, cls_init_std: float,
  num_experts: int | None = None, expert_hidden_dim: int | None = None,
  capacity_factor: float | None = None, top_k: int = 1)` assembles
  embedding, independent blocks, final default LayerNorm,
  CLS selection and a biased classifier. It maps images to raw logits `(B, N)`,
  `N=num_classes`; embedding errors propagate. Preserve component/default
  classifier initialization without reinitializing the model. No softmax,
  config-to-model factory or configuration object is used.
  All three optional MoE settings omitted or `None` select DenseFFNs with
  the existing dense initialization order. All three supplied select fresh
  MoEFFNs in every block; partial combinations raise `ValueError`.
  `top_k` selects the number of experts per token and defaults to one.
  Experts use `expert_hidden_dim`; `ffn_hidden_dim` remains the dense-reference
  width and does not set expert width. Both FFN variants use the shared dropout.
  Orchestration extracts these primitive settings from validated configuration
  and passes the configured `top_k`, supporting `1 <= top_k <= num_experts`.
  Ordinary forward returns logits only and computes no auxiliary loss.

### Explicit auxiliary-forward path

`MoEFFN.forward_with_aux_loss(x)` returns transformed `(B, L, D)` tokens and
the scalar pre-capacity balancing loss from the same router execution.
`TransformerBlock.forward_with_aux_loss(x)` returns residual-updated tokens
and that scalar, or `None` for a dense FFN.
`ViT.forward_with_aux_loss(x)` returns logits `(B, N)` and the unweighted
mean of the MoE-layer losses, or `None` when there are no MoE layers.
All ordinary forwards remain tensor-only. Shared implementation preserves
dispatch/backbone behavior and executes each router/expert only once.
Losses travel through explicit return values; no hooks, cached losses,
retained routing state or detached training-loss tensors are used.

### Explicit routing-metrics path (S6.3)

`MoEFFN.forward_with_metrics(x)` returns transformed `(B, L, D)` tokens,
the differentiable unweighted scalar auxiliary loss, and a frozen
`RoutingMetrics` dataclass. Router execution and capacity selection happen
once, shared with the output computation. Metrics contain detached tensors on
the input device; no routing state is retained on modules.
`TransformerBlock.forward_with_metrics(x)` returns residual-updated tokens,
the auxiliary loss and metrics, with both latter values `None` for dense FFNs.
`ViT.forward_with_metrics(x)` returns logits, the differentiable unweighted
mean auxiliary loss (or `None` for dense models), and a dictionary of metrics
keyed by zero-based MoE block index (empty for dense models).
Ordinary and auxiliary-only forward interfaces remain unchanged.

For top-k routing over all `T = B * L` tokens, including CLS, with K=top_k:

| Field | Shape/type | Definition |
| --- | --- | --- |
| `expert_fraction` | float `(E,)` | Pre-capacity assignment counts divided by K * T, including overflow. |
| `mean_router_prob` | float `(E,)` | Mean full softmax probability per expert over all tokens. |
| `router_entropy` | float scalar | Mean per-token `-sum_i(p_i * log(p_i))`, in natural-log units; zero probabilities contribute zero. |
| `tokens_dropped` | int64 scalar | Number of tokens with no retained assignment after dispatch. |
| `capacity_overflow` | int64 `(E,)` | Number of assignments actually rejected per expert; sums to tokens_dropped for top-1. |
| `aux_loss` | float scalar | Detached, unweighted pre-capacity balancing loss. |
| `token_count` | Python int | T, for subsequent token-weighted aggregation. |
| `capacity` | Python int | Per-expert assignment capacity `ceil(K * T / E * capacity_factor)`. |

The differentiable auxiliary return is separate from its detached metric.
Metrics are opt-in in both train and eval modes, including when the configured
auxiliary weight is zero; S6.3 does not change the training objective or logging.
Empty MoE inputs are rejected, as on the auxiliary-only path.
S6.4's approved logging contract follows below.
For K>1, a token may retain only some selected assignments. Rejected-assignment
counts can therefore exceed the fully dropped-token count. Mean probabilities
and entropy still use the full softmax distribution over T tokens.

### Routing-metric logging (S6.4)

Classification steps collect metrics from the same forward as their logits,
in training, validation and explicitly invoked test evaluation. Ordinary
training still never evaluates the official test set. Dense steps retain
ordinary forward and emit no routing metrics. No new configuration is needed.

Log epoch-only scalars through Lightning's native MLflow logger:
`{stage}_moe_layer_{block}_{metric}`, with `_expert_{i}` appended for
`expert_fraction`, `mean_router_prob` and `capacity_overflow` entries.
Stage is `train`, `val` or `test`; block and expert indices are zero-based.
For example, `train_moe_layer_0_expert_fraction_expert_0` and
`val_moe_layer_1_tokens_dropped`.

- `expert_fraction`, `mean_router_prob`, `router_entropy` and per-layer
  `aux_loss` use epoch means weighted by each forward's `token_count`.
  Include CLS and overflow tokens in that denominator.
- `tokens_dropped` and per-expert `capacity_overflow` use epoch sums:
  they remain counts, not rates or batch means.
- Per-layer `aux_loss` is detached and unweighted. Its epoch mean averages
  forward-level balancing losses, not a loss recomputed from pooled epoch
  assignment fractions and probabilities.
- Lightning resets aggregation between epochs and keeps stages independent.
  Token-count and capacity metadata are not additional logged metrics.

Diagnostics are collected even when `aux_loss_weight=0` and during evaluation.
This supersedes S6.2's zero-weight auxiliary-computation bypass: the metrics
path computes an auxiliary loss, but only positive-weight training adds its
differentiable layer mean to the objective. Validation/test and zero-weight
training remain classification-only. Existing classification metric names and
sample weighting, including enabled training's `train_aux_loss`, are unchanged.
Routers and experts execute once per step; no routing state is cached.

### Dense parameter accounting

For `D=192`, `F=768`, six blocks, three channels, 4 x 4 patches and 100 classes,
counts include biases and LayerNorm scales unless excluded:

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

FFN weights total 1,769,472; with 5,760 biases, 1,775,232, not whole-model FLOPs/throughput.
[Tests](../tests/models/test_parameter_counts.py) compare weights, biases, per-block,
grouped and registered-model counts with independent formulas for tiny/baseline models.

## Data

Split 50,000 official training examples into 45,000 train/5,000 validation by
default, with the same fixed split seed for every run. Keep all 10,000 official
test examples untouched until final evaluation; preparation only downloads files.

### Persisted training split

`create_split(*, train_size: int, val_size: int, split_seed: int) -> DataSplit`
shuffles `0..49999` uniformly with private `random.Random(split_seed)`: first
`train_size` indices for training, rest for validation. No stratification/global RNG
changes. Direct calls reject nonpositive sizes or totals other than 50000 with
`ValueError`; alternate positive sizes totaling 50000 are supported. Persisted order
is authoritative; record the Python/toolchain for regeneration.

`DataSplit` requires `split_seed`, `train_indices`, `val_indices`. It rejects
unknown fields, invalid seeds/types (including boolean indices), out-of-range
indices, empty partitions, missing indices, duplicates and overlap. Together
the partitions contain each official training index exactly once.
`save_split(*, split: DataSplit, path: Path) -> None` writes indented UTF-8 JSON
with a final newline, preserving order; `load_split(*, path: Path) -> DataSplit`
reads/validates it. File, decoding, JSON and validation errors propagate.

The Typer split command requires `--config`, `--output`; Task exposes
`data:split CONFIG=<recipe> OUTPUT=<path>`. It needs no images, creates parents
and can replace the explicit file when executed. Task declares recipe/code/
toolchain inputs, JSON output and checksum freshness.

### Image transforms

Only `cifar100` is supported; new datasets require loaders, normalization and
constraints together. The shared table fixes RGB mean `(0.5071, 0.4867, 0.4408)`
and std `(0.2675, 0.2565, 0.2761)`, rounded values, not run-computed statistics.

- `build_train_transform(*, image_size: int, dataset: Literal["cifar100"],
  crop_padding: int, horizontal_flip_prob: float) -> v2.Compose` converts to an
  image tensor, randomly crops to the image size with constant-zero padding,
  randomly flips horizontally, scales uint8 to float32 `[0, 1]`, then normalizes.
  Baseline: RandomCrop(32, padding=4), flip probability 0.5. No Mixup or CutMix.
- `build_eval_transform(*, dataset: Literal["cifar100"]) -> v2.Compose` converts,
  scales and normalizes identically, without augmentation or RNG consumption.
  It preserves size/order and is shared by validation and final test evaluation.
- Both accept PIL RGB and channel-first uint8 tensors through torchvision v2,
  outputting baseline float32 `(3, 32, 32)` without resizing. Factories never
  reset seeds; callers/workers control training randomness.

### Official dataset preparation

`download_cifar100(*, root: Path) -> None` downloads/extracts and verifies
torchvision's official archive at the explicit root.
`verify_cifar100(*, root: Path) -> None` checks training/test/metadata checksums;
missing/corrupt files fail descriptively. Verification never downloads,
extracts or loads images.

Use torchvision metadata for URL, checksums and layout, and its public utilities.
Reuse valid extracted files; repair invalid files from a valid cached archive or
refetch an absent/corrupt archive. Verify every output, including metadata, before
reuse and after extraction; torchvision's train/test-only shortcut is insufficient.
Preparation does not construct subsets, transforms, loaders or evaluation.

The Typer download module has `download`/`verify` actions, each requiring
`--config`, `--root`. Validate the supported dataset before touching data;
no production URL/checksum overrides. Task `data:download` declares recipe/code/
toolchain sources and train/test/meta outputs, checking integrity rather than
trusting file existence or checksum freshness alone.

### Lightning data integration

`CIFAR100DataModule(*, root: Path, split_path: Path | None, seed: int, image_size: int,
in_channels: int, num_classes: int, dataset: Literal["cifar100"],
train_size: int, val_size: int, split_seed: int, crop_padding: int,
horizontal_flip_prob: float, batch_size: int, num_workers: int,
pin_memory: bool, train_drop_last: bool)` has no path defaults, downloads,
automatic split generation or evaluation.

- `prepare_data()` verifies existing files. `setup(stage="fit")` prepares train/
  validation, `"validate"` only validation, `"test"` only official test data
  without reading the training split. Unsupported stages and loaders called
  before setup fail explicitly. Repeated setup reuses datasets/loaded split.
- Require image size 32, three channels and 100 classes; other backbone sizes
  remain configurable. Check official dataset lengths (50000/10000) and persisted
  split seed/lengths against supplied settings.
- Train/validation use independent training-pool instances, transforms and
  persisted indices, duplicating roughly 150 MB rather than mutating one transform.
- All loaders use `batch_size`. Shuffle training only; validation/test retain
  persisted/source order and never drop examples. Default training drops its
  last incomplete batch: 351 full batches, 44928 images, 72 shuffled omissions
  per epoch at batch size 128. Reject settings yielding zero training batches.
  Keep the same tail policy across variants. Persistent workers are disabled.
- Each loader has an independent run-seeded generator that advances across epochs,
  not a reset on loader calls. Workers use Lightning seed initialization at
  single-device rank 0. The DataModule does not seed global RNGs; with zero
  workers, augmentation uses the main process seeded by the training entry point.
  Deterministic-execution checks and multi-seed comparisons remain S7.1.

## Dense training

### Loss and classification metrics

`classification_loss(*, logits: Float[Tensor, "B N"], targets: Int[Tensor, "B"])
-> Float[Tensor, ""]` takes raw logits and int64 indices in `[0, N)`, returning
differentiable scalar batch-mean cross-entropy without prior softmax, class weights
or label smoothing.

`ClassificationModule(*, model: ViT, lr: float, weight_decay: float,
betas: tuple[float, float], eps: float, warmup_epochs: int, min_lr: float,
aux_loss_weight: float = 0.0)`
wraps an explicitly constructed ViT. `forward(x)` maps images `(B, C, IH, IW)`
to raw logits `(B, N)`. Train/validation/test steps accept tuple or default-collated
list batches of images and int64 labels `(B,)`, plus Lightning's batch index.
One private helper returns scalar mean loss without detaching it.

The entry point passes the configured MoE auxiliary weight (default 0.01),
or zero for dense training. MoE steps use the explicit metrics
forward; positive weight enables the training objective
`train_loss = cross_entropy + aux_loss_weight *
mean(layer_aux_losses)`. Apply the weight once, not in the model or each layer.
Zero-weight MoE training computes diagnostics but does not add balancing loss.
Dense training remains classification-only and uses ordinary forward.
Validation/test report cross-entropy regardless of auxiliary weight.
Enabled MoE training additionally logs `train_classification_loss` and
`train_aux_loss` (the unweighted layer mean), using the same batch-size-weighted
epoch aggregation as total loss. Per-layer routing metrics follow S6.4 above.

Log epoch-only `train_loss`, `train_accuracy`, `val_loss`, `val_accuracy`,
`test_loss`, `test_accuracy`. Loss is batch-size-weighted so every example has
equal weight. Top-1 accuracy is a fraction in `[0, 1]`: independent registered
TorchMetrics `MulticlassAccuracy` objects named `train_accuracy`, `val_accuracy`,
`test_accuracy` use `average="micro"`, `top_k=1` and infer classes from logits
(including valid one-class ViTs). Log the objects themselves; Lightning computes
and resets them without manual epoch hooks. TorchMetrics is a direct dependency.

### AdamW and optimizer-update schedule

`configure_optimizers()` returns Lightning's `OptimizerLRSchedulerConfig` with
one AdamW group covering all model parameters, including bias/normalization,
and a scheduler with `interval="step"`, `frequency=1`. Native automatic
optimization owns accumulation and global norm clipping at `gradient_clip_val`;
no custom optimizer-step, accumulation or clipping hooks.

Require finite positive integer `Trainer.estimated_stepping_batches` and training-
batch counts. Updates per epoch: `ceil(num_training_batches / accumulate_grad_batches)`;
multiply by `warmup_epochs` for warmup updates. Use actual batches including runtime
limits, not dataset size. Lightning flushes incomplete groups at each epoch end.

`build_lr_scheduler(*, optimizer: Optimizer, total_steps: int, warmup_steps: int,
min_lr: float) -> LRScheduler` builds a PyTorch `LambdaLR`.
Require `S=total_steps > 0`, `0 <= W=warmup_steps < S`, or raise `ValueError`.
For each group's positive base rate `a`, the validated absolute minimum `m` is
nonnegative and at most `a`. Let `s` be the zero-based upcoming update:

| Phase | Rate |
| --- | --- |
| Warmup, `s < W` | `a * (s + 1) / W` |
| Decay with warmup | `m + (a - m) * (1 + cos(pi * (s - W + 1) / (S - W))) / 2` |
| No warmup, `S > 1` | `m + (a - m) * (1 + cos(pi * s / (S - 1))) / 2` |
| One-update schedule, or after completion | `m` |

Warmup starts nonzero and ends at `a`; when `m < a`, the next decay rate is below
the peak. Without warmup, the first update uses `a` unless `S=1`. The final update
uses exactly `m`, then holds it. Construction prepares the first rate; call
`scheduler.step()` after optimizer updates, not accumulated minibatches.
Only scheduled LR changes. To restore states, reconstruct optimizer/scheduler
with original base rates/settings, then load both state dictionaries; schedule
settings are part of run configuration, not scheduler state. CLI resume is absent.
Fit integration tests require at least 50% fixed-batch loss reduction within
20 updates and verify actual rates, clipping and metric resets across epochs.

### Entry point and checkpoint safety

The Typer module [training.entrypoint](../src/moe_experiments/training/entrypoint.py)
requires `--config`, `--root`, `--split`, `--checkpoint`, `--tracking-database`,
`--artifact-root`, `--experiment-name`, `--repository`. It:

- Takes numerical settings only from YAML and constructs dense or top-k MoE
  FFNs in every block, supporting every validated `1 <= top_k <= num_experts`.
  Invalid top-k values are rejected during configuration validation, before
  execution or tracking. MoE training applies the configured auxiliary weight;
  zero disables its objective contribution, not routing diagnostics or their
  auxiliary-loss computation. Validation/test loss remains cross-entropy.
- Verifies prepared data and the persisted split without downloading/generating it.
- Checks device availability and output safety before creating an MLflow run.
  Rejects existing paths, including symlinks; requires `.ckpt` without filename
  template braces. No overwrite, resume or version-suffixed output names.
- Seeds from the run configuration before model initialization and iteration,
  then constructs components with explicit values.
- Enables deterministic algorithms through Lightning's `deterministic="warn"`,
  equivalent to `torch.use_deterministic_algorithms(True, warn_only=True)`,
  with cuDNN benchmarking disabled. Unsupported deterministic operations emit
  visible warnings and continue; no device fallback or CPU indexing is added.
  Seeding and deterministic implementations improve reproducibility but do not
  guarantee exact replay when nondeterministic operations execute.
- Runs single-device fit with configured epochs, precision, clipping, accumulation,
  batch caps and cadence, plus native LR monitoring and checkpoint saving.
- Enables Lightning's native terminal progress bar for training and validation
  and prints its model summary at startup for both dense and MoE runs.
  Terminal progress is independent of the epoch-only MLflow metric logging.

The native `ModelCheckpoint` callback monitors sample-weighted epoch
`val_accuracy` with `mode="max"`, `save_top_k=1` and
`save_on_train_epoch_end=False`. After each validation epoch, a strictly
better accuracy replaces the same explicit output; ties retain the earliest
best epoch. Validation loss and MoE diagnostics do not break ties or select
checkpoints. All configured epochs still run: no early stopping or automatic
reload of selected weights into the final in-memory model.

The output is the **best-validation epoch's full checkpoint**, including model,
optimizer, scheduler and callback state. Its epoch and global step belong to the
selected epoch, not necessarily the completed training budget. `save_last=False`:
no extra last/final files or version-suffixed outputs. A failed run may retain
its best completed checkpoint; retries need a new path. Successful fit uploads
the retained checkpoint through native MLflow finalization before marking the
run finished. Fit never constructs/evaluates official-test images; final test
evaluation is a separate S7.3 action.

### Real-data smoke contract

[dense_smoke.yaml](../configs/dense_smoke.yaml) keeps the full baseline backbone,
augmentation, optimizer and clipping, with seed 1. Smoke-only settings: batch size
2, two epochs/one warmup epoch, MPS float32, logging cadence 1, three train/two
validation batches per epoch, accumulation 1. The split stays 45000/5000 with seed
42: six updates, 12 training-image and eight validation-image presentations.

Use prepared data without downloading; retain gitignored `data/splits/cifar100-smoke.json`,
`models/dense-smoke/final.ckpt`, `mlflow/smoke/` and experiment `dense-smoke`.
The historical S4.7 smoke output verified final epoch 1/global step 6 before
best-validation selection existed. New smoke runs retain six optimizer updates,
but their output epoch/step follow S7.2 selection. Verify changed seeded parameters,
reloadable finite `(2, 100)` logits, exact config/provenance, finite metrics,
successful status and byte-identical checkpoint artifact retrieval. Unchanged
Task inputs must preserve checkpoint bytes/mtime without a new run; changed inputs
targeting it must fail without overwrite/new run. No test evaluation or full run.
Existing smoke artifacts are not rewritten. Smoke accuracy is not model-quality
evidence; run details remain in [OBSERVATIONS.md](../OBSERVATIONS.md).

## Tracking

### Dense logging

`build_mlflow_logger(*, database_path: Path, artifact_root: Path, experiment_name: str,
run_name: str, repository_path: Path, resolved_config: dict[str, JsonValue],
source_run_id: str | None = None) -> MLFlowLogger`
uses Lightning's native logger. `JsonValue` covers JSON primitives, lists and string-keyed
dictionaries through a native recursive alias.

- Resolve explicit storage paths against the caller's working directory, creating
  parents as needed. Use SQLite metadata and a separate local artifact URI;
  never infer paths from names or environment variables.
- Create/reuse the named experiment at the supplied artifact location; reject
  mismatches rather than silently using older storage. Each call starts a new run.
  The optional source run links/reserves a final evaluation and disables
  checkpoint uploads; None preserves ordinary training behavior.
- Preserve the full nested config as `config/resolved.json`, not flattened,
  stringified or truncated parameter strings.
- If configuration upload or logger construction fails after run creation,
  terminate the run as `FAILED` and re-raise the original exception. If
  termination also fails, report that cleanup error through Loguru without
  replacing the initialization exception.
- Read-only git commands record `git_commit` and lowercase `git_dirty`
  (`true`/`false`); staged, unstaged and untracked non-ignored files count.
  Missing repository/HEAD or storage/tracking errors propagate without fallback.
- Writes are synchronous. Lightning forwards epoch metrics and finalizes successful/
  failed fits. Native `LearningRateMonitor(logging_interval="step")` follows
  Trainer cadence, not a guarantee of one record per optimizer update.
  Native `MLFlowLogger(log_model=True)` uploads the retained top-1 checkpoint
  during finalization, not every improvement during fit and not an MLflow model
  registry entry. Upload/storage errors propagate; no successful completion
  message is emitted after a failed fit/finalization.
- Intentional Ctrl+C (`KeyboardInterrupt`) during training terminates the run
  as `KILLED`, not `FAILED`, while retaining Lightning's nonzero process exit
  and native upload of any already selected checkpoint. Other training errors
  remain `FAILED`; successful fits remain `FINISHED`. This does not add
  mid-epoch checkpoint saving or SIGTERM/force-kill handling.

For a checkpoint named `<stem>.ckpt`, native artifacts are
`<stem>/<stem>.ckpt`, `<stem>/metadata.yaml` and `<stem>/aliases.txt`.
This run-relative location derives from the explicit checkpoint filename,
not the experiment name or an invented local path. Metadata records the
selected validation score, original filename and callback settings; aliases
are native descriptive metadata, not separate checkpoints.
Retrieve checkpoint bytes by MLflow run ID and artifact path. On a failed
fit, native finalization may also upload an already saved best checkpoint;
inspect run status rather than treating artifact presence as success.

MoE metric logging follows S6.4 above. The official-test evaluation entry point
is specified below.

### Final test evaluation (S7.3 approved contract)

Evaluation is a separate, explicitly invoked stage. The Typer module
[training.evaluate](../src/moe_experiments/training/evaluate.py) requires
`--tracking-database`, `--run-id`, `--checkpoint-artifact`, `--root`,
`--output` and `--repository`. The source training run must be successful.
The explicit checkpoint artifact must be its native best-validation artifact;
validate selection metadata, checkpoint callback state and validation history
before test inference. Validation history must contain one valid accuracy
record per configured epoch, with strictly increasing steps after sorting;
duplicate steps cannot replace a missing epoch. Construct the model from that run's
`config/resolved.json`, loading its checkpoint weights strictly. There is no
independently editable evaluation recipe or device/batch-size override.

Use the recorded seed, device, float32 precision and batch size, with
warning-only deterministic algorithms and cuDNN benchmarking disabled.
Run one test epoch over all 10000 official examples in original order, using
normalization-only transforms and retaining the incomplete final batch.
Training/validation caps do not limit testing. Count actual evaluated examples;
never fit, configure an optimizer, generate a split or download data. Test-only
data setup does not read the training/validation split.
`CIFAR100DataModule` keeps `split_path` as a required constructor keyword but
accepts `None` for test-only use; fit/validate reject a missing split path
explicitly. Evaluation passes `None`, never a dummy path.

Create a separate evaluation run in the source experiment, linked through
`mlflow.parentRunId` and `source_run_id`. Both the CLI and
`build_mlflow_logger(source_run_id=...)` reject evaluation children carrying
`source_run_id` as sources, before creating another run or reservation.
Preserve the full source resolved
configuration and evaluation git commit/dirty provenance. Before test inference,
reserve the source run with its `evaluation_run_id` tag. Reject any later attempt,
including another output path or `task --force`. This is a sequential,
single-owner contract, not an atomic concurrent/distributed guarantee.
Preflight failures do not reserve the run. Once reserved, failures remain
visible as a failed evaluation run and do not release the reservation or retry
automatically; recovery requires a separately approved policy.

Reuse sample-weighted `test_loss`/`test_accuracy` and the existing per-layer
test routing metrics. The test loss is cross-entropy, not the training
auxiliary objective. Persist a new explicit `.json` output without overwriting
files or symlinks, and log the same payload as `evaluation/results.json`.
It contains source/evaluation run IDs, checkpoint artifact path and SHA-256,
selected epoch/global step, actual sample count and all test metrics.
Mark success only after metric, artifact and local-result writes succeed;
errors propagate and the evaluation run is marked failed. Neither source
checkpoint bytes nor the completed training run's status/metrics are changed.

The Task `evaluate` requires explicit `RUN_ID`, `CHECKPOINT_ARTIFACT`, `ROOT`
and `OUTPUT`, using `TRACKING_DIR` for the existing local database. It declares
inputs and result output but has no train, split or download dependencies.
Checksum sources are immutable dataset/code/toolchain inputs, not the database
that evaluation itself updates. The Task label includes run ID, checkpoint
artifact, output and tracking directory so stage identities have separate
freshness keys. Hash the quoted identity into a bounded label rather than
using long paths as checksum filenames. The database remains an explicit
CLI input.
Unchanged successful work can be skipped by Task freshness; changed inputs
or forced execution still cannot bypass the reservation/no-overwrite guards.
Agents verify only tiny synthetic models and temporary local tracking, never
evaluate the actual official test set during implementation.

### Pipeline and local artifact contract

Use Taskfile for stages and MLflow for metadata/retrievable artifacts.
Declare dependencies explicitly; Task does not infer the DAG from files.
Use `sources`/`generates` and checksum freshness, including recipe, implementation
and toolchain inputs. Sibling dependencies may run concurrently; ordering requires
edges, not list order. Freshness is not provenance or artifact tracking.

Download, split, train and evaluate are separate stages; add tasks alongside their
code, not successful placeholders. Current `train` depends on independent
verification-only `data:verify` and `data:split`, declares its checkpoint output,
and never downloads or invokes official-test evaluation. Changed inputs or
`task --force` cannot bypass checkpoint output protection.

Every stage path is explicit, not guessed from names. Relative Task paths resolve
from the repository root; direct CLI paths from the caller's working directory.
The root [Taskfile.yml](../Taskfile.yml) lists tasks by default (no training), with
nonmutating `check`, `test` forwarding arguments after `--`, and `tracking:ui`.
The UI uses localhost, one worker, SQLite and direct local artifacts without a proxy.
`TRACKING_DIR` requires an absolute local directory; `PORT` a valid server port.
Defaults: repository `mlflow/`, port 5000, `mlflow.db` and `artifacts/`.

Run artifacts use gitignored top-level `data/` (dataset/splits), `models/`
(checkpoints), `mlflow/` (metadata/artifacts). These conventions are not paths for
code to invent; new stage paths/formats are approved when needed. Explicitly
configure tracking URIs and experiment artifact locations. Retrieve artifacts by
run ID/path through MLflow, not internal storage layout. Local checkpoint stage
outputs differ from run-linked MLflow artifacts; log selected checkpoints and
evaluation outputs when those stages exist. Data/splits can be rebuilt from their
explicit inputs. Local storage is not off-machine backup: preserve both database
and artifact files.

## Approved testing permissions

Tests use self-contained inputs, tiny models/tensor datasets and independent
expectations, not editable recipes/downloaded data. Retain shape, manual normalization/
spatial, seeded augmentation, deterministic evaluation, real PIL and config/round-trip
checks. Tracking uses real temporary SQLite/artifacts and independent config/provenance/
metrics, without manufactured commits or tracking doubles.

The following narrow dependency-boundary permissions remain approved:

- Dataset preparation tests use real tiny CIFAR-format archives over localhost,
  with test-only URL/checksum metadata overrides; torchvision downloading,
  extraction, integrity and dataset loading stay real.
- DataModule tests may replace only its imported dataset constructor with a factory
  returning real lazy torchvision `FakeData`. Offline CLI integration can reuse
  that boundary and tiny CIFAR verification files/metadata overrides; DataModule,
  transforms, subsets, samplers, loaders, model, training, tracking and checkpoints
  remain real. Task dry-run/failure tests stay offline.
- Separately approved data-loading smoke checks may read a few train/validation
  batches from already downloaded owner data and an explicit temporary split;
  they do not download, train or load official-test images.
- Tracking initialization regression tests may inject failures only at
  configuration upload, logger construction and run termination. SQLite storage,
  experiment/run creation and status retrieval remain real.

Compatibility allowances do not weaken the global warnings-as-errors policy:

- Direct steps assert Lightning's missing-Trainer warning. Integration tests
  narrowly capture the optionally absent low-worker advisory, and unused-GPU
  advisory only when CPU is explicitly selected; never override the device.
- Integration tests capture only the exact `LeafSpec` deprecation `FutureWarning`
  from Lightning/PyTorch pytree utilities, checking text/category/source.
- Tracking/CLI tests capture only SQLAlchemy's exact `noload` strategy deprecation
  from MLflow's `sql_trace_metrics_utils` initialization, checking text/category/
  source. Compose warning handling in one collector per integration scope.
- MPS MoE CLI tests capture and assert only the known warning-only determinism
  messages for `index_put_with_accumulate_mps` and `scatter_reduce_mps`, from
  MoE dispatch and PyTorch autograd. Ordinary MPS training tests still execute.
  Only MPS MoE exact-replay cases are expected failures without execution,
  because the backend cannot guarantee deterministic indexing/reduction.
  CPU replay, dense MPS replay and loader replay remain enforced.
- Six line-specific `# ty: ignore[missing-argument]` annotations cover verified
  false missing-self diagnostics on wrapped TorchMetrics `update`/`compute`
  calls. No other type rules are suppressed.

No production suppression, global filter or dependency change is authorized.
Revisit allowances when dependencies fix APIs/typing. The native JSON alias and
private typed target-shape constant preserve runtime checking without exemptions;
rationale and exact warning evidence are in [OBSERVATIONS.md](../OBSERVATIONS.md).

## Future comparison and open decisions

These requirements remain approved but are not claims of implemented behavior.

### Experiment variants

Ratios count only two expert/dense linear weight matrices, excluding biases/routers.
Active expert weights/token proxy matrix-multiplication compute, not whole-model FLOPs.

| Variant | Experts | Top-k | Expert hidden dim | Total FFN weights | Active FFN weights/token |
| --- | ---: | ---: | ---: | ---: | ---: |
| dense | 1 | - | 768 | 1x | 1x |
| moe2 | 2 | 1 | 768 | 2x | 1x |
| moe4 | 4 | 1 | 768 | 4x | 1x |
| moe8 | 8 | 1 | 768 | 8x | 1x |
| moe4_matched | 4 | 1 | 192 | 1x | 0.25x |
| moe4_top2 | 4 | 2 | 768 | 4x | 2x |

A dense FFN has `2 * 192 * 768 = 294,912` weights/block, 1,769,472 for six blocks.
Four 192-wide experts match total weights, but top-1 uses `2 * 192 * 192 = 73,728`/token:
`moe4_matched` matches total FFN parameters approximately, not active compute.
Whole-model cost includes unchanged attention.

### Routing: approved pieces and open contract

Use a linear router with softmax probabilities and top-k selection on normalized
FFN input. Begin with top-1 gather/scatter dispatch without capacity limits,
then add capacity handling. Preserve token order.

**Approved top-1 contract:** for selected expert `e = argmax(p)`, use the raw
softmax gate: `p_e * E_e(x)`. With identical experts and no dropping, output is
`p_e * DenseFFN(x)`, not exact dense equivalence. Task-loss router gradients flow
through `p_e`, not discrete selection. Test task/auxiliary gradients separately,
avoiding degenerate zero-gradient inputs.

`Top1Router(*, d_model: int, num_experts: int)` receives already-normalized
`(B, L, D)` tokens. Its biased linear projection uses PyTorch's default
initialization. `forward(x=...)` returns a tuple of full softmax probabilities
`(B, L, E)`, int64 selected expert indices `(B, L)` and raw selected probabilities
`(B, L)`. Exact ties select the lowest expert index. An incompatible embedding
width raises `ValueError`. The router owns no normalization, expert execution,
capacity handling, auxiliary loss or retained per-forward state; the FFN still
returns a single `(B, L, D)` tensor.

`ExpertBank(*, d_model: int, num_experts: int, expert_hidden_dim: int,
dropout: float)` is an `nn.ModuleList` subclass containing independently
constructed `DenseFFN` experts. Each uses `ffn_hidden_dim=expert_hidden_dim`,
the shared dropout setting and default initialization, without internal seed
resets or copied parameters. Execute an expert with `bank[expert_index](x=...)`;
standard `ModuleList` indexing applies. Experts preserve `(B, L, D)` and
propagate their embedding-width errors. The bank has no separate `forward`,
routing or combination logic. Registration, device movement, train/eval
propagation and state dictionaries use standard PyTorch module behavior.

`MoEFFN(*, d_model: int, num_experts: int, expert_hidden_dim: int,
dropout: float, capacity_factor: float, top_k: int = 1)` registers a router and
`experts: ExpertBank`. Top-1 uses `Top1Router`; larger K uses `TopKRouter`.
`forward(x=...)` maps already-normalized `(B, L, D)` tokens to a single tensor
of the same shape. For top-1, flatten `T = B * L` tokens, gather each expert's selected
tokens, execute them as `(1, selected_tokens, D)`, multiply outputs by the raw
selected probabilities and scatter back into original token order. Skip
experts with no assignments. Noncontiguous inputs are supported. Width errors
propagate from the router. Ordinary forward adds no normalization, residual,
auxiliary loss, metrics or retained routing state. Expert dropout follows the
existing FFN contract.

For top-1 routing, each expert retains at most
`C = ceil(T / E * capacity_factor)` tokens, with default factor 1.25. This rule
applies in both training and evaluation. For overloaded experts, keep the
highest raw selected probabilities; exact ties favor the earliest flattened
batch/token positions. Ranking is discrete and has no gradient. Retained
tokens keep their original raw gates without renormalization. Overflow tokens
are not executed by an expert and return exactly zero FFN output, leaving the
surrounding Transformer residual unchanged. They contribute no task-loss
gradient through this FFN. A factor at least E gives capacity at least T and
preserves no-dropping behavior. Positive factors below one remain valid.

The owner intends to implement overflow rerouting in a future, separately
approved step. Fallback selection, allocation order, gate weighting and
exhausted-capacity behavior remain undecided; no rerouting occurs initially.

Initially, routing has no added noise in training or evaluation. The owner
intends to implement noisy routing in a future, separately approved step;
its distribution, magnitude and train/evaluation policy remain undecided.

### Approved parameterized top-k contract (S6.5)

Support every validated `1 <= K = top_k <= E = num_experts`, not only top-2.
The top-1 formulas and public `Top1Router` interface above remain unchanged.
`TopKRouter(*, d_model: int, num_experts: int, top_k: int)` uses the same biased
linear projection and default initialization. Its `forward(x=...)` returns full
softmax probabilities `(B, L, E)`, selected int64 indices `(B, L, K)` and raw
selected probabilities `(B, L, K)`. Select distinct experts in descending
probability order; exact ties favor lower expert indices. Width errors propagate
as for top-1. There is no noise, normalization or retained routing state.

The FFN output for token t is
`sum_{i in retained selected experts(t)} p[t, i] * Expert_i(x[t])`.
Use raw softmax gates with no renormalization before or after capacity filtering.
With identical experts and no dropping this is `sum_selected(p) * DenseFFN(x)`;
at K=E it equals DenseFFN(x). Task gradients flow through retained gates and
expert outputs, not discrete selection or capacity ranking.

Per-expert capacity is `C = ceil(K * T / E * capacity_factor)` assignments in
both training and evaluation. Pool all selection ranks for each expert and
retain highest raw probabilities, breaking exact ties by earliest flattened
batch/token position. Accept or reject each assignment independently; do not
reserve capacity for first choices, reroute rejected assignments or normalize
surviving gates. Execute an expert once for its retained tokens. A token with
some retained assignments receives their weighted sum; a token with none
receives zero FFN output. A capacity factor at least E/K ensures C>=T and no
dropping. Preserve original token order and support noncontiguous inputs.

For balancing and expert fractions, count all requested assignments before
capacity filtering, including overflow, and divide by K*T. Mean router
probabilities remain averages over T tokens. The loss is
`E * sum_i(f_i * P_i)`; balanced fractions give one for every K. Counts are
discrete and gradients flow only through probabilities. At K=E, every expert
has fraction 1/E, so the auxiliary loss is identically one and its router
gradient is zero. Task-loss gradients are tested independently.

`load_balancing_loss(*, router_probabilities, expert_indices)` receives the
router's original softmax probabilities `(B, L, E)` and corresponding int64
top-1 indices `(B, L)` or top-k indices `(B, L, K)`. It returns a scalar
`E * sum_i(f_i * P_i)`, where
`f_i` is the requested-assignment fraction and `P_i` the mean probability for expert
i, both computed over all `T = B * L` tokens before capacity filtering.
Overflow tokens remain included. Counts are discrete; gradients flow only
through probabilities. Empty inputs and incompatible token shapes are
rejected. Invalid indices raise `RuntimeError` before one-hot encoding;
PyTorch dtype/device errors propagate. The explicit index check synchronizes
the device so invalid MPS scatter indices cannot fail asynchronously at shutdown.

For the training objective, average the per-layer losses across MoE layers
and apply `aux_loss_weight` once to that mean. This aggregation keeps the
coefficient's scale independent of model depth. The explicit ViT auxiliary
path performs the mean; ClassificationModule applies the configured weight.
Balanced fractions and probabilities give a per-layer loss of one. Balance
loss gradients are tested separately from task-loss gradients, including
router gradients from overflow tokens.

Required sanity checks: approved-formula identical-expert output, selected/unselected
expert task-loss gradients, approved-source router gradients, token order and a simple
per-token reference. Do not assume exact dense equivalence.

### Training, evaluation and measurements

- Keep the shared baseline optimizer, schedule and budget. Compose cross-entropy
  with MoE load-balancing loss at fixed `aux_loss_weight=0.01` for all MoE variants.
- Seed initialization, augmentation and loaders from config. Exploration may use
  one seed; final comparisons use seeds 1, 2, 3 and report test-accuracy mean/std.
  S7.1 verifies reproducible execution with seed 67, not a multi-seed comparison.
  Fresh bounded CPU runs must replay model state and classification/routing metric
  histories exactly on the same software stack; dense MPS replay is also checked.
  MPS MoE exact-replay checks are expected failures: this PyTorch build lacks
  deterministic implementations of `index_put_with_accumulate_mps` (dispatch and
  indexing backward) and `scatter_reduce_mps` (top-k gather backward). Warning-only
  mode permits training but does not certify exact MPS MoE reproducibility. Loader
  shuffle and augmentation streams replay across runs and advance across epochs,
  including worker loading. This is not a guarantee across devices, hardware or
  library versions. Seeds 1, 2, 3 remain the final comparison protocol; explicit
  multi-seed recipe preparation is documented in S7.4.
- S7.4 documents launches for dense, moe2, moe4, moe8, moe4_matched and
  moe4_top2 in the [launch guide](../README.md#launching-all-six-comparison-variants).
  The tracked complete recipes provide seed 1. Prepare standalone seed-2 and
  seed-3 copies manually, changing only the top-level run seed and optionally
  the descriptive name; do not change split seed 42 or other settings.
  Any owner-selected device change must apply consistently to all comparison
  recipes before launching. There are no seed/device CLI overrides or automatic
  recipe discovery. Supply each recipe and distinct checkpoint/result paths
  explicitly, sharing the prepared dataset, persisted split and tracking store.
  Preserve the recipes with experiment records. This is launch documentation,
  not a recipe generator, multi-run scheduler or results-aggregation tool.
- Select the best-validation-accuracy checkpoint per run (S7.2), then evaluate
  it once on the official test set (S7.3). Ordinary training never invokes this.
- Log full resolved config, git commit/dirty flag, classification metrics and
  per-layer `expert_fraction`, `mean_router_prob`, `router_entropy`,
  `tokens_dropped`, `capacity_overflow`, `aux_loss`.
- Record total/active parameters, experts/top-k, FFN sizes, FLOPs per token/sample,
  training/inference compute, training throughput and device memory. Track load
  imbalance and routing stability across epochs with train/validation loss and
  final test accuracy.
