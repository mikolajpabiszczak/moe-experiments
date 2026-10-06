# CIFAR-100 experiment specification

This is the source of truth for the initial dense ViT / sparse MoE comparison.
It supersedes the [historical conversation](moe_cifar100_conversation.md).
The [implementation plan](implementation_plan.md) schedules work;
[AGENTS.md](../AGENTS.md) defines the workflow. Later approved revisions here
supersede earlier proposals. Record approved decisions here in the same step,
before implementation; unresolved choices below are not permission to guess.

## Goal and comparison

Compare a shared ViT backbone with either a dense FFN or sparse experts in
every Transformer block. Only the FFN slot changes; attention, data,
augmentation, optimizer, schedule, optimization steps and effective batch size
stay identical. Do not tune the recipe separately for a variant.

Distinguish comparisons at matched active expert compute from comparisons at
approximately matched total FFN parameters. Measure actual whole-model
parameters, compute and throughput; expert-only ratios omit router overhead
and do not imply equal wall-clock cost.

## Data and backbone

- CIFAR-100: split the 50,000 training examples into 45,000 train and 5,000
  validation using a separate fixed split seed shared by all runs.
- Keep all 10,000 official test examples untouched until final evaluation.
- Training transforms: RandomCrop(32, padding=4), horizontal flip, normalize.
  Evaluation: normalize at native 32 x 32. No resizing is used in the
  initial baseline.
- No Mixup or CutMix in the initial comparison.
- Initial backbone revised at S2.5 to the early small custom ViT proposal:
  three input channels, 32 x 32 images, 4 x 4 patches, 64 patch tokens plus
  a CLS token.
- Six pre-norm Transformer blocks: `d_model=192`, `num_heads=3`, head
  dimension 64; learnable positional embeddings.
- Each block: attention on normalized input plus residual, then the swappable
  FFN on normalized input plus residual. Finish with LayerNorm, CLS selection
  and a 192-to-100 classifier.
- Dense FFN: Linear(192, 768), GELU, Linear(768, 192).
- Dropout and attention dropout: 0.0.
- Implement complete models locally using PyTorch building blocks; no imported
  whole models and no distributed training.

## Training and evaluation

- AdamW: learning rate 3e-4, weight decay 0.05, betas (0.9, 0.999), eps 1e-8.
- 200 epochs; 10-epoch linear warmup, then cosine decay toward 1e-6.
- Gradient clipping: 1.0. Start with effective batch size 128. Any approved
  batch-size adjustment applies to every variant; use gradient accumulation
  if needed to maintain the same effective batch size.
- Cross-entropy plus MoE load-balancing loss with `aux_loss_weight=0.01`,
  fixed across MoE variants.
- Seed initialization, augmentation and data loading from the run config.
  Exploration may use one seed; final comparisons use seeds 1, 2 and 3 and
  report mean and standard deviation of test accuracy.
- Select the best-validation-accuracy checkpoint for each run, then evaluate
  it once on the official test set.
- Agents run only approved smoke runs; the owner launches full training.

## Classification loss contract

Approved at S4.1:

- `classification_loss(*, logits: Float[Tensor, "B N"],
  targets: Int[Tensor, "B"]) -> Float[Tensor, ""]` receives raw classification
  logits and integer class indices, and returns scalar cross-entropy averaged
  over the batch. Targets are in `[0, N)`; no softmax is applied beforehand.
- Use PyTorch's numerically stable cross-entropy without class weights or
  label smoothing. Preserve autograd through logits.
- Store the target shape string in a typed private constant to avoid Ruff
  interpreting the single dimension `"B"` as a Python forward reference.
  This approved notation change preserves the shape contract without lint
  exemptions.
- The helper lives in `training/loss.py`. S4.1 implements classification loss
  only; MoE auxiliary-loss composition remains S6.2, after the per-layer
  aggregation contract is approved at S5.5. No unused auxiliary-loss argument
  or speculative result container is introduced.

## Learning-rate schedule contract

Approved at S4.2:

- `build_lr_scheduler(*, optimizer: Optimizer, total_steps: int,
  warmup_steps: int, min_lr: float) -> LRScheduler` constructs a PyTorch
  `LambdaLR` using explicit optimizer-update counts, not epochs or minibatches.
  Require `total_steps > 0` and `0 <= warmup_steps < total_steps`; invalid
  counts raise `ValueError`. Epoch-to-update conversion belongs to S4.4.
- The optimizer supplies each parameter group's positive base learning rate
  `a`; the validated absolute minimum `m` is nonnegative and no greater than
  any group's base rate. No optimizer settings are changed except scheduled LR.
- Let `s` be the zero-based index of the upcoming optimizer update, `S` the
  total updates and `W` the warmup updates. With warmup, updates `s < W`
  use `a * (s + 1) / W`. The first update is nonzero and the last warmup
  update reaches the base rate.
- With warmup, decay updates use
  `m + (a - m) * (1 + cos(pi * (s - W + 1) / (S - W))) / 2`.
  The first decay update is below the peak when `m < a`, and the final
  update uses exactly `m`.
- Without warmup and with `S > 1`, cosine progress is `s / (S - 1)`:
  first update at the base rate, last update at the minimum. For `S = 1`,
  the sole update uses the minimum, prioritizing the final target.
- Hold the minimum after completion. Call `scheduler.step()` after each
  optimizer update; scheduler construction prepares the first update's LR.
- For resumption, reconstruct the optimizer and scheduler using the same
  base rates and schedule settings, then restore both state dictionaries.
  The settings remain part of run configuration, not scheduler state.

## Classification LightningModule contract

Approved at S4.3:

- `ClassificationModule(*, model: ViT)` wraps an explicitly constructed ViT,
  never a configuration object. `forward(x: Float[Tensor, "B C IH IW"])
  -> Float[Tensor, "B N"]` returns the model's raw logits.
- `training_step`, `validation_step` and `test_step` take a batch sequence
  containing floating-point images `(B, C, IH, IW)` and int64 labels `(B,)`,
  plus Lightning's batch index. Default-collated lists and tuples are supported.
  Forward and loss annotations check the tensor shapes in tests.
- All steps return scalar mean classification loss, without detaching the
  returned tensor. Training preserves gradients into the model.
- Top-1 accuracy is a fraction in `[0, 1]`. Log epoch-only `train_loss`,
  `train_accuracy`, `val_loss`, `val_accuracy`, `test_loss` and `test_accuracy`.
  Pass explicit batch sizes to Lightning's mean reduction for loss so every
  example has equal weight. Lightning resets epoch aggregates.
- Revised after S4.3 review: use three independent registered TorchMetrics
  `MulticlassAccuracy` objects named `train_accuracy`, `val_accuracy` and
  `test_accuracy`. Set `average="micro"` and `top_k=1` explicitly, update
  each object with logits and labels, and log the object itself. Lightning
  computes and resets logged metric objects; do not add manual epoch resets.
- Approved class-count inference omits `num_classes` in micro mode, using the
  logits' class dimension and preserving valid one-class ViTs. The public
  constructor remains unchanged. Declare TorchMetrics as a direct dependency.
- Use one private step helper. No optimizer construction or MoE integration
  is introduced; optimized fit integration and multi-epoch training lifecycle
  tests remain S4.4.
- Direct step tests assert Lightning's expected missing-Trainer logging
  warning. Real validation/test loops use tiny tensor datasets, not official
  test examples or doubles. Approved integration-test warning handling captures
  only the low-worker-count advisory, optionally absent on single-core machines,
  and the unused-GPU advisory when CPU is explicitly selected. Unrelated warnings
  remain errors; the device fixture is never overridden to avoid an advisory.
- An approved compatibility allowance captures the exact `LeafSpec`
  deprecation `FutureWarning` from Lightning/PyTorch pytree utilities during
  integration tests. Its text, category and source are checked; no global
  warning policy or production dependency is changed. Revisit this allowance
  when the dependencies stop using the deprecated API.
- Approved TorchMetrics/ty typing allowance: six line-specific
  `# ty: ignore[missing-argument]` annotations cover verified false missing-self
  diagnostics on dynamically wrapped `update`/`compute` instance methods.
  Runtime signature checks and behavior tests verify these calls. No other
  type rules are suppressed; revisit when the method typing is corrected.

## AdamW and automatic optimization contract

Approved at S4.4:

- Extend `ClassificationModule` with required keyword-only `lr: float`,
  `weight_decay: float`, `betas: tuple[float, float]`, `eps: float`,
  `warmup_epochs: int` and `min_lr: float`, alongside `model: ViT`.
  Orchestration extracts validated fields; the module receives no config.
- `configure_optimizers()` returns Lightning's `OptimizerLRSchedulerConfig`,
  constructing one AdamW parameter group covering all model parameters,
  including biases and normalization parameters, without exclusions.
- Derive total updates from `Trainer.estimated_stepping_batches` and require
  a finite positive integer count and finite positive training-batch count.
  Updates per epoch are `ceil(num_training_batches / accumulate_grad_batches)`;
  warmup updates are this count multiplied by the supplied warmup epochs.
  Use the actual Trainer batch count, including batch limits, not dataset size.
  The S4.2 scheduler validates that a decay phase remains.
- Return the schedule with `interval="step"` and `frequency=1` so Lightning's
  automatic optimization advances it after optimizer updates. No custom
  optimizer-step, accumulation or clipping hooks are introduced.
- Native Trainer settings control configured gradient accumulation and global
  gradient-norm clipping at `optim.gradient_clip_val`. Real fit tests verify
  these controls in S4.4; production entry-point argument wiring remains S4.6.
- Keep Lightning's native end-of-epoch flush for incomplete accumulation
  groups. The batch-size product is nominal: a final incomplete group has fewer
  contributing batches. Preserve loader and accumulation policies across all
  compared variants; do not silently discard additional data.
- Integration tests observe real callbacks and optimizer hooks, check actual
  rates and gradient norms, require at least a 50% fixed-batch loss reduction
  within 20 updates, and verify metric resets across two training epochs.

## Experiment variants

Ratios below count the two expert/dense linear weight matrices only, ignoring
biases and router parameters. Active expert weight count per token is a proxy
for expert matrix-multiplication compute, not whole-model FLOPs.

| Variant | Experts | Top-k | Expert hidden dim | Total FFN weights | Active FFN weights/token |
| --- | ---: | ---: | ---: | ---: | ---: |
| dense | 1 | - | 768 | 1x | 1x |
| moe2 | 2 | 1 | 768 | 2x | 1x |
| moe4 | 4 | 1 | 768 | 4x | 1x |
| moe8 | 8 | 1 | 768 | 8x | 1x |
| moe4_matched | 4 | 1 | 192 | 1x | 0.25x |
| moe4_top2 | 4 | 2 | 768 | 4x | 2x |

A dense FFN has `2 * 192 * 768 = 294,912` weights per block, or
1,769,472 across six blocks. Four 192-wide experts have the same total
expert weights, but top-1 evaluates only `2 * 192 * 192 = 73,728` per token.
Thus `moe4_matched` approximately matches total FFN parameters, not active
FFN compute. Whole-model compute also includes the unchanged attention stack.

## Routing: approved pieces and open contract

Use a linear router with softmax probabilities and top-k expert selection on
the normalized FFN input. Begin with top-1 and gather/scatter dispatch without
capacity limits; add capacity handling later. Token order must be preserved.

**Top-1 output weighting and router gradient source remain unresolved.**
Decide them together at the S5.1 Plan gate, before implementing routing or
approving its tests. With selected expert `e = argmax(p)`:

| Alternative | Output | Identical experts, no dropping | Router task-loss gradient |
| --- | --- | --- | --- |
| Raw softmax gate | `p_e * E_e(x)` | `p_e * DenseFFN(x)` | Can flow through `p_e`, not the discrete selection |
| Normalize selected gate to 1 | `E_e(x)` | `DenseFFN(x)` | None through the gate or discrete selection |

Normalized top-1 would need another router-training source, such as the
auxiliary loss. Do not require both exact dense equivalence and a nonzero
task-loss router gradient under either of these alternatives. Test task-loss
and auxiliary-loss gradients separately, with inputs that avoid degenerate
zero-gradient cases.

Additional decisions remain open at their implementation Plan gates:

- S5.1: router noise.
- S5.4: overflow selection policy and dropped-token output. Top-1 capacity
  factor is 1.25, with `C = ceil(T / E * 1.25)` and `T = B * L`.
- S5.5: capacity interaction with load statistics and how per-layer losses
  are aggregated. The per-layer balance formula is
  `E * sum_i(f_i * P_i)`, where `f_i` is the routed-token fraction and `P_i`
  the mean softmax probability for expert i; both are 1/E at perfect balance.
- S6.5: top-2 gate weighting/normalization and capacity accounting.

Required sanity checks: identical-expert output against the approved formula,
selected versus unselected expert task-loss gradients, router gradients from
the approved loss source, preserved token order, and agreement with a simple
per-token reference implementation. Do not assume exact dense equivalence.

## Model configuration contract

Approved at S1.1; baseline defaults and expert widths revised at S2.5:

- `ModelConfig`: `image_size=32`, `patch_size=4`, `in_channels=3`,
  `num_classes=100`, `d_model=192`, `num_layers=6`, `num_heads=3`,
  `ffn_hidden_dim=768`, `dropout=0.0`, `attention_dropout=0.0`, `moe=None`.
  Image and patch sizes describe square images and square patches.
- `moe=None` selects a dense FFN. Otherwise, `moe` is a `MoEConfig` with
  required `num_experts` and `expert_hidden_dim`, and defaults `top_k=1`,
  `capacity_factor=1.25`, `aux_loss_weight=0.01`. These settings apply to
  the FFN in every Transformer block.
- Expert width is explicit, not inferred from a variant name or a matching
  flag. `moe4_matched` specifies four experts with `expert_hidden_dim=192`.
  `ffn_hidden_dim` remains the dense reference width; MoE uses
  `expert_hidden_dim`, which need not equal it.
- Both schemas reject unknown fields and use strict Pydantic validation:
  integer fields reject booleans, strings and floats; floating-point fields
  reject booleans and strings but accept integer numeric values.
- All dimensions and counts are positive integers. `image_size` must be
  divisible by `patch_size`; `d_model` must be divisible by `num_heads`;
  `top_k` must be between one and `num_experts`, inclusive. Smaller valid
  configurations are allowed for tests.
- All floating-point settings must be finite. Dropout probabilities are in
  `[0, 1]`, `capacity_factor` is positive, and `aux_loss_weight` is
  nonnegative. A zero auxiliary weight or capacity factor below one is
  valid configuration, not an endorsement of either for the comparison.
- Every field has a Pydantic description explaining its meaning and relevant
  constraints or interactions. Defaults are validated too.
- This step defines configuration only; it does not resolve gate weighting,
  router noise, overflow policy or capacity accounting for top-2.

## Self-attention component contract

Approved at S2.1:

- Constructor revised at S2.3:
  `MultiHeadSelfAttention(*, d_model: int, num_heads: int, dropout: float,
  attention_dropout: float)`. It maps floating-point token tensors shaped
  `(B, L, D)` to the same shape, with `D = d_model`.
  An incompatible embedding width raises a descriptive `ValueError`.
- Higher-level construction code supplies the explicit settings from
  validated configuration; the component does not accept a configuration
  object or duplicate configuration validation.
- A biased combined linear projection produces Q, K and V. Split each into
  `num_heads` heads of width `d_model / num_heads`, apply noncausal PyTorch
  scaled-dot-product attention with the standard inverse-square-root head
  scaling, merge the heads and apply a biased output linear projection.
- Attention probabilities use `attention_dropout` during training and zero
  dropout during evaluation. Apply `dropout` after the output projection.
  Use PyTorch's default linear initialization.
- The component owns no normalization, residual connections, masks, routing
  or attention-weight reporting. The same attention implementation is used
  in dense and MoE backbones.
- Tensor annotations are checked by the existing test-only jaxtyping hook.
  A wrong-rank input must raise `jaxtyping.TypeCheckError` in the tests.

## Dense FFN component contract

Approved at S2.2:

- `DenseFFN(*, d_model: int, ffn_hidden_dim: int, dropout: float)` maps
  floating-point token tensors shaped `(B, L, D)` to the same shape, with
  `D = d_model`. An incompatible input width raises a descriptive
  `ValueError`.
- Callers supply dimensions and dropout from validated configuration.
  Explicit keyword-only arguments allow later experts to supply their own
  hidden width without modifying a backbone configuration. The component
  does not duplicate configuration validation.
- Apply a biased linear map from `d_model` to `ffn_hidden_dim`, exact GELU
  (`approximate="none"`), hidden dropout, a biased linear map back to
  `d_model`, then output dropout. Both dropout locations use the supplied
  probability during training and are disabled during evaluation.
- Use PyTorch's default linear initialization. Each token is transformed
  independently; the component owns no normalization, residual connections,
  routing or auxiliary losses.

## Transformer block component contract

Approved at S2.3:

- `TransformerBlock(*, d_model: int, num_heads: int, dropout: float,
  attention_dropout: float, ffn: nn.Module)` maps floating-point token
  tensors shaped `(B, L, D)` to the same shape, with `D = d_model`.
  An incompatible input width raises a descriptive
  `ValueError`.
- Higher-level construction code supplies the explicit settings from
  validated configuration. The block forwards its attention settings
  explicitly; `dropout` controls attention-output dropout, not the supplied
  FFN's independently configured dropout. No configuration object or
  duplicate configuration validation is introduced in the component.
- Require an explicitly supplied FFN module, registered as the block's
  `ffn`. It must accept the keyword argument `x` and return a tensor of the
  same shape. The caller chooses the FFN; no internal selection, registry
  or MoE-specific return type is introduced in this step.
- Compute `y = x + attention(norm1(x))`, followed by
  `output = y + ffn(norm2(y))`. Attention is the approved self-attention
  component. Both LayerNorms independently normalize the embedding dimension
  using PyTorch defaults: `eps=1e-5`, learnable scale and learnable bias.
- Attention and FFN components own their dropout. The block adds no dropout,
  final normalization, classification or auxiliary-loss collection.

## Image embedding component contract

Approved at S2.4:

- `PatchEmbedding(*, image_size: int, patch_size: int, in_channels: int,
  d_model: int)` projects non-overlapping square patches with a biased
  Conv2d whose kernel size and stride equal `patch_size`. Use PyTorch's
  default convolution initialization.
- Input tensors have shape `(B, C, IH, IW)` with the configured channel
  count and fixed square image size. Incompatible channels or spatial sizes
  raise descriptive `ValueError`s; no resizing, padding or positional
  interpolation is performed.
- Patch output has shape `(B, P, D)`, where
  `P = (image_size / patch_size)^2`. Patches are ordered left to right,
  then top to bottom.
- `ViTEmbedding(*, image_size: int, patch_size: int, in_channels: int,
  d_model: int, dropout: float, cls_init_std: float)` owns patch embedding,
  a learnable CLS parameter `(1, 1, D)`, learnable positional parameters
  `(1, P + 1, D)` and dropout. Expand CLS across the batch, prepend it to
  patches, add positions to all tokens including CLS, then apply dropout.
  Output shape is `(B, L, D)`, where `L = P + 1`.
- Initialize CLS once from a normal distribution with mean zero and
  supplied standard deviation `cls_init_std`. Initialize positions to zero;
  they remain learnable. Dropout uses the supplied probability during
  training and is disabled during evaluation.
- Add `ModelConfig.cls_init_std=0.02`: a strictly validated, finite,
  positive floating-point setting with a field description. The dense YAML
  recipe explicitly includes it. Existing recipes that omit it use the
  default. This extends the S1.1 model configuration contract.
- Constructors take explicit settings from validated configuration, without
  duplicating configuration validation. No encoder or classifier is added
  in this component.

## Dense ViT component contract

Approved at S2.5:

- `ViT(*, image_size: int, patch_size: int, in_channels: int,
  num_classes: int, d_model: int, num_layers: int, num_heads: int,
  ffn_hidden_dim: int, dropout: float, attention_dropout: float,
  cls_init_std: float)` is a complete dense model. Higher-level construction
  code supplies explicit values from validated configuration; the constructor
  accepts no configuration object or MoE settings.
- Assemble the approved image embedding component, `num_layers` independently
  constructed TransformerBlocks with DenseFFNs, final LayerNorm using the
  approved defaults, CLS selection and a biased linear classifier.
- Preserve component initialization policies and PyTorch's default classifier
  initialization; do not reinitialize the assembled model.
- Map floating-point images `(B, C, IH, IW)` to raw logits `(B, N)`,
  where `N = num_classes`. Input dimension errors propagate from embedding.
  No softmax, training loop or config-to-model factory is added.
- The new initial recipe uses the tiny dimensions in "Data and backbone".
  Larger explicitly configured models remain supported. Future dense/MoE
  selection belongs to S6.1.

## Dense parameter accounting

Verified at S2.6 for the initial tiny baseline: `D=192`, `F=768`, six
blocks, three input channels, 4 x 4 patches, 64 patches and 100 classes.
Counts include biases and LayerNorm scales unless explicitly excluded.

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
| **Total** | Sum of the disjoint groups above | **2,710,948** |

All current parameters are trainable. The two FFN linear weight matrices
alone contain `6 * 2 * 192 * 768 = 1,769,472` parameters; adding their
5,760 biases gives the 1,775,232 FFN total. Neither figure is the whole-model
parameter count or a FLOP/throughput measurement.

[Parameter-count tests](../tests/models/test_parameter_counts.py) verify
individual weights and biases, per-block counts, grouped counts and the
registered-model total against independent architecture formulas for both
a small model and this baseline. An approved in-memory sensitivity probe
removed one QKV bias: the total became 2,710,372, and the expected-total
assertion failed with a deficit of 576.

## Data and optimization configuration contract

Approved at S1.2:

- `DataConfig`: `train_size=45000`, `val_size=5000`, `batch_size=128`.
  These are positive integers; the split sizes must sum to the official
  CIFAR-100 training pool of 50,000 examples. `batch_size` is the per-step
  batch size on the single device, not the effective batch size.
- `AdamWConfig`: `name="adamw"`, `lr=3e-4`, `weight_decay=0.05`,
  `betas=(0.9, 0.999)`, `eps=1e-8`. Only the name `adamw` is supported.
- `OptimConfig` contains `optimizer`, defaulting to `AdamWConfig`, alongside
  `epochs=200`, `warmup_epochs=10`, `min_lr=1e-6`,
  `gradient_clip_val=1.0`, `accumulate_grad_batches=1`. Optimizer-specific
  parameters live in the nested optimizer schema, not the training wrapper.
- Optimization schemas live in `src/moe_experiments/config/optimization/`,
  with matching tests in `tests/config/optimization/`. Data and backbone
  schemas remain directly under the configuration package.
- The optimizer schema is typed and named. Add further typed optimizer
  recipes and a name-discriminated union when those recipes are implemented;
  no arbitrary parameter dictionary or optimizer registry is introduced now.
  Muon may require a hybrid recipe with explicit parameter selection, not
  merely a new optimizer name.
- All fields have descriptions. Unknown fields are rejected, defaults are
  validated, and numeric input uses the same strict, finite-value policy as
  the model schemas.
- Learning rate, epsilon and gradient clipping are positive; weight decay and
  minimum learning rate are nonnegative. `min_lr <= optimizer.lr`.
- AdamW betas are exactly two finite numbers, each in `[0, 1)`. A tuple or
  YAML-style list is accepted; only list-to-tuple container normalization is
  performed. Boolean and string elements are rejected.
- Epochs and accumulation count are positive integers;
  `0 <= warmup_epochs < epochs` leaves a nonempty cosine-decay phase.
- Nominal effective batch size is
  `data.batch_size * optim.accumulate_grad_batches` on the single device;
  defaults yield 128. Smaller per-step batches can preserve this with
  accumulation for complete groups. S4.4 approved native end-of-epoch flushing:
  a final incomplete group can be smaller. The same recipe and tail policy
  must be used across compared variants.
- Split seed, normalization, artifact paths and data-loader settings remain
  deferred to Phase 3. This step does not construct optimizers or run training.

## Experiment configuration and YAML contract

Approved at S1.3:

- `ExperimentConfig` requires a `name` containing non-whitespace text and an
  explicit integer `seed` in `[0, 4294967295]`, Lightning's supported range.
  The name is a descriptive label, not a file path or a behavior selector.
  This step stores the seed; basic entry-point seeding moves to S4.6b.
  Deterministic-execution checks and multi-seed comparisons remain S7.1.
- `model`, `data`, `optim` and (added at S4.6a) `runtime` compose the approved
  schemas and default to independent instances of each. Partial YAML may
  use schema defaults; unknown fields and inappropriate types are rejected
  at every level.
- Tracked experiment YAML lives in the top-level `configs/` directory.
  `configs/dense.yaml` explicitly lists all currently approved settings and
  uses run seed 1. Stage paths remain explicit CLI/Task inputs; training path
  options are approved in S4.6b.
- Experiment recipes are user-editable inputs, not test fixtures. Loader
  tests define their own YAML and write it under pytest's `tmp_path`;
  changing experiment recipes must not affect test results.
- `load_config(path: Path) -> ExperimentConfig` reads UTF-8 YAML using safe
  construction and requires a top-level mapping. Duplicate mapping keys are
  rejected at every nesting level rather than silently taking the last value.
- No includes, YAML merge-key inheritance, environment overrides or
  arbitrary Python-object construction are supported.
- File-access, decoding, YAML and Pydantic validation errors propagate.
  Empty or non-mapping documents raise a descriptive `ValueError`.
  Invalid input never falls back to a default experiment.
- YAML floats use unambiguous decimal notation: PyYAML reads `3e-4` as a
  string, so the dense recipe uses `0.0003`. Strict validation is preserved
  rather than adding numeric-string coercion.
- Resolved configuration can be serialized with `model_dump(mode="json")`
  and `yaml.safe_dump`, then reloaded without changing its values. Beta
  sequences become YAML lists and are validated back into tuples.

## Single-device runtime configuration contract

Approved at S4.6a, the configuration half of the approved S4.6 split:

- `RuntimeConfig` lives in `config/runtime.py` and is composed as
  `ExperimentConfig.runtime` with independent default instances. Omitting
  runtime settings preserves loading of existing partial recipes; resolved
  configuration includes the new runtime section.
- `device` accepts only `cpu`, `mps` or `cuda`, defaulting to `cpu`. There is
  no automatic hardware choice or device fallback. Actual availability is
  checked during execution, not recipe loading.
- `precision` defaults to and accepts only `32-true`: float32 execution
  for the initial baseline. Mixed precision is not introduced in this step.
- `log_every_n_steps=50` is a strict positive integer controlling the native
  Trainer logging cadence. Classification loss/accuracy remain epoch metrics;
  LR monitoring follows this cadence.
- `limit_train_batches=None` and `limit_val_batches=None` mean all batches.
  Otherwise each is a strict positive integer batch cap applied per epoch,
  not a fraction, dataset partition size or total optimizer-update limit.
  Zero is rejected: neither training nor validation is disabled.
- All fields are described in Pydantic's JSON Schema. Unknown settings and
  inappropriate types are rejected, and defaults are validated, following
  the existing strict schema policy. Counts reject booleans, strings and
  floats, including nonfinite floats.
- Epochs and warmup remain in `OptimConfig`. Runtime limits never silently
  shorten warmup, adjust epochs or change the persisted split. Keep execution
  settings and optimization budgets identical across compared variants.
- Numerical execution settings belong in YAML. Dataset, split, checkpoint,
  tracking and repository paths remain explicit CLI/Task inputs, following
  the existing stage-path contract; exact options and resolution rules are
  approved in S4.6b.
- This step defines configuration only: no device initialization, seeding,
  model construction or training. The S4.6b entry point implements the
  previously approved move of basic run seeding before model construction.
  S7.1 retains deterministic-execution checks and multi-seed comparisons.

## Dense entry-point contract

Approved at S4.6b:

- The Typer module `training.entrypoint` requires `--config`, `--root`,
  `--split`, `--checkpoint`, `--tracking-database`, `--artifact-root`,
  `--experiment-name` and `--repository`. Direct CLI paths resolve from the
  caller's working directory; Task paths resolve from the repository root.
- Consume numerical settings only from YAML. Reject MoE recipes until their
  integration exists. Verify prepared data and the persisted split without
  downloading or generating a split in the Python training command.
- Check the explicitly selected device and output safety before creating an
  MLflow run. Reject existing checkpoint paths, including symlinks; require
  a `.ckpt` filename without metric-template braces. No overwrite or resume.
- Seed from the run configuration before model initialization and iteration.
  Construct components with explicit settings, never configuration objects.
- Run single-device fit with configured epochs, precision, clipping,
  accumulation, batch caps and logging cadence. Use native LR monitoring and
  an unmonitored native checkpoint callback that saves each completed epoch
  to the explicit path, leaving the final epoch's full checkpoint on success.
  No version-suffixed output names or automatic checkpoint artifact uploads.
- Native checkpoint saving occurs within fit, before successful run
  finalization. Training never evaluates or loads official-test images.
  Best-validation checkpoint selection remains S7.2.
- Task `train` declares its sources and checkpoint output, depends on
  verification-only `data:verify` and the existing split-generation task,
  and uses checksum freshness. No training dependency downloads data.
  Changed inputs cannot bypass checkpoint overwrite protection.
- Offline CLI tests may reuse tiny real CIFAR-format files and checksum
  metadata overrides for verification, plus the approved lazy FakeData
  constructor boundary for official dataset cardinalities. Training, tracking
  and checkpoint implementations remain real. Existing exact third-party
  warning allowances are reused; no new global warning policy.
- Task dry-run and failure checks are offline. Successful production-Task
  execution/freshness with the prepared real dataset is verified in S4.7.

## Real-data smoke verification

Approved at S4.7:

- `configs/dense_smoke.yaml` keeps the full approved dense backbone,
  augmentation, optimizer and clipping settings, with run seed 1.
  Explicit smoke-only changes are batch size 2, two epochs with one warmup
  epoch, MPS float32 execution, logging cadence 1, three training batches
  and two validation batches per epoch, and accumulation 1.
- Run the production Task/CLI against the prepared dataset without downloading.
  The unchanged 45000/5000 partition uses split seed 42; batch caps bound
  execution to six optimizer updates, 12 training-image presentations and
  eight validation-image presentations, not a new reduced partition.
- Explicit gitignored outputs are `data/splits/cifar100-smoke.json`,
  `models/dense-smoke/final.ckpt` and tracking storage under `mlflow/smoke/`.
  Use the `dense-smoke` MLflow experiment and retain these outputs locally.
- Verify final epoch 1/global step 6, changed parameters from seeded
  initialization, reloadable finite logits with the configured shape, exact
  config/provenance retrieval, finite metrics and successful run status.
- Repeat the unchanged Task invocation and require unchanged checkpoint
  bytes/mtime and no additional run. A temporary changed recipe targeting
  the same checkpoint must fail explicitly without overwrite or another run.
- No production-code changes, checkpoint uploads, official-test evaluation
  or full experiment runs. Smoke accuracy is not a model-quality result.

## Implementation and configuration boundary

Approved in unnumbered maintenance after S3.4b:

- Implementation functions and classes receive explicit, required keyword-only
  settings, never configuration objects or replacement settings containers.
  This applies to data, models, training and metrics, not only model constructors.
- Configuration schemas/loaders and orchestration (CLI commands, pipeline
  assembly and training entry points) may handle configuration objects.
  Orchestration extracts and passes the individual validated values.
- Defaults and strict scalar validation remain in the configuration schemas.
  Implementations retain operational checks without duplicating configuration
  validation. Structured domain inputs/results such as `DataSplit` are not
  configuration objects and remain supported.
- No config-taking compatibility wrappers or additional factory layer are
  introduced. Existing CLI paths and recipe fields remain unchanged.
- The revised interfaces below supersede the original config-taking proposals.
  The DataModule still constructs transforms internally and checks native model
  compatibility; this maintenance changes inputs, not its responsibilities.

## Persisted training split contract

Approved at S3.2:

- Add `DataConfig.split_seed=42`, a strictly validated integer in
  `[0, 4294967295]`, independent of `ExperimentConfig.seed`. Every compared
  run uses the same split seed and sizes.
- Uniformly shuffle training indices `0..49999` with a private standard-
  library `random.Random(split_seed)` instance. The first `train_size`
  indices form training; the rest form validation. Do not stratify or change
  global random state. Record the Python/toolchain version for regeneration;
  the persisted index order is authoritative.
- `DataSplit` stores required `split_seed`, `train_indices` and `val_indices`.
  JSON is UTF-8, with readable indentation and a final newline. Preserve
  index order. Unknown fields, invalid seeds, non-integer indices (including
  booleans), indices outside `[0, 49999]`, empty partitions, missing indices,
  duplicates and overlap are rejected. Both partitions together must contain
  each official training index exactly once. Their lengths encode the sizes;
  alternate positive sizes totaling 50000 remain supported by `DataConfig`.
- Revised in maintenance:
  `create_split(*, train_size: int, val_size: int, split_seed: int) -> DataSplit`
  creates the partition. Direct calls reject nonpositive sizes or a total other
  than 50000 with a descriptive `ValueError`;
  `save_split(*, split: DataSplit, path: Path) -> None` writes it;
  `load_split(*, path: Path) -> DataSplit` reads and validates it.
  File, decoding, JSON and validation errors propagate without fallback.
- The Typer module command accepts required `--config` and `--output` paths.
  The production task is `task data:split CONFIG=<recipe> OUTPUT=<path>`.
  Both paths are explicit; Task resolves relative paths from the repository
  root, while the direct CLI uses the caller's working directory.
  Create output parent directories as needed. An explicit invocation can
  replace the supplied output; Task uses checksum freshness and declares
  recipe, implementation and toolchain inputs plus the generated JSON.
- This stage generates indices only and needs no downloaded images.
  Official dataset downloading is wired in S3.4: torchvision's archive
  includes both the 50000-example training pool and the untouched official
  10000-example test set. Downloading is not evaluation. Train/validation
  setup does not use test examples; final checkpoint evaluation remains a
  separate S7.3 stage.

## Image transform contract

Approved at S3.3:

- Add `DataConfig.dataset="cifar100"`, initially the only supported name.
  Reject unsupported names rather than falling back to another dataset.
  When another dataset is implemented, add its normalization constants,
  loader and dataset-specific configuration constraints together.
- Normalization is dataset-specific, not an editable experiment setting.
  A shared dataset-keyed table hardcodes CIFAR-100 RGB mean
  `(0.5071, 0.4867, 0.4408)` and standard deviation
  `(0.2675, 0.2565, 0.2761)`. Both factories select from this table using
  an explicit `dataset` argument extracted by orchestration from `data.dataset`.
  These are approved rounded recipe values, not statistics
  computed in this step.
- Add `DataConfig.crop_padding=4`, a nonnegative strict integer, and
  `horizontal_flip_prob=0.5`, a finite probability in `[0, 1]`.
  Apply the same augmentation settings to every compared model variant.
- Revised in maintenance: `build_train_transform(*, image_size: int,
  dataset: Literal["cifar100"], crop_padding: int,
  horizontal_flip_prob: float) -> v2.Compose`
  uses torchvision v2: convert to an image tensor, randomly crop to the
  explicit image size with configured constant-zero padding, randomly flip
  horizontally, convert uint8 values to float32 in `[0, 1]`, then normalize
  with the selected dataset statistics. The initial CIFAR-100 caller
  supplies `image_size=32` from the baseline model configuration.
- Revised in maintenance:
  `build_eval_transform(*, dataset: Literal["cifar100"]) -> v2.Compose` converts to an
  image tensor, scales uint8 to float32, and applies the same normalization.
  It preserves spatial size and pixel order, does not augment or consume
  random state, and is shared by validation and final test evaluation.
- Both factories accept PIL RGB images and uint8 channel-first image tensors
  through torchvision. Initial CIFAR-100 outputs are float32 `(3, 32, 32)`.
  Neither path resizes images. Do not reset random seeds in the factories
  or for each image; run and worker seeding are wired with data loading
  and the S4.6b entry point.
- Tests use explicit temporary recipes and tiny in-memory images, never
  downloaded data or user-editable recipes. Check shape, manual
  normalization and scaling, deterministic evaluation, forced flips,
  valid padded-crop/flip outputs across seeds, seeded reproducibility,
  disabled-augmentation equivalence and the real PIL input path.

## Official dataset preparation contract

Approved at S3.4a, separately from Lightning integration at S3.4b:

- `download_cifar100(*, root: Path) -> None` downloads/extracts the official
  torchvision CIFAR-100 archive at an explicit root and verifies the result.
  It prepares both training and official test files without evaluating either.
- `verify_cifar100(*, root: Path) -> None` checks official checksums for
  training, test and metadata files. Missing or corrupt files raise a
  descriptive error. Verification never downloads, extracts or loads images.
- Derive the archive URL, checksum and layout from torchvision's CIFAR-100
  metadata. Use its public download/extraction and integrity utilities.
  Reuse valid extracted files without fetching or extracting again. Repair
  invalid extracted files from a valid cached archive where possible, or
  refetch an absent/corrupt archive. Verify every extracted output afterward.
- Check metadata as well as training/test files before reusing a dataset.
  Torchvision's normal dataset download shortcut checks training/test
  integrity but not metadata; metadata-only corruption must not bypass repair.
- The Typer module CLI has `download` and `verify` actions, both requiring
  `--config` and `--root`. Validate the recipe's supported dataset before
  touching downloaded data. No production URL or checksum overrides.
- `task data:download CONFIG=<recipe> ROOT=<dataset-directory>` declares its
  recipe/implementation/toolchain inputs and the torchvision training, test
  and metadata files as outputs. Verify integrity before treating the stage
  as complete; file existence or Task freshness alone is insufficient.
  Relative Task paths resolve from the repository root; direct CLI paths
  resolve from the caller's working directory.
- Use tiny synthetic CIFAR-format archives served over localhost in tests.
  Test-only URL/checksum metadata overrides are approved; downloading,
  extraction, checksum verification and dataset loading use real torchvision
  implementations. Agents do not download the official dataset without
  separate permission.
- Dataset preparation does not construct split subsets, augment images,
  instantiate training loaders or invoke official-test evaluation.

## Lightning data integration contract

Approved at S3.4b:

- Revised in maintenance: `CIFAR100DataModule(*, root: Path, split_path: Path,
  seed: int, image_size: int, in_channels: int, num_classes: int,
  dataset: Literal["cifar100"], train_size: int, val_size: int, split_seed: int,
  crop_padding: int, horizontal_flip_prob: float, batch_size: int,
  num_workers: int, pin_memory: bool, train_drop_last: bool)` receives explicit
  settings and dataset/split paths, never an experiment config. It owns no path
  defaults, automatic split generation, downloads or model evaluation.
- `prepare_data()` verifies the existing dataset through the preparation
  helper. `setup("fit")` prepares training and validation subsets;
  `setup("validate")` prepares validation only; `setup("test")` prepares
  official test data only and does not read the training split.
  Unsupported stages fail explicitly. Loader methods called before their
  corresponding setup also fail explicitly.
- Require model image size 32, three channels and 100 classes for native
  CIFAR-100 integration. Other backbone dimensions remain configurable.
  Check dataset lengths against the official 50000 training / 10000 test
  counts and the persisted split seed/lengths against the supplied settings.
- Training and validation use independent torchvision training-pool
  instances with their respective approved transforms and persisted subset
  indices. This simple approach duplicates roughly 150 MB of image storage
  rather than mutating one shared dataset's transform. Repeated setup reuses
  the module's prepared datasets and loaded split.
- Add `DataConfig.num_workers=0` (nonnegative strict integer),
  `pin_memory=False` and `train_drop_last=True` (strict booleans).
  Shuffle training only. All loaders use `data.batch_size`; validation and
  test preserve order and never drop examples. Reject a configuration that
  would yield zero training batches when dropping the tail.
- At the default batch size 128, training drops the last 72 shuffled
  examples per epoch: 351 full batches, or 44928 examples. The partition
  still contains all 45000 training examples. Apply this same policy to every
  model variant. Persistent workers remain disabled.
- Give each loader an independent generator seeded from the run seed.
  Preserve generator state across epochs; do not reset it on each loader
  call. Use Lightning's worker-seeding helper with the single-device rank 0.
  Do not reset global RNG state in the DataModule. With zero workers,
  augmentation uses the caller-seeded main-process RNG; basic whole-run seeding
  belongs to the S4.6b entry point. S7.1 retains deterministic-execution checks
  and multi-seed comparison work.
- Unit tests may replace only the imported torchvision dataset constructor
  with a factory returning real lazy `torchvision.datasets.FakeData` objects.
  This approved dependency-boundary double avoids large synthetic CIFAR
  files; the DataModule, transforms, subsets, samplers and loaders stay real.
  Tests remain independent of user datasets and editable recipes.
- An additional smoke check may read a few training/validation batches from
  the owner's already downloaded dataset using an explicit temporary split.
  It does not download, train a model or load official test images.

## Tracking

### Dense training logging contract

Approved at S4.5:

- `build_mlflow_logger(*, database_path: Path, artifact_root: Path,
  experiment_name: str, run_name: str, repository_path: Path,
  resolved_config: dict[str, JsonValue]) -> MLFlowLogger` constructs Lightning's
  native MLflow logger. The JSON dictionary is the resolved configuration
  artifact payload, not a settings container used to construct training code.
- `JsonValue` is a native recursive Python alias for JSON primitives, lists
  and string-keyed dictionaries. The owner approved it after beartype failed
  to decorate the equivalent Pydantic alias on Python 3.14; no runtime-checking
  exemption is introduced.
- Resolve explicitly supplied storage paths against the caller's working
  directory before building an SQLite tracking URI and local artifact URI.
  Create storage parents as needed; no storage paths are inferred from names
  or environment variables.
- Create or reuse the named experiment with its explicit artifact location.
  Reject a different artifact location on an existing experiment rather than
  silently sending artifacts elsewhere. Every helper call starts a new run.
- Log the full JSON payload as `config/resolved.json`, preserving nested
  values, lists and nulls. Do not replace it with flattened, stringified or
  truncated hyperparameters.
- Record `git_commit` and lowercase `git_dirty` (`true` or `false`) run tags
  from read-only git commands against the explicit repository path. Dirty
  includes staged, unstaged and untracked non-ignored files. Missing repository
  or commit information fails explicitly, without placeholder provenance.
- Enable synchronous metric writes and leave automatic checkpoint artifact
  logging disabled. Lightning forwards the module's existing epoch metrics
  and finalizes successful/failed training runs through its native logger.
- Use the native `LearningRateMonitor(logging_interval="step")` when assembling
  the Trainer. LR sampling follows Trainer logging cadence, not a guarantee
  of exactly one artifact-store metric record per optimizer update.
- Tests use real local SQLite/artifact storage, tiny ViTs and tensor datasets.
  Compare config retrieval, git provenance and independently computed metrics;
  do not manufacture repository commits or introduce tracking doubles.
- Approved compatibility allowance: tracking tests capture only SQLAlchemy's
  exact `noload` strategy deprecation from MLflow's `sql_trace_metrics_utils`
  initialization, asserting its text, category and source. Production behavior
  and global warning policy remain unchanged; revisit when MLflow removes
  this deprecated relationship strategy.
- CLI/Task wiring remains S4.6. Checkpoint artifacts, MoE metrics and official
  test evaluation remain in their corresponding later steps.

### Pipeline and local artifact contract

Approved at S3.1:

- Use Taskfile for stage orchestration and MLflow for run metadata and
  retrievable artifacts. The owner selected Taskfile; comparison prototypes
  of other pipeline tools are no longer required.
- Declare stage dependencies explicitly. Taskfile does not infer the DAG
  from file inputs and outputs. Declare each task's input files in `sources`
  and output files in `generates`, using checksum-based freshness checks.
  Include implementation files and configuration in the relevant sources.
  Sibling dependencies may run concurrently; express required ordering as
  dependency edges rather than relying on their list order. Freshness checks
  do not replace run provenance or MLflow artifact tracking.
- Download, split, train and evaluate are separate stages. Implement actual
  tasks alongside their stage code, not as successful placeholder commands.
  The normal training target must not invoke official-test evaluation.
- Ship a root `Taskfile.yml` in S3.1. Its default target lists available
  tasks; `check` runs non-mutating lint, format and type checks; `test`
  forwards arguments after `--` to pytest; `tracking:ui` starts local MLflow.
  The tracking target uses localhost, one server worker, SQLite metadata
  and direct local artifact access rather than an artifact proxy.
- `tracking:ui` accepts explicit Task command-line overrides `TRACKING_DIR`
  (an absolute local directory) and `PORT` (a valid MLflow server port).
  Defaults are the repository's `mlflow/` directory and port 5000.
  The directory contains `mlflow.db` and a separate `artifacts/` directory.
  These paths are declared in the Taskfile, not guessed by Python code.
- Every stage receives explicit input and output paths from the pipeline
  definition or validated configuration. A descriptive experiment name
  must not implicitly select paths or behavior. Do not use environment
  variables to override experiment settings.
- Use SQLite for MLflow metadata, with a separately configured local
  artifact store. The default project-relative metadata location is
  `mlflow/mlflow.db`; explicitly configure its tracking URI rather than
  relying on MLflow's current-directory default.
- Use gitignored top-level `data/` for downloaded data and split artifacts,
  `models/` for local checkpoints, and `mlflow/` for metadata and MLflow
  artifact storage. These are location conventions, not paths for code to
  invent. Concrete stage paths, path-resolution rules and validated config
  fields are approved when the stage first needs them.
- Register an explicit artifact location when creating an MLflow
  experiment. Retrieve logged outputs by run ID and artifact path through
  MLflow, without depending on its internal storage layout.
- Local checkpoint paths and MLflow artifact paths serve different roles:
  the former are stage outputs; the latter provide run-linked retrieval.
  Log the selected checkpoint and evaluation outputs when their stages
  exist. Data and splits can be rebuilt from their explicit inputs and
  configuration; decide their persisted formats in S3.2-S3.4.
- Local MLflow storage is not an off-machine backup. Preserve both the
  SQLite database and the artifact files when backing up experiment runs.

Log to MLflow the full resolved config, git commit and dirty-tree flag,
classification metrics, and per-layer `expert_fraction`, `mean_router_prob`,
`router_entropy`, `tokens_dropped`, `capacity_overflow` and `aux_loss`.

Record total and active parameters, experts and top-k, FFN sizes, FLOPs per
token/sample and training/inference compute, training throughput and device
memory. Track load imbalance and routing stability across epochs alongside
train/validation loss and final test accuracy.
