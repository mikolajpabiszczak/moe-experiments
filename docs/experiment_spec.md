# CIFAR-100 experiment specification

The authoritative contract for the implemented experiment and explicitly
separate future requirements. Update current contracts in place; decision
history belongs in [OBSERVATIONS.md](../OBSERVATIONS.md), scheduling/status in
the [implementation plan](implementation_plan.md), and development rules in
[AGENTS.md](../AGENTS.md). Unresolved choices require approval, not guesses.

Configuration, dense/top-k/soft MoE ViTs, data preparation, Task orchestration,
training, routing diagnostics, MLflow tracking, best-validation checkpoints
and once-only final evaluation are implemented. AutoAugment, label smoothing
and both six-variant recipe families are available, alongside a three-recipe
soft AA comparison family. Full comparison runs and additional compute
measurements are not automated or claimed complete. Fingerprinting, epoch
staging and training-publication recovery are integrated into training and
Task freshness. Final evaluation uses the same MLflow-owned staged storage with
explicit publication recovery and retry. Runs from the earlier legacy artifact
layout are not supported by the current commands.

## Goal and comparison

Compare locally implemented ViTs differing only in every block's FFN slot.
Share attention, data, augmentation, optimizer, schedule, optimization steps,
nominal effective batch size and loader/accumulation-tail policies. Never tune
shared settings for one variant only. Use one CPU, MPS or CUDA device, not
distributed execution. Agents run approved smoke checks; the owner runs full
training.

Total FFN weights and active weights/token describe different budgets.
Their ratios exclude biases, routers, shared attention and capacity dropping;
they do not establish equal whole-model FLOPs, throughput or wall-clock cost.

## Configuration

[Pydantic schemas](../src/moe_experiments/config/) describe fields and validate
defaults. Unknown fields fail. Integers reject booleans/strings/floats;
floats accept integers but reject booleans/strings and nonfinite values;
booleans are strict. Implementation interfaces follow
[coding standards](coding_standards.md).

### Defaults and constraints

| Schema | Defaults / required settings | Constraints |
| --- | --- | --- |
| `ExperimentConfig` | Required `name`, `seed`; independent default `model`, `data`, `optim`, `runtime` | Nonblank name; seed in `[0, 4294967295]`. Name is a label, not a path/selector. |
| `ModelConfig` | `image_size=32`, `patch_size=4`, `in_channels=3`, `num_classes=100`, `d_model=192`, `num_layers=6`, `num_heads=3`, `ffn_hidden_dim=768` | Positive sizes/counts; square images/patches; image size divisible by patch size, width by heads. Other configured model sizes are supported. |
| `ModelConfig` | `dropout=0.0`, `attention_dropout=0.0`, `cls_init_std=0.02`, `moe=None` | Dropout in `[0,1]`; positive CLS scale; None selects dense FFNs. |
| `MoEConfig` | Required `num_experts`, `expert_hidden_dim`; `top_k=1`, `capacity_factor=1.25`, `aux_loss_weight=0.01` | Positive counts/width/capacity; `1 <= top_k <= num_experts`; nonnegative auxiliary weight. Capacity below one and zero auxiliary weight are valid. |
| `DataConfig` | `dataset="cifar100"`, `train_size=45000`, `val_size=5000`, `batch_size=128`, `split_seed=42` | Only CIFAR-100; positive sizes/batch; split sizes total 50000; independent split seed in `[0, 4294967295]`. |
| `DataConfig` | `crop_padding=4`, `horizontal_flip_prob=0.5`, `autoaugment=False`, `num_workers=0`, `pin_memory=False`, `train_drop_last=True` | Nonnegative padding/workers; flip probability in `[0,1]`; dataset-specific normalization is not editable. |
| `AdamWConfig` | `name="adamw"`, `lr=0.0003`, `weight_decay=0.05`, `betas=(0.9,0.999)`, `eps=1e-8` | Only AdamW; positive LR/epsilon; nonnegative decay; exactly two finite betas in `[0,1)`. Lists normalize to tuples. |
| `OptimConfig` | Independent `optimizer=AdamWConfig`; `label_smoothing=0.0`, `epochs=500`, `warmup_epochs=10`, `min_lr=1e-6`, `gradient_clip_val=1.0`, `accumulate_grad_batches=1` | Smoothing in `[0,1]`; positive epochs/clipping/accumulation; `0 <= warmup_epochs < epochs`; `0 <= min_lr <= optimizer.lr`. |
| `RuntimeConfig` | `device="cpu"`, `precision="32-true"`, `log_every_n_steps=50`, `limit_train_batches=None`, `limit_val_batches=None` | Explicit `cpu`/`mps`/`cuda`, availability checked at execution, no fallback; float32 only; positive cadence. Caps are positive integers per epoch or None for all batches, never fractions/total-update limits. |

MoE settings apply to every block. Expert width is explicit, not inferred from
recipe names or matching flags; `ffn_hidden_dim` remains the dense reference.
Nominal effective batch size is `batch_size * accumulate_grad_batches`
(default 128); incomplete accumulation groups can be smaller.

[load_config](../src/moe_experiments/config/loader.py) safely loads UTF-8 YAML
mappings, with defaults for omitted fields. Reject duplicate keys at any depth,
merge inheritance, includes and arbitrary Python objects. Empty/non-mappings
raise `ValueError`; file, decoding, YAML and validation errors propagate.
Use `0.0003`, not `3e-4` (PyYAML treats the latter as a string).
JSON/YAML round-trips preserve settings, including beta tuple restoration.
Loading has no seeding, model, download or training side effects.
Numerical settings come from YAML, paths from explicit CLI/Task inputs or
approved defaults, never recipe names or environment overrides.

<a id="recipes-and-yaml-loading"></a>

### Recipes and parameter budgets

The original and discrete AA families contain six standalone seed-1 recipes
each with MPS/float32, 500 epochs and all batches. Within a family, only
`name`/`model.moe` differ.
Shared defaults above apply except the explicit recipe device.
All discrete MoE recipes use capacity factor 1.25 and auxiliary weight 0.01.

| Original / AutoAugment recipe | Experts / top-k / width | Total FFN linear weights | Total / active weight ratios | Model parameters |
| --- | --- | ---: | --- | ---: |
| [dense](../configs/dense.yaml) / [dense-aa](../configs/dense-aa.yaml) | dense / - / 768 | 1,769,472 | 1 / 1 | 2,710,948 |
| [moe2](../configs/moe2.yaml) / [moe2-aa](../configs/moe2-aa.yaml) | 2 / 1 / 768 | 3,538,944 | 2 / 1 | 4,488,496 |
| [moe4](../configs/moe4.yaml) / [moe4-aa](../configs/moe4-aa.yaml) | 4 / 1 / 768 | 7,077,888 | 4 / 1 | 8,041,276 |
| [moe8](../configs/moe8.yaml) / [moe8-aa](../configs/moe8-aa.yaml) | 8 / 1 / 768 | 14,155,776 | 8 / 1 | 15,146,836 |
| [moe4_matched](../configs/moe4_matched.yaml) / [moe4_matched-aa](../configs/moe4_matched-aa.yaml) | 4 / 1 / 192 | 1,769,472 | 1 / 0.25 | 2,719,036 |
| [moe4_top2](../configs/moe4_top2.yaml) / [moe4_top2-aa](../configs/moe4_top2-aa.yaml) | 4 / 2 / 768 | 7,077,888 | 4 / 2 | 8,041,276 |

For six blocks, total FFN linear weights are `6 * E * 2 * D * F`;
nominal active weights substitute K for E. Four width-192 experts match dense
FFN linear weights, not active compute; biases/routers add 8,088 whole-model
parameters. Top-k changes dispatch, not stored parameters.

<a id="approved-s86-autoaugment-comparison-family"></a>

### AutoAugment comparison family

The `*-aa` recipes enable AutoAugment and training smoothing 0.1; original
recipes leave both disabled. AA run names are
`<variant>_autoaugment_smoothing`, with `dense` as the dense variant.
Both families retain width 192, six blocks, three heads, FFN width 768,
batch 128, split seed 42, AdamW and the stated schedule. The AA baseline is
an owner-selected comparison recipe, not an optimum or enlarged backbone.

<a id="approximate-cifar-oriented-alignment"></a>

This is approximate alignment with
[ViT-CIFAR at ab9043e](https://github.com/omihub777/ViT-CIFAR/tree/ab9043ea44cfe8311d30295fc0e0467d676187f1),
not exact reproduction or an accuracy promise. Retain local convolutional
patch projection, head-width attention scaling, one FFN GELU, current
initialization, configured clipping, float32 and update-indexed scheduling.
The reference instead uses embedding-width scaling, a second GELU,
standard-normal CLS/positions, no explicit clipping, mixed precision and
epoch-indexed scheduling. Its patch=8 means eight patches per side, not
eight-pixel patches. Its reported 66.54% uses all 50000 training images and
official-test validation; our held-out protocol and budget remain different.

### SoftMoE comparison family

Three standalone AA recipes share the existing AA family's seed, backbone,
data, augmentation, smoothing, optimizer, LR schedule and runtime settings:
seed 1, width 192, six blocks, three heads, expert width 768, batch 128,
500 epochs, split seed 42, MPS/float32 and all batches. They change only
name/model.moe relative to the dense AA baseline. Soft run names are the
filename variant followed by `_autoaugment_smoothing`.

| Recipe | Continuous mean budget / allocation | FFN linear weights | Stored FFN weight ratio | Model parameters |
| --- | --- | ---: | ---: | ---: |
| [softmoe4_k1-aa](../configs/softmoe4_k1-aa.yaml) | 1.0 / fixed | 7,077,888 | 4 | 8,041,276 |
| [softmoe4_k1p25-aa](../configs/softmoe4_k1p25-aa.yaml) | 1.25 / fixed | 7,077,888 | 4 | 8,041,276 |
| [softmoe4_k1p25_learn_k-aa](../configs/softmoe4_k1p25_learn_k-aa.yaml) | 1.25 / learned | 7,077,888 | 4 | 8,041,282 |

All use four experts, routing_mode=soft_moe, the unused top_k=1 placeholder,
capacity_factor=1.25, aux_loss_weight=0.0, alpha_start=1.0, alpha_end=0.1,
tau=1.0 and hard_threshold_coeff=1.25. The optimizer-update cosine schedule
sharpens the positive-temperature relaxation. These are exploratory starting
settings, not tuned optima, accuracy promises or a paper reproduction.
The hard cap limits requests/token; capacity_factor instead limits retained
assignments/expert. Fixed recipes permit one or two requested
experts/token; capacity can still drop every assignment for a token.

The k=1.25 fixed/learned pair differs only in name and learn_k, isolating
layer-allocation learning at equal continuous mean budget and shared settings.
The k=1 recipe is a separate lower-budget reference. For four experts and six
participating layers, learned targets require 1 <= k_target < 1.5; target one
cannot redistribute allocation. Six scalar eta parameters explain the learned
model's six extra parameters. FFN weight ratios exclude biases/routers/eta;
the model counts include all registered parameters.

Continuous k is gate mass, not an active FFN linear-weight or FLOPs ratio.
For a batch with T tokens/layer, let A_l be the number of retained assignments
in layer l. With M layers and equal expert/dense FFN widths, the active FFN
linear-weight ratio to dense is `sum_l(A_l)/(M*T)`. More generally multiply
by `expert_hidden_dim/ffn_hidden_dim`. Before capacity the request ratio uses
the mean of the logged per-layer mean_active_experts instead.
At batch level, `A_l = T*mean_active_experts_l - sum_e(capacity_overflow_l,e)`.
Epoch ratios must aggregate assignment/token totals, not average unequal
batches equally. Continuous budgets, requested/retained counts, dropping,
stored parameters and whole-model compute are distinct; identical k does not
guarantee identical realized compute. Current diagnostics do not log token
totals or automate retained-ratio, FLOPs, throughput or memory measurements.

Use validation only to explore/freeze shared soft routing settings and select
each run's best checkpoint. Final comparisons use seeds 1, 2, 3, keeping the
split and shared settings unchanged. Existing dense/discrete AA recipes remain
reference models, but soft training is classification-only while discrete MoE
uses auxiliary weight 0.01; disclose this difference rather than claiming a
routing-only ablation. No auxiliary-disabled discrete control is shipped here.
After settings are frozen, the owner evaluates each selected checkpoint once
on the official test set, using its saved validation alpha, not necessarily
the terminal 0.1. Report test-accuracy mean/std and preserve selected epoch,
configuration/provenance and routing diagnostics. Do not tune on test results;
recipe availability does not authorize agent-launched comparison runs.

## Dense model

The baseline has 64 image patches plus CLS, learnable positions and six
independent pre-norm blocks. All parameters are trainable.
[Model docstrings](../src/moe_experiments/models/) document public interfaces.

| Component | Contract |
| --- | --- |
| [MultiHeadSelfAttention](../src/moe_experiments/models/attention.py) | Biased combined QKV, noncausal scaled-dot-product attention with inverse-square-root head scaling, head merge and biased projection. Training-only probability `attention_dropout` and independent output `dropout`; no masks or weight reporting. |
| [DenseFFN](../src/moe_experiments/models/ffn.py) | Biased Linear(D,F), exact GELU, hidden dropout, biased Linear(F,D), output dropout. Independent tokens, no normalization/residual/routing. |
| [TransformerBlock](../src/moe_experiments/models/transformer_block.py) | Independent learnable LayerNorms over D, `eps=1e-5`. Swappable FFN accepts keyword `x` and preserves `(B,L,D)`. Components own dropout; block dropout controls attention output. |
| [PatchEmbedding](../src/moe_experiments/models/embedding.py) | Biased Conv2d, kernel/stride=patch size; `(B,P,D)`, `P=(image_size/patch_size)^2`, row-major patch order. Fixed channels/square size; no resizing/padding/interpolation. |
| [ViTEmbedding](../src/moe_experiments/models/embedding.py) | Expanded CLS `(1,1,D)`, learnable positions `(1,P+1,D)`, then dropout. Mean-zero normal CLS with `cls_init_std`; zero initial positions. |
| [ViT](../src/moe_experiments/models/vit.py) | Embedding, blocks, final default LayerNorm, CLS selection and biased classifier. `(B,C,IH,IW)` to raw `(B,num_classes)` logits, no softmax. |

```text
y = x + attention(norm1(x))
output = y + ffn(norm2(y))
```

Components add no other normalization/residuals, block-level dropout, FFN
registry or classifier. Linear/convolution/classifier layers use PyTorch
initialization; evaluation disables dropout. Token components preserve
`(B,L,D)`; incompatible widths/image sizes/channels raise `ValueError`.
Jaxtyping/beartype checks annotations only in tests, not production validation.

ViT requires `num_experts`, `expert_hidden_dim`, `capacity_factor` either
all absent/None (dense) or all supplied (fresh MoE per block); partial settings
raise `ValueError`. `top_k` defaults to one; CLI supports every validated K.
Ordinary forward returns logits only.

### Dense parameter accounting

Counts include biases and LayerNorm parameters; D=192, F=768:

| Group | Formula | Parameters |
| --- | --- | ---: |
| Six attention modules | `6 * (4*D^2 + 4*D)` | 889,344 |
| Six FFNs | `6 * (2*D*F + F + D)` | 1,775,232 |
| Block LayerNorms | `6 * 4*D` | 4,608 |
| Patch projection | `D * 3 * 4^2 + D` | 9,408 |
| CLS / positions | `D + 65*D` | 12,672 |
| Final LayerNorm | `2*D` | 384 |
| Classifier | `D*100 + 100` | 19,300 |
| **Total** | Disjoint groups | **2,710,948** |

FFNs contain 1,769,472 linear weights and 5,760 biases.

## MoE model

### Routing and capacity

[TopKRouter](../src/moe_experiments/models/moe/router.py) applies a default-initialized
biased projection and softmax to normalized `(B,L,D)` tokens. Select K distinct
experts by descending probability, lower index on ties. Return probabilities
`(B,L,E)`, int64 indices and raw gates `(B,L,K)`, including `(B,L,1)` for
top-1 routing. Width mismatches fail. Fixed-K routers add no noise, capacity,
loss or state.
[MoEFFN](../src/moe_experiments/models/moe/ffn.py) registers independent
DenseFFNs in a plain `nn.ModuleList` at `experts`, with explicit expert width,
shared dropout and no seed reset. The list supports integer indexing and
slicing and has no separate forward. Parameter initialization order and
`experts.<index>.*` state-dict keys are unchanged.

`MoEFFN` routes all T=B*L tokens, including CLS. Training and evaluation share
per-expert capacity
`C=ceil(K*T/E*capacity_factor)`. Pool all selection ranks; retain highest raw
gates, breaking ties by earliest flattened batch/token position. No reserved
first-choice capacity. A factor at least E/K prevents dropping.

Gather retained tokens, execute each nonempty expert once as `(1,selected,D)`,
weight by raw gates and scatter back:

```text
output[t] = sum_{i in retained selected experts(t)} p[t,i] * Expert_i(x[t])
```

Preserve token order and noncontiguous inputs. No gate renormalization,
rerouting, residual or normalization. Rejected assignments are not executed;
fully dropped tokens contribute zero, preserving the surrounding residual.
Task gradients use retained gates/expert outputs, not discrete selection;
fully dropped tokens have no FFN task gradient. Identical experts without
dropping produce `sum_selected(p)*DenseFFN(x)`; only K=E guarantees equivalence.

The shared dispatch engine accumulates in place into a fresh, forward-local
output buffer. Caller inputs, gates and outputs retained from earlier forwards
are not mutated. Per-expert assignment scans, capacity ranking and expert
execution order are unchanged.

### Continuous soft top-k operator

The standalone `models/moe/soft_top_k.py` interface is
`soft_top_k(*, logits: Tensor[T,E], k: Tensor[], alpha: Tensor[]) -> Tensor[T,E]`.
It selects larger logits using the Laplace CDF:
`p[t,e] = F_Laplace((logits[t,e] - b[t]) / alpha)`, with each row summing
to the shared, possibly fractional budget `k`. Smaller `alpha` sharpens gates.
The root uses sorted cumulative log-sum-exp, interval lookup and a closed-form
quadratic, not iterative optimization or post-hoc normalization.

Inputs must be finite, nonempty float32/float64 tensors on the same device
and with the same dtype; `k` and `alpha` are scalars, `0 < k < E` and
`alpha > 0`. Invalid inputs raise `ValueError`. Output preserves shape,
device, dtype and expert order, with gates in [0,1] up to numerical precision.
Analytical first-order gradients cover logits, k and alpha; higher-order
differentiation is unsupported. Inputs and retained graphs are not mutated.

This is a continuous relaxation, not a sparse router. Hard gate truncation
is described separately below; fixed-K routing retains its separate softmax
algorithm, configuration and model outputs.
CPU float64 gradcheck and CPU/MPS float32 numerical checks establish local
verification. MPS does not support float64; CUDA checks require a CUDA host
and must not be claimed executed on this machine.

### Soft top-k router and temperature helper

S10.2 adds `SoftTopKRouter(*, d_model: int, num_experts: int, tau: float,
hard_threshold_coeff: float)`. Its `forward(x: Tensor[B,L,D], *,
k: Tensor[], alpha: Tensor[])` returns continuous and sparse gates, both
`(B,L,E)` in original expert order. A biased default linear projection consumes
already-normalized tokens; there is no extra normalization, noise or softmax.
Reshaping flattens B*L for the standalone operator, preserving noncontiguous
input support and native float32/float64. Tensor k and alpha remain differentiable;
the operator's existing validation applies. Width mismatch raises ValueError.
Finite nonnegative tau and finite positive hard_threshold_coeff are validated
settings preconditions; scalar settings validation belongs to S10.5 config.

The routing layouts differ because soft routing selects a variable number
of experts per token:

| Layout | Fixed top-k routing | Soft top-k routing |
| --- | --- | --- |
| Selected expert count | Fixed K per token | Variable K_t per token, bounded by c |
| Full scores | Softmax probabilities `(B,L,E)`, sum to 1 | Continuous LapSum gates `(B,L,E)`, sum to k |
| Selected assignments | Expert indices and raw gates `(B,L,K)` | Sparse gates `(B,L,E)` in original expert order; zero means unselected |
| Return tuple | `(probabilities, indices, gates)` | `(continuous_gates, sparse_gates)` |

Fixed-K routing retains the K axis even when K=1. Soft routing avoids padding
variable-length index lists: sparse gates encode selection and weights
together. Neither router renormalizes selected gates.
`SoftTopKRouter` is not a drop-in replacement for the current fixed-K
`MoEFFN` dispatch; the soft forwards extract variable nonzero assignments as
described below.

### Variable-expert dispatch

In both soft forwards, `MoEFFN` routes already-normalized tokens `(B,L,D)`
with `SoftTopKRouter` and dispatches its sparse raw gates `(B,L,E)` internally.
Zero gates are unselected. The FFN rejects nonfinite or negative computed
sparse gates with `ValueError` before expert execution.

Nonzero requests become flat token/expert/weight arrays, without padded
maximum-K shapes. Capacity is `ceil(k*T/E*capacity_factor)`, using detached
k only for the discrete capacity calculation. Each expert retains highest
raw gates, with earliest flattened token positions winning ties, then executes
once on its retained tokens. Weighted outputs accumulate in original token
order; no renormalization, rerouting or residual is added. Tokens with no
retained requests produce zero output.

Retained gates preserve upstream derivatives through logits, k and alpha;
discrete masks/capacity do not. Masked logits can retain LapSum-coupled
gradients. Existing discrete forwards use the same dispatch engine but keep
all explicitly selected requests, including numerically zero weights.

The discrete cap is `c = min(E, ceil(k * hard_threshold_coeff))`, using detached
k only for this cap. Stable descending sorting breaks ties by lower expert
index. With descending scores p_(j), the threshold is
`clamp(tau*k/E, min=p_(c), max=p_(1))`. Keep only scores >= threshold among
the first c positions, ensuring `1 <= K_t <= c` even on ties. Do not
renormalize: sparse mass can differ from k. Gradients flow through retained
continuous gates, not the discrete mask/cap; LapSum coupling can still give
masked logits gradients. Training and evaluation use identical settings.

`cosine_temperature(*, alpha_start: float, alpha_end: float, step: int,
total_steps: int) -> float` is pure and stateless. Finite positive endpoints
are validated settings preconditions. Negative step or nonpositive total_steps
raises ValueError. For N>1 use progress=step/(N-1) and
`alpha_end + (alpha_start-alpha_end)*(1+cos(pi*progress))/2`; step>=N-1
returns alpha_end. Thus first/last updates use start/end; N=1 uses end,
and equal endpoints remain constant. It does not own a training clock.

The [paper, sections 4–5](https://arxiv.org/html/2606.17952v1) describes
threshold truncation, input-dependent counts, bounds on active experts and
cosine temperature annealing. Those descriptions are distinct from executable
details in the [pinned implementation](https://github.com/dlcuda/SoftMoE/blob/a7853394d5f1161440c0907856e22f8c27d58277/patches/megatron-softmoe.patch):
`compute_soft_topk` uses >=threshold without a strict tie cap, an unclamped
ceil cap passed to torch.topk, and forced float32 scores before output casting.
Our deliberate differences are stable strict tie handling, cap saturation at E
and S10.1 native float32/float64. Its `SoftTopKAlphaScheduler` is stateful,
multi-point cosine with current_iter/total_iters; ours is a stateless
single-segment helper with explicit first/last-update endpoints. These are
implementation differences, not claims of flaws in the paper.

### Layer-wise soft expert budget (S10.4 contract)

Soft models opt in with ViT constructor settings `k_target`,
`tau`, `hard_threshold_coeff` and `learn_k`. Soft routers register one scalar
`eta`, initialized to zero, only when learning allocation is enabled.
For M participating layers, ViT stacks these parameters without detaching and
computes `k_l = 1 + M*(k_target-1)*softmax(eta)_l`.
Learned targets require `1 <= k_target < 1+(E-1)/M`; fixed targets retain
`0 < k_target < E`. Computed budgets must be finite and strictly below E.
Invalid combinations or budgets raise ValueError without clamping.

`ViT.layer_expert_budgets()` returns differentiable budgets shaped `(M,)`;
fixed mode registers no allocation parameters. Target one and a single
participating layer cannot redistribute budget and have zero eta gradients.
Conservation describes continuous gate mass, not actual expert counts or
FLOPs after thresholding and dropping.

`forward_with_soft_routing(x, *, alpha)` returns logits from ViT.
TransformerBlock and MoEFFN expose the same explicit path with an additional
scalar tensor `k`; each layer passes the same budget to its router and
internal sparse dispatch. Alpha is explicit, not scheduled here. Soft models
reject ordinary discrete forwards and `forward_with_metrics` explicitly.
Dense/discrete models retain their remaining forward interfaces,
initialization and checkpoint keys. Soft recipes and production lifecycle
follow their explicit contracts in this specification.

### Soft routing diagnostics (S10.6 contract)

`forward_with_soft_metrics(x, *, k, alpha)` on MoEFFN and TransformerBlock
returns tokens and a frozen `SoftRoutingMetrics`. ViT exposes
`forward_with_soft_metrics(x, *, alpha)`, returning logits and diagnostics
keyed by zero-based block index. Metrics and ordinary soft forwards share
router, capacity dispatch and backbone execution; there is no second routing
pass or cached diagnostic state. Diagnostic tensors are detached and remain
on the input device; logits and task gradients are unchanged.

| Field | Definition | Epoch aggregation |
| --- | --- | --- |
| `mean_active_experts` | Mean positive sparse gates/token after thresholding, before capacity | Token-weighted mean |
| `k` | Continuous layer budget used by this forward | Token-weighted mean |
| `router_entropy` | Mean natural-log entropy of full continuous gates normalized across experts, before thresholding/capacity; zero terms contribute zero | Token-weighted mean |
| `tokens_dropped` | Int64 tokens retaining no assignment | Sum |
| `capacity_overflow` | Int64 rejected assignments per expert `(E,)` | Sum |
| `token_count`, `capacity` | Python ints T=B*L (including CLS) and actual per-expert capacity | Not logged |

Continuous budgets, observed active counts and retained counts are distinct.
Soft diagnostics contain no auxiliary loss. Layer-wise epoch `k` means
describe allocation, not epoch-end snapshots or FLOPs.

`ClassificationModule.log_soft_routing_metrics(*, stage, layer_metrics)`
is an explicit adapter called inside an attached Lightning step/hook.
The module accumulates per-stage, per-layer token-weighted means and rejection
sums across steps and logs epoch scalars at epoch end, with independent
stage/epoch reset. Names follow `{stage}_moe_layer_{block}_{metric}`, with `_expert_{i}`
for overflow vectors. Values persist as SQLite-backed MLflow metric histories;
no duplicate JSON diagnostic artifact is produced.
Production soft classification steps use this adapter and the real soft
metrics forward automatically, without a second routing pass.

### Soft routing configuration (S10.5 contract)

The flat `model.moe` configuration retains all existing defaults and adds
`routing_mode: Literal["top_k", "soft_moe"] = "top_k"` and strict
`learn_k: bool = False`. The nullable float fields `k_target`, `alpha_start`,
`alpha_end`, `tau` and `hard_threshold_coeff` default to None; soft mode
requires all five explicitly. Alpha endpoints and hard_threshold_coeff are
positive finite values; tau is finite and nonnegative. Fixed budgets require
`0 < k_target < num_experts`. Learned budgets additionally require
`1 <= k_target < 1+(num_experts-1)/num_layers`, with every block participating.
Equal alpha endpoints are constant; unequal endpoints use the existing
stateless cosine semantics, including increasing endpoints. Configuration
owns no clock, total_steps or scientific defaults.

Top-k mode rejects non-null soft-only fields and learn_k=True. Soft mode
requires the legacy top_k=1 compatibility placeholder, which is unused for
soft routing; capacity uses k rather than top_k.

Production builders supply the soft budget, allocation and threshold settings
explicitly rather than constructing a top-k substitute. Soft production
training/evaluation require `aux_loss_weight=0.0`: a positive value raises
ValueError before training side effects or evaluation checkpoint retrieval
and test reservation. The configuration still permits positive weights for
programmatic diagnostics; no soft auxiliary loss is defined.

### Soft production lifecycle (S10.7a contract)

ClassificationModule takes required keyword-only `alpha_start` and `alpha_end`
settings. Both are None for dense/top-k models and explicit positive endpoints
for soft models. Soft training uses classification cross-entropy with configured
training-only smoothing, without a balancing loss or fabricated auxiliary metric.
AdamW includes all soft router/expert parameters and learned allocation scalars.

Temperature uses the existing stateless cosine helper with zero-based upcoming
optimizer-update index and the Trainer's finite estimated update count.
Accumulated microbatches share alpha; capped batches and incomplete accumulation
groups count exactly as in the LR schedule. First/last updates use start/end;
one update uses end. Validation uses the last completed update's temperature
without advancing or resetting the clock. Ordinary soft module forwards and
test steps use the stored temperature.

Only soft modules persist a scalar temperature buffer in their state dict.
Best-validation checkpoints save the temperature used for that validation
alongside the selected weights and allocation parameters. Final evaluation
strictly restores this state, including when the best epoch precedes completion;
it does not substitute alpha_end or restore an optimizer to recover the clock.
Missing, nonfinite or nonpositive selected temperature state fails explicitly
before inference and test reservation. Existing dense/top-k checkpoint keys
and once-only evaluation, tracking and selection rules remain unchanged.

### Load-balancing loss and forward interfaces

[load_balancing_stats](../src/moe_experiments/models/moe/load_balancing.py)
takes probabilities `(B,L,E)` and int64 indices `(B,L,K)`,
including K=1. Rank-2 indices are unsupported. It uses all pre-capacity
tokens/assignments, including overflow:

```text
f_i = requested assignments to expert i / (K*T)
P_i = mean probability for expert i over T tokens
aux_loss = E * sum_i(f_i * P_i)
```

`load_balancing_stats` returns `(aux_loss, expert_fraction, mean_router_prob)`,
with detached `expert_fraction` and `mean_router_prob` vectors shaped `(E,)`.
`MoEFFN.forward_with_metrics` reuses both reductions for diagnostics.
Gradients flow through probabilities, not counts. Balanced fractions give one;
K=E gives constant one and zero router gradient. Empty/incompatible shapes fail.
Invalid indices raise `RuntimeError` before one-hot encoding, synchronizing
to avoid asynchronous MPS failure; dtype/device errors propagate.

Ordinary forwards compute neither loss nor diagnostics. Explicit paths share
dispatch/backbone execution, without hooks, cached losses or routing state:

| Method | MoEFFN | TransformerBlock | ViT |
| --- | --- | --- | --- |
| `forward_with_metrics(x)` | Tokens, differentiable unweighted scalar loss, frozen RoutingMetrics | Residual-updated tokens, loss and metrics (both None for dense) | Logits, mean MoE-layer loss, metrics by zero-based block index (None/empty for dense) |

Explicit MoE paths reject empty inputs.

### Routing metrics and logging

[RoutingMetrics](../src/moe_experiments/metrics/routing.py) holds detached
input-device tensors, separate from the differentiable loss:

| Field | Shape/type | Definition | Epoch aggregation |
| --- | --- | --- | --- |
| `expert_fraction` | float `(E,)` | Requested counts / (K*T), including overflow | Token-weighted mean |
| `mean_router_prob` | float `(E,)` | Mean full softmax probability | Token-weighted mean |
| `router_entropy` | float scalar | Mean `-sum_i(p_i*log(p_i))`; natural log, zero terms contribute zero | Token-weighted mean |
| `tokens_dropped` | int64 scalar | Tokens retaining no assignment | Sum |
| `capacity_overflow` | int64 `(E,)` | Rejected assignments per expert | Sum |
| `aux_loss` | float scalar | Unweighted pre-capacity loss | Token-weighted mean |
| `token_count`, `capacity` | Python ints | T, C | Not logged |

Overflow equals dropped tokens at K=1, but can exceed them at K>1.
Epoch auxiliary means average forward losses, not pooled-epoch recomputation.
Train/validation/explicit test collect metrics from the same logits forward,
even at zero auxiliary weight. Dense steps emit none.
`ClassificationModule` accumulates per-stage, per-layer token-weighted means
and rejection sums across steps and logs epoch scalars at epoch end as
`{stage}_moe_layer_{block}_{metric}`, with `_expert_{i}` for vectors;
stages/epochs aggregate and reset independently, adding no state-dict keys.

## Data

Default split: 45000/5000 of the official 50000 training examples; keep all
10000 official test examples for final evaluation. Downloading is not testing.

### Persisted training split

[create_split](../src/moe_experiments/data/split.py) uses private
`random.Random(split_seed)` to shuffle `0..49999`, taking training indices first.
No stratification/global RNG change. Positive split sizes total 50000.
Persisted order is authoritative; record Python/toolchain for regeneration.
`DataSplit` stores seed and ordered indices, rejecting unknown fields,
invalid types/seeds (including boolean indices), empty partitions and
missing/duplicate/overlapping/out-of-range indices. UTF-8 JSON is indented
with a final newline; I/O/decoding/JSON/validation errors propagate.
Split creation needs no images and may replace its explicit output.

### Transforms and preparation

[Transforms](../src/moe_experiments/data/transforms.py) use torchvision v2 on
PIL RGB/channel-first uint8. Training: RandomCrop(32, constant-zero padding),
horizontal flip, optional CIFAR10 AutoAugment (NEAREST, fill 0), float32
scaling to `[0,1]`, normalization. Disabled AutoAugment preserves the original
sequence and RNG consumption. Evaluation only scales/normalizes, consuming
no augmentation RNG. Output `(3,32,32)`; no resizing, Mixup, CutMix or seed reset.
Fixed CIFAR-100 mean `(0.5071,0.4867,0.4408)`, std `(0.2675,0.2565,0.2761)`
are neither editable nor run-computed. New datasets need coordinated
loader/normalization/constraint changes.

[download_cifar100](../src/moe_experiments/data/download.py) uses official
torchvision metadata at an explicit root: reuse valid files, repair from
valid cache or refetch corrupt/missing archives. Verify train/test/meta
before reuse and after extraction. `verify_cifar100` never downloads,
extracts or loads images. Neither operation builds loaders/evaluates.
CLI validates config/dataset first and exposes no URL/checksum overrides.

### Lightning data integration

[CIFAR100DataModule](../src/moe_experiments/data/datamodule.py) takes explicit
paths/settings; preparation only verifies. Setup isolates fit/validate/test;
unsupported stages and premature loaders fail. Require image dimensions/
classes `(32,3,100)`, official lengths and compatible split seed/sizes.
`split_path=None` is permitted only for test.

Separate train/validation pool instances use persisted indices and distinct
transforms (roughly 150 MB duplication). Only training shuffles/drops tails;
validation/test retain every example in order. Default training gives
351 batches/44928 images, with 72 shuffled omissions per epoch; zero batches fail.
Workers/pinning are configurable, persistent workers disabled.
Independent run-seeded loader generators advance; workers use Lightning rank-0
seeding. Main-process augmentation needs caller seeding; DataModule does not
reset global RNGs or automatically download/split/evaluate.

## Package command-line interface

`moe-experiments` is the package's Typer console entry point.
`python -m moe_experiments` invokes the same application. The root application
registers existing command functions directly; implementation modules are not
standalone CLIs and do not register their own applications.

| Command | Purpose |
| --- | --- |
| `moe-experiments data download` | Validate the recipe and prepare its dataset. |
| `moe-experiments data verify` | Validate the recipe and verify prepared data without downloading. |
| `moe-experiments data split` | Write train/validation indices from the recipe. |
| `moe-experiments train` | Fit using prepared data, an existing split and `--tracking-dir`; fingerprint-match a completed job or create a staged attempt. |
| `moe-experiments evaluate` | Evaluate a successful staged-v1 run's Best checkpoint once on the full test set, or verify and skip an existing successful evaluation. |
| `moe-experiments recover publish` | Recover publication or verification-only cleanup for a completed staged training attempt. |
| `moe-experiments recover evaluation` | Publish a staged evaluation payload without inference, verify a finished attempt, or explicitly retry full-test inference after an incomplete attempt. |

Root invocation without arguments displays help and never starts work.
Root/subapp/command `--help` displays the corresponding interface; invalid
commands and missing required options fail without starting an experiment.
Numerical settings come only from YAML; direct CLI paths resolve from the
caller's working directory. `train` requires `--tracking-dir` and accepts
`--new-attempt`; `evaluate` requires `--tracking-dir`; these do not supply
numerical settings or preparation defaults.

Task invokes this package interface and retains orchestration, defaults and
data-preparation dependencies. Training freshness is decided by fingerprinted
MLflow attempts, not Task checksum outputs; Task invokes `train` on each call.
Development commands and `tracking:ui` remain Task targets, not package
subcommands. Direct `train` does not download, run separate verify/split stages
or generate a split; prepared-data and persisted-split validation remain
required. Evaluation freshness is likewise decided by the source reservation
and verified evaluation attempts in MLflow; Task invokes `evaluate` on each call.

## Dense training

[ClassificationModule](../src/moe_experiments/training/module.py) wraps an
explicit ViT and optimization settings, accepting tuple/default-collated
image/int64-label batches. Its shared step calls PyTorch's `F.cross_entropy`
directly for differentiable batch-mean loss on `(B,N)` logits and `(B,)`
targets in `[0,N)`, without pre-applied softmax or class weights.
Training smoothing uses `q=(1-epsilon)*one_hot(target)+epsilon/N`;
validation/test use zero. Omitted legacy AutoAugment/smoothing fields resolve
to false/zero. Both entry points supply required implementation settings;
smoothing adds no state-dict keys.

Training and final test evaluation share
[build_classification_module](../src/moe_experiments/training/build.py), which
assembles the ViT and classification module from resolved configuration.
Only ViT construction runs inside the configured device context; classification
module construction follows outside it. Callers retain configuration loading,
early rejection, device checks, seeding, data, tracking and checkpoint lifecycle.

Top-k MoE training minimizes `cross_entropy + aux_loss_weight * mean(layer_aux_losses)`,
weighted once in the module. Zero-weight MoE still collects diagnostics.
Dense/soft training and all validation/test objectives are classification-only.
Log epoch-only `{train,val,test}_{loss,accuracy}`, `train_classification_loss`,
and unweighted `train_aux_loss` when MoE auxiliary training is enabled.
Losses are sample-weighted; micro/top-1 accuracy is a `[0,1]` fraction using
independent registered TorchMetrics objects, including one-class ViTs.
Lightning computes/resets them; routing aggregation is separate.

### AdamW and optimizer-update schedule

Native automatic optimization uses one all-parameter AdamW group (including
bias/norm), accumulation and global-norm clipping; no custom optimizer hooks.
Actual updates/epoch are `ceil(capped_training_batches/accumulate_grad_batches)`;
Lightning flushes tails each epoch. Estimated updates/batches must be finite
positive integers; warmup updates multiply updates/epoch by `warmup_epochs`.

[build_lr_scheduler](../src/moe_experiments/training/schedule.py) uses LambdaLR
with step interval/frequency 1. For total updates S, warmup W, base LR a,
minimum m and zero-based upcoming update s:

| Phase | Rate |
| --- | --- |
| Warmup, `s < W` | `a * (s+1) / W` |
| Decay after warmup | `m + (a-m) * (1+cos(pi*(s-W+1)/(S-W))) / 2` |
| No warmup, `S > 1` | `m + (a-m) * (1+cos(pi*s/(S-1))) / 2` |
| One update / after completion | `m` |

Require S>0, `0<=W<S`, a>0, `0<=m<=a`, otherwise `ValueError`.
Construction prepares the first rate; advance after optimizer updates,
not minibatches. Final LR stays at m. State restoration requires original
base rates/config before optimizer/scheduler state; CLI resume is unsupported.

### Execution and reproducibility

The `moe-experiments train`
[command](../src/moe_experiments/training/entrypoint.py) requires config,
root, split, tracking directory, experiment and repository; `--new-attempt`
explicitly requests another attempt for an already verified successful match.
Validate settings, prepared data/split, device, clean repository and the complete
material-input fingerprint before creating a tracking run. Construct training
components from that same validated configuration. Seed before model
initialization/iteration. Use configured precision/budget/clipping/accumulation/
caps/cadence, with native summary/progress. Fit never loads official test images
or downloads/generates splits.

Lightning uses `deterministic="warn"`, `benchmark=False`; warnings remain visible,
without CPU fallback/indexing or routing changes. Exact replay is not guaranteed
across hardware/toolchains. Same-stack bounded seed-67 replay is required for
CPU dense/top-1/top-2 and dense MPS; loader/augmentation sequences replay across
runs and advance across epochs with zero/one worker.
MPS MoE lacks deterministic `index_put_with_accumulate_mps`/`scatter_reduce_mps`:
exact-replay cases remain unexecuted expected failures, while ordinary
warning-mode training is tested. Final comparison seeds are 1, 2, 3.

### Checkpoints and smoke checks

At each completed epoch, stage full Best and Latest checkpoints under
`<tracking-dir>/staging/<run-id>/`. Best maximizes epoch `val_accuracy`, retaining
the earliest epoch on ties; Latest records the most recent committed epoch and
binds the Best selected at that boundary. Loss and routing diagnostics do not
select. Run all configured epochs; no early stopping, resume, or final
in-memory reload. Checkpoint and recovery-record replacement follows the
crash-safe S12.3 contract. No permanent checkpoint is written under `models/`.

After `Trainer.fit` returns successfully, validate the configured training
budget and staged evidence, write the completion marker, publish and read back
the required artifacts, and only then mark the run `FINISHED`. Remove staging
only after verified success. Fit failures are `FAILED`; Ctrl-C is `KILLED`;
failed or interrupted attempts retain staging for inspection. Publication errors
also retain staging and do not imply successful completion. The S12.4 publication
and recovery rules remain authoritative.

[dense_smoke.yaml](../configs/dense_smoke.yaml) keeps the full backbone and
training components: seed 1, split 45000/5000 with seed 42, MPS/float32,
batch 2, two epochs/one warmup epoch, accumulation/cadence 1, three train/
two validation batches per epoch. Six updates present 12 training/eight
validation images. Use prepared data and explicit tracking storage. Verify
changed seeded parameters, finite reloadable `(2,100)` logits, config/provenance/
metrics/status and byte-identical published checkpoint retrieval. An unchanged
job skips only after matching artifacts are verified; Task does not infer
freshness from a local checkpoint. Smoke accuracy is not model-quality evidence.

## Tracking

Training and evaluation use the selected tracking directory, containing
`mlflow.db` and `artifacts/`, and the staged-v1 lifecycle. Training creates or
reuses its experiment with that artifact root and rejects an existing
experiment with another artifact location; initialization failures after run
creation mark the run `FAILED` (Ctrl-C: `KILLED`), and cleanup errors do not
replace the original exception. Training logs through a deferred-publication
logger.
Each new run records the resolved configuration, Git provenance, fingerprint
tags and `fingerprint/inputs.json`. The fingerprint requires a clean repository;
its `git_dirty` provenance is therefore `false`. Metrics are logged
synchronously. `Trainer.fit` success alone does not finish the run: staged
completion and verified artifact readback must precede `FINISHED`. Fit errors
are `FAILED`; Ctrl-C is `KILLED` with nonzero exit. Failed or interrupted runs
retain staging; no mid-epoch checkpoint or SIGTERM/force-kill handling is added.
LR remains sampled at Trainer cadence.

Within the selected tracking store and experiment, training matches runs by the
schema-versioned fingerprint tag. If successful matching runs exist, select the
one with greatest MLflow `end_time`, breaking ties by lexicographically greatest
run ID. Verify its staged-v1 publication state, manifest and required artifact
bytes before skipping; a missing or invalid artifact is an error, never a reason
to retrain or fall back to an older match. A skip exits successfully and logs
the verified run ID and fingerprint through Loguru.

If no verified successful match exists but any matching run is incomplete,
failed, interrupted or has invalid/unpublished artifacts, stop for inspection
instead of starting automatically. Otherwise create a new attempt. The explicit
`--new-attempt` option may bypass the ordinary skip only after the lightweight
Best-only verification of every matching FINISHED success and there is no
incomplete or invalid matching attempt; it never overrides recovery or
publication checks. With no existing
match, training starts a new attempt. Task freshness cannot bypass these rules.

### Final test evaluation

`moe-experiments evaluate --tracking-dir PATH --run-id ID --root PATH
--repository PATH` evaluates a successful staged-v1 training run's selected
Best weights once on the full official test set. Results live only in MLflow;
there is no local result file or output-path option.

**Source verification (no side effects).** The source must be an active,
FINISHED staged-v1 training run in the selected tracking directory, not an
evaluation attempt. Download and authenticate the published manifest using its
tagged SHA-256, validate its complete required-artifact inventory, then verify
and download only the resolved configuration, fingerprint, Best recovery
record and Best checkpoint needed by inference. Do not download or deserialize
Latest or audit per-metric history during this downstream read-only check;
original publication and `recover publish` retain those full checks. Verify the
Best record's ownership, artifact identity, checkpoint contents and selected
boundary, then reuse the already-deserialized checkpoint without another load
or cleaning training staging. The verified `recovery/best.json` names the
evaluation checkpoint; its artifact path, SHA-256, epoch and update are the
selected identity. Reconstruct the model from the published
`config/resolved.json` and strictly load the Best checkpoint's
`state_dict`, without current YAML, device/batch overrides or optimizer
restoration. Reject soft MoE with a nonzero auxiliary weight or a non-finite or
non-positive selected soft temperature, an unavailable device, and missing or
invalid prepared test data (never downloaded). These failures create no run,
tag or staging.

**Reservation and attempt records.** An unreserved source gets a new child
run in the source experiment tagged `mlflow.parentRunId` and `source_run_id`
(the source ID), `evaluation_protocol=staged-v1`, `evaluation_attempt=1`,
`publication_state=pending`, `checkpoint_artifact`, `checkpoint_sha256`,
`git_commit` and lowercase `git_dirty`, with `config/resolved.json` logged.
Evaluation does not require a clean repository. The source tag
`evaluation_run_id` is then set to the attempt ID and
`staging/<evaluation run ID>/` is created. That source tag is the reservation:
it always names the first attempt and is never changed or removed. A retry
attempt additionally carries `previous_evaluation_run_id`. A source's attempts
are found through their `source_run_id` tag; each attempt's tags are its linked
record, and every attempt is retained.

An interruption between creating attempt 1 and setting the reservation can
leave an orphan attempt. If a source without `evaluation_run_id` already has
runs tagged with its `source_run_id`, evaluation stops before inference. It
creates no attempt and adds no tag, and its error names the orphan run IDs so
the owner can inspect them. Recovery rejects such an attempt because its
source has no reservation. Resolving an orphan is a manual owner decision.

For a reserved source, if an attempt is FINISHED, verify it (below), log the
source and attempt IDs and exit successfully without inference. Otherwise stop
and direct the owner to inspect it and use `recover evaluation`. Neither
`--force`, Task nor a new invocation can repeat inference.

**Inference.** Use the saved seed, device, float32 precision and batch size
with warning-only determinism. Evaluate all 10000 test examples in original
order, retaining tails and ignoring train/validation caps. No augmentation,
fit, optimizer, downloads, split generation or train/validation images;
test-only setup uses `split_path=None`. Count actual samples and require
exactly 10000, with finite `test_`-prefixed metrics including `test_loss` and
`test_accuracy`. Sample-weighted test loss/accuracy and routing diagnostics are
the metrics.

**Staged results and publication.** Atomically write
`staging/<evaluation run ID>/results.json` (temporary file, flush, replace):
a JSON object with `schema_version` (`1`), `source_run_id`,
`evaluation_run_id`, `attempt`, `previous_evaluation_run_id` (`null` for the
first attempt), `checkpoint_artifact`, `checkpoint_sha256`, `selected_epoch`,
`selected_global_step`, `sample_count` and `metrics`. Its presence and validity
are the complete-payload proof. Publication logs each metric at
`selected_global_step` unless the attempt already records that exact value at
that step (a conflicting value is an error), uploads the exact staged bytes as
`evaluation/results.json`, reads the artifact back and compares its size and
SHA-256, sets `results_sha256` and `publication_state=verified`, sets FINISHED,
rereads the status, and only then removes the attempt's staging. The source's
artifacts, metrics and status are never modified; only its reservation tag is
added.

A FINISHED attempt is verified by `evaluation_protocol=staged-v1`,
`publication_state=verified` and a published `evaluation/results.json` whose
digest equals `results_sha256` and whose payload names that attempt, its source,
attempt number and checkpoint identity. Missing or invalid evidence is an
error, never permission to evaluate again.

Errors after reservation mark the attempt FAILED (Ctrl-C: KILLED) best-effort,
never downgrade a confirmed FINISHED status, retain the attempt's staging and
the reservation, and surface the original error.

**Recovery and explicit retry.** `moe-experiments recover evaluation
--tracking-dir PATH --run-id ID --confirm-not-running [--retry-inference
--root PATH --repository PATH]` takes an evaluation attempt ID, which must be
its source's most recent attempt (greatest `evaluation_attempt`). Confirmation
is required for every recovery; it records the owner's inspection, not a
process-liveness guarantee. The source is verified as above.

- A FINISHED attempt receives read-only verification and staging cleanup and
  is never republished.
- A RUNNING, FAILED or KILLED attempt with a staged `results.json` matching its
  attempt ID, source, attempt number, previous attempt and checkpoint tags, with
  10000 samples and valid metrics, is published without inference.
- An existing but invalid staged payload is an error requiring inspection.
- Without a staged payload, recovery fails unless `--retry-inference` is given,
  which then requires `--root` and `--repository`. The attempt's
  `mlflow.parentRunId` must name the verified source before retry can run
  inference or change any attempt record. The source's Best SHA-256 must
  equal the attempt's `checkpoint_sha256`. A RUNNING prior attempt is
  marked FAILED; its record and staging are retained. Attempt N+1 is created as
  above with `evaluation_attempt=N+1` and `previous_evaluation_run_id`, without
  changing the reservation, then runs inference, staging and publication.
- `--retry-inference` is rejected for a FINISHED attempt or an existing staged
  payload. No retry is automatic, and none is permitted once any attempt of the
  source is FINISHED.

A retry is an intentional exception to once-only inference, using the same
verified checkpoint, saved configuration, official test data and settings;
its `attempt` and `previous_evaluation_run_id` disclose it in the results.
Operation is sequential and single-owner, not concurrent or distributed safe.
Agents test synthetic inputs, not official test data.

The [routing capture](#routing-capture) is a separate test-set pass. It
neither consumes nor satisfies the official evaluation reservation.

### Routing capture

`moe-experiments capture-routing --tracking-dir PATH --run-id ID --root PATH`
reports the MLflow capture run ID for a successful training run's Best
checkpoint. The owner launches it after training settings and checkpoint
selection are settled. Capture supports discrete MoE at any valid top-k.

Reuse the [final-test source verification](#final-test-evaluation), frozen
Best weights, saved seed, device, float32 precision and warning-only
determinism. Use the same test preprocessing, official order, saved batch
size, batch composition and final partial batch across all 10000 official
CIFAR-100 test examples. Ignore train and validation batch limits. Tokens
compete for capacity within each batch, so rebatching can change retention.
Capture runs in evaluation mode without losses or metrics. It neither requires
nor creates official evaluation and leaves its reservation and the source run
untouched. Ordinary training and official evaluation do not collect traces.
When both stages run, report two test-set passes and their distinct purposes.
Do not use test routing to tune settings or select checkpoints.

**Trace.** `routing/trace.pt` is a schema-version 1 dictionary of primitive
metadata and CPU tensors, loaded with `torch.load(..., weights_only=True)`.
Store one int64 true label per image in official test order, the zero-based
block indices, and the counts of tokens per image, experts and classes. Flatten
token rows in image, block, then token order, with CLS at position zero and
patches in model order. Adjacent `token_offsets` (int64) delimit choices in the
parallel arrays `expert_ids` (int32), `retained` (bool), and `gate_weights`
(float32). Within each token use router choice order. Each retained flag comes
from the actual dispatch of that forward; each gate is the original softmax
probability, including for rejected choices, without renormalization. The
offset layout can represent variable choice counts; discrete captures verify
the saved top-k choices for each token. Dense models and SoftMoE are out of
scope for capture.

**Identity and attempts.** Use a separate capture run in the source experiment
with `mlflow.parentRunId` and a capture-specific `capture_source_run_id` tag.
The capture identity covers the training run, Best artifact, SHA-256, epoch
and update, official test and metadata SHA-256, capture protocol version, and
the saved inference settings. Bind each trace to its capture run ID, attempt
number and prior attempt ID, if any. Verified matching traces are reused;
offline filters, rank selection and plotting do not affect the match.

**Publication and recovery.** Atomically stage a complete trace as
`staging/<capture run ID>/trace.pt` and verify coverage and bundle identity.
Upload the staged bytes and confirm the artifact's size and SHA-256 by reading
it back before setting `publication_state=verified` and confirming FINISHED.
Only then remove successful staging. Confirmed recovery of a FINISHED capture
verifies its artifact before clearing any staging left by an interruption.
Offline analysis requires a verified complete trace and never triggers
inference. After either `publication_state=verified` or FINISHED is recorded,
invalid or missing evidence requires inspection and never permits another
pass, even if the status write did not finish.

A matching incomplete attempt stops a normal invocation. The owner can add
`--confirm-not-running` to finish publication from a verifiable complete trace
in staging or MLflow. If no verifiable complete trace survives, a new pass
also requires `--retry-inference` with the same capture identity. Keep the
prior run and staging and link the new attempt with `previous_capture_run_id`.
Disclose the retry and any partial pass in reporting. Operation is sequential
and single-owner, matching the operational assumption for official evaluation.

### Offline routing visualization (S13.4 contract)

`moe-experiments analyze-routing --tracking-dir PATH --run-id CAPTURE_ID
--output-dir PATH` reads one verified FINISHED `routing-v1` capture through
`load_verified_capture` and writes one interactive `dashboard.html` plus its
sibling `plotly.min.js` bundle in the output directory. Analysis is strictly
offline: it creates no MLflow run, loads no dataset and does not invoke
capture, recovery or official evaluation. Invalid, incomplete, unverified or
tampered captures fail before output is created. Regenerating the dashboard from
the same verified capture deterministically overwrites those two files.

One invocation computes every valid counting view from the verified capture.
The generated dashboard, not the CLI, selects `token_scope` (`cls`/`patches`),
`choice_scope` (`first`/`all` where `top_k > 1`), `assignment_scope`
(`requested`/`executed`), expert-share denominator, top-2 pair denominator and
usage weighting (`count`/`gate`). It also computes every patch-usage rank and
makes each rank selectable. `--classes` is the only optional class selection and
limits the class-specific rank views included in the payload. Defaults in the
pane are patches, all choices, requested assignments, requested-assignment
denominator, token pair denominator, count weighting and winner rank 0.

The compact dashboard payload records summary values rather than pre-rendered
Plotly figures. The dashboard renders one active Plotly figure in each panel
from the selected summary values. A shared sidebar contains true-class, layer,
flow-rank, token-scope, choice-scope, assignment-scope, denominator,
pair-denominator and weighting controls. The assignment control disables and
reconciles executed-only denominators in requested views. The layer control
updates the expert-usage, rank-by-expert and optional top-2-pair panels; the rank
control updates the ranked-flow panel. The class control swaps the ranked-flow
and rank-by-expert figures in place, and clicking a class row or cell in the
usage heatmap selects the same class when it is in the invocation's class
selection. Each panel and sidebar control includes a short description of how
to read or use it; the control description tracks the selected option.

The expert-usage panel compares class share with overall share in each layer.
The image-level ranked-flow panel follows the same images through adjacent
layers; its ribbons count images, its rank means within-image patch usage, and
explicit `tie`/`none` states are retained. The rank-by-expert panel shows image
counts by patch-usage rank and expert state, with mean patch share in hover text.
For discrete top-2 traces only, a fourth panel compares unordered same-token
class pair shares with overall pair shares; executed pairs require both choices
to survive. Standalone figures retain their layer or rank controls, while the dashboard
replaces them with the shared sidebar. Every rendered dashboard title records
the active counting scope and denominator. For top-1 captures, the
choice-scope and top-2-pair controls and panel are omitted because `first` is
identical to `all` and no pair view exists.

### Offline routing summaries

Offline summarization operates strictly on CPU tensors decoded from a verified
discrete top-k trace (`routing/trace.pt`). `load_verified_capture` verifies an
active FINISHED `routing-v1` capture run (`publication_state=verified`), checks
its `trace_sha256` and `trace_bytes` tags against the downloaded artifact bytes,
and validates bundle metadata, dimensions, ranges and uniform top-k offsets.
Incomplete, unverified or tampered captures fail with `ValueError` without
creating runs or triggering inference. `load_trace_file` validates and decodes a
trace file directly into a `LoadedTrace`.

**Counting views and weighting.** Per-image, per-layer usage vectors shaped
`(N, M, E)` are parameterized explicitly by `token_scope` (`cls` for position 0
or `patches` for positions `1..L-1`), `choice_scope` (`first` for router choice
0 or `all` for choices `0..K-1`), `assignment_scope` (`requested` or `executed`)
and `weighting` (`count` default, or `gate` summing raw softmax `gate_weights`).
In `executed` `first` views, router choice 0 is counted only when `retained` is
true; a surviving secondary choice is never promoted. Images with zero active
assignments in a layer are explicitly flagged.

**Denominators and class-vs-overall comparisons.** Class summaries compare
true-class usage against overall usage in the same model, layer and view,
reporting counts/weights, shares, signed share differences, relative lifts,
drop rates and zero-assignment image counts. Expert usage supports explicit
`denominator`: `requested_assignments` (default: `tokens * choices`, keeping
capacity drops visible and avoiding zero division), `tokens` (fraction of tokens
including each expert) and `executed_assignments` (conditional share among
surviving assignments; `NaN` when zero ran). Empty classes yield `NaN` shares
and lifts. Every summary records its view and denominator labels.

**Patch-usage ranks and cross-layer flows.** Patch-usage ranks are count-based
(`patches` scope) and use competition ranking with explicit `RANK_TIE = -1` and
`RANK_NONE = -2` states rather than breaking ties by expert ID. For sorted
descending counts `v_0 >= ... >= v_{E-1}` at rank `r`: `v_r == 0` yields
`RANK_NONE`, `>= 2` experts sharing `v_r` yields `RANK_TIE`, and a unique expert
yields its index `0..E-1`. Rank summaries report per-image rank states and
shares alongside per-layer class/overall rank counts and mean shares across all
`E + 2` states (`expert_0..expert_{E-1}`, `tie`, `none`). Cross-layer ranked
flows follow the same image across adjacent layers `(l, l+1)` at a selected
rank, giving each image exactly one vote across the `E + 2` states; transitions
are never inferred from layer totals.

**Unordered top-2 pairs.** Pair summarization requires discrete `top_k == 2`
with distinct choices per token and canonicalizes pairs as `(min, max)` in
lexicographic order `(0, 1), ..., (E-2, E-1)`. In `executed` views, a pair is
counted only when both assignments ran; surviving singles and fully dropped
tokens are reported separately. Pair summaries are count-based and support
explicit `denominator`: `tokens` (default, keeping drops and singles visible)
and `executed_pairs` (conditional share among surviving pairs; `NaN` when zero
pairs ran).

### Pipeline and local artifacts

[Taskfile.yml](../Taskfile.yml) invokes `moe-experiments` commands rather than
implementation modules. Data stages retain explicit dependencies and their
applicable checksum freshness. Training and evaluation are exceptions: Task
always invokes their CLIs, which use the material-input fingerprint, the source
reservation and MLflow attempt records for freshness. Edges
establish ordering; dependencies may run concurrently. Freshness is not provenance.

| Stage | Inputs/defaults and behavior |
| --- | --- |
| `data:download` / `data:verify` | CONFIG/ROOT; check train/test/meta integrity, not existence alone. Verify never repairs/downloads. |
| `data:split` | CONFIG; OUTPUT defaults to SPLIT, explicit OUTPUT wins; no images needed. |
| `train` | CONFIG, ROOT, SPLIT and TRACKING_DIR; optional NEW_ATTEMPT requests a repeat of a verified success. Depends only on verify/split, never download/evaluate. Produces no local checkpoint output. |
| `evaluate` | RUN_ID (required), ROOT and TRACKING_DIR; no train/split/download dependencies and no checksum sources or generated outputs. A verified successful evaluation is skipped by the CLI; other reserved states stop for recovery. |
| `capture:routing` | RUN_ID (required), ROOT and TRACKING_DIR; no stage dependencies or checksum freshness. The CLI handles reuse; confirmed recovery uses the CLI directly. |
| `analyze:routing` | capture RUN_ID and OUTPUT_DIR (required), plus TRACKING_DIR and optional CLI class IDs; all counting views are selected in the generated dashboard; no stage dependencies, checksum freshness or MLflow mutation. |

Defaults: ROOT=data/cifar100, SPLIT=data/splits/cifar100.json,
EXPERIMENT=cifar100-comparison. Training matching, incomplete-attempt
inspection and explicit repeat behavior follow the
[fingerprint contract](#fingerprint-inventory-and-canonical-form-schema-version-2);
evaluation reservation, skipping and recovery follow the final-evaluation
contract. Recovery commands are not Task targets. Task paths
resolve from repository root; direct CLI paths from caller directory. Default
Task lists targets; `check` is nonmutating; `test` forwards `--` arguments.

`tracking:ui` runs foreground on localhost, one worker, SQLite/direct artifacts.
TRACKING_DIR must be absolute/local, PORT valid; defaults are repository mlflow/,
port 5000, mlflow.db and artifacts/. Gitignored data/ and mlflow/ hold the dataset,
split, tracking store and temporary staging; successful published checkpoints
live in MLflow, not `models/`. Preserve database/artifacts/checkpoints: local
storage is not an off-machine backup.

### MLflow-owned storage and recovery

The training, evaluation and Task-freshness lifecycle is implemented. Runs from
the earlier legacy artifact layout are neither migrated nor supported by the
current commands. This lifecycle does not implement training resume or authorize
extending a completed run.

The local SQLite database and local MLflow artifact store form the permanent
run record. Shared dataset files and the persisted training split remain
external inputs; their identities are recorded with the run. The resolved
configuration, provenance, metrics, selected checkpoint, latest full recovery
checkpoint and final evaluation results belong to MLflow. The database and
artifact directory must be backed up together; neither staging nor local
MLflow storage is an off-machine backup.

Training and evaluation use per-run workspaces under the configured tracking
directory, separate from MLflow's permanent artifacts; run IDs avoid collisions.
No permanent checkpoint or evaluation JSON files are required in `models/`.
Temporary artifact downloads for evaluation may be removed after use.
After publication and run status are verified, successful-run staging is
removed. Staging for incomplete, interrupted or failed training and evaluation
runs is retained indefinitely until the owner explicitly decides to discard it.
Never silently delete existing run data or treat a surviving checkpoint as proof
of success.

At each completed training epoch, after validation, staging preserves two
distinct roles:

- **Best:** the full checkpoint selected by maximum validation accuracy,
  retaining the earliest epoch on ties. This remains the evaluation checkpoint.
- **Latest:** a full recovery checkpoint at the most recent committed epoch
  boundary, even when that epoch is not the best. This is future resume input,
  not a substitute for best-validation selection.

The recovery record must identify the run, epoch, update, checkpoint integrity,
configuration, exact split and other material inputs. Preserve model, optimizer,
scheduler, callback and relevant soft temperature state, plus the random,
loader and augmentation state needed to continue from that boundary. Record
sufficient toolchain and environment provenance to assess compatibility. The
checkpoint and its recovery record must be mutually consistent. A valid recovery
boundary consists of the committed Latest and its bound Best checkpoint and
selection history, as defined below. Interrupted writes must preserve the
previous valid boundary, even if the independent Best record advances first.
Do not claim exact replay on unsupported or nondeterministic backends.

After training completes, **both** best and latest full checkpoints and required
selection/recovery metadata are published as MLflow artifacts. Their integrity
is verified against the staged files before recording successful completion and
before deleting staging. If training, publication or status recording fails,
retain the working files and surface the failure. A crash can leave a running
or partially published run; inspection or recovery must not invent successful
completion. Recovery may retry publication of a provably completed run without
retraining; it must not automatically resume training or promote an incomplete
run to successful. Repeating cleanup after a crash must not damage artifacts.

Evaluation requires a successful source and its selected best weights. A
source-level reservation and linked record identify each evaluation attempt.
A completed results payload is staged before publication; metrics and
`evaluation/results.json` are stored in the evaluation run. No permanent local
JSON is required. If publication fails after a complete payload is safely staged,
recovery publishes that payload without inference. If inference fails or is
interrupted and no complete payload survives, an explicit recovery command may
retry the full test evaluation. Do not retry automatically. This is an
intentional exception to once-only inference, not permission to repeat a
successfully completed evaluation or tune on test results.

Each retry uses the same verified source checkpoint, configuration, official
test data and evaluation settings. Retain the reservation and all prior attempt
records; link each retry to its source and preceding attempts rather than erasing
failures. A crash may leave an attempt apparently running; inspect it before
starting another, under the existing sequential single-owner policy. Publish a
complete result only after the full test set has been evaluated. Preserve source
artifacts, metrics and status; record the retry and disclose it in reporting.

Task always invokes training; MLflow uses a versioned fingerprint of all material
training inputs: resolved numerical configuration, exact ordered split, dataset
identity, the clean repository's Git tree identity, toolchain and runtime
environment. Reject staged, unstaged or non-ignored untracked changes rather
than fingerprinting an uncommitted worktree. Do not make directory locations or
timestamps stand in for content. Store the fingerprint and its input identities
in MLflow. The inventory and canonical form below give unchanged inputs a stable
identity, so material changes cannot silently reuse a prior run. The fingerprint
identifies a logical job, distinct from an MLflow attempt ID; it does not promise
identical numerical results.

Within the selected tracking store and experiment, an unchanged invocation with
a successful matching job checks its required artifacts and skips training. A
missing or invalid artifact is an error, not permission to retrain. With no
successful match, an incomplete, failed or interrupted matching job stops for
inspection rather than starting automatically. A new fingerprint starts a new
job; intentionally repeating identical inputs requires an explicit new-attempt
action. If several successful attempts share a fingerprint, select the one
with the greatest MLflow `end_time`, breaking ties by the lexicographically
greatest run ID. Never use `--force` or Task freshness to bypass recovery or the
source-level evaluation reservation and successful-result guard.

Verify storage with small real local checkpoint/MLflow lifecycles:
best versus latest selection, epoch-boundary state, failed and interrupted
retention, crash-safe replacement, byte-identical publication, incomplete
publication recovery, fingerprint changes and unchanged-job skipping, missing
artifacts, explicit repeated attempts, evaluation publication without repeated
inference, and explicit full-test retry after an incomplete evaluation. Tests use
synthetic inputs; no official test evaluation or full run is needed. Any new
boundary double or numerical replay criterion requires its own Plan approval.
Resume execution and its cross-attempt history follow the separate future
contract below.

The training interface is `moe-experiments train --tracking-dir PATH` with
optional `--new-attempt`; Task passes its `TRACKING_DIR` and optional
`NEW_ATTEMPT` variable. An in-repository `--tracking-dir` must be gitignored
(otherwise training rejects it before creating `mlflow.db` or `artifacts/`,
preventing the store from dirtying the clean-worktree check); external
directories are always allowed. `moe-experiments recover publish` remains the explicit
training-publication recovery command. `moe-experiments recover evaluation`
is the evaluation publication-recovery and explicit-retry command specified in
the final-evaluation contract.

#### Fingerprint inventory and canonical form (schema version 2)

The fingerprint is the lowercase SHA-256 hex digest of the canonical encoding
of one JSON object with exactly these keys:

| Key | Content |
| --- | --- |
| `schema_version` | Integer `2`. Any change to the inventory or canonical form increments it; digests of different versions never match. |
| `config` | Validated `ExperimentConfig` as `model_dump(mode="json")` without `name`, which is a label, not an input. Includes seed, model, data, optimization and runtime settings. |
| `split` | `split_seed`, `train_indices` and `val_indices` of the validated `DataSplit` in persisted order. File path, formatting and timestamps do not participate. |
| `dataset` | SHA-256 hex digest of the bytes of `cifar-100-python/train`, `test` and `meta` under the data root, keyed by those relative names. |
| `code` | Full Git tree object ID from `git rev-parse HEAD^{tree}` for the explicit repository. Before fingerprinting, require a clean worktree: `git -C <repository> status --porcelain --untracked-files=all` must return no output. Staged, unstaged or untracked non-ignored changes fail explicitly; Git errors propagate. The tree ID covers every tracked repository file, including source, tests, documentation and recipes. |
| `environment` | Flat JSON object with direct keys `python` (`platform.python_version()`), `python_implementation`, `system` and `machine` from `platform`; `jaxtyping`, `lightning`, `loguru`, `mlflow`, `pydantic`, `pyyaml`, `torch`, `torchmetrics`, `torchvision` and `typer` are direct keys mapped to their installed versions. |

Canonical encoding: UTF-8 JSON with object keys sorted at every depth,
separators `,` and `:` without whitespace, `ensure_ascii=False` and
`allow_nan=False`. Lists keep their order; booleans and integers are never
converted to floats; floats use Python's shortest round-trip representation,
because the validated configuration already normalizes numeric types. Dataset
files are hashed as raw bytes; the code input is the Git tree object ID.

These are not inputs: `config.name`, paths, timestamps, host names, Git commit
metadata and the dirty flag (still recorded as provenance; the worktree must be
clean), tracking store and experiment names (they scope matching), and MLflow
IDs. The tree includes all tracked files, so changes to tests, documentation or
recipe files change the fingerprint. Ignored files such as `__pycache__` are
not in the tree; non-ignored untracked files instead fail the clean-worktree
check.

Each training attempt stores the run tags `fingerprint` (the digest) and
`fingerprint_schema_version`, and the complete payload as the artifact
`fingerprint/inputs.json`, so a mismatch can be attributed to a specific input.
Matching compares the `fingerprint` tag within the selected experiment only;
run ID and name do not participate.

#### Run staging and recovery records

The staging workspace for a training attempt is
`<tracking directory>/staging/<run_id>/`, where the tracking directory is the
one holding `mlflow.db` and `artifacts/`. An evaluation attempt uses its own
evaluation run ID beneath the same `staging/` directory.
Run IDs must be a single path component: reject empty IDs, `.` and `..`, and
IDs containing `/` or `\`. Neither `staging/` nor the per-run workspace may be a
symlink. Check both paths before creating a checkpoint workspace.

| Path | Role |
| --- | --- |
| `fingerprint.json` | Full fingerprint payload and digest, written before training starts. |
| `checkpoints/best-<epoch>.ckpt`, `checkpoints/latest-<epoch>.ckpt` | Full checkpoints; `<epoch>` is the zero-padded zero-based epoch index. |
| `best.json`, `latest.json` | Recovery records, each naming its current checkpoint. Replacing a record commits that role; durable replacement of `latest.json` commits the recoverable epoch boundary, including its bound Best. |
| `completion.json` | Written once, after all configured epochs are committed and Best agrees with Latest's bound Best, before publication starts. Publication recovery requires it; it does not prove publication. |

Both recovery records are JSON with `schema_version` (`1`), `role` (`best` or
`latest`), `run_id`, `fingerprint`, `epoch` (the completed epoch's zero-based
index), `global_step` (completed optimizer updates), `val_accuracy`,
`checkpoint` (path relative to the staging directory), `checkpoint_sha256` and
`checkpoint_bytes`. Configuration, exact split and environment are identified
through `fingerprint` and `fingerprint.json`. A record's `run_id` identifies its
owning attempt, not necessarily the attempt that produced its checkpoint bytes;
inherited Best checkpoint origin is preserved separately as lineage metadata.

Before creating a staging workspace, the staging lifecycle recomputes the
SHA-256 digest of the entire fingerprint payload using the schema-v2 canonical
JSON encoding and rejects a mismatch with the supplied digest. This verifies
digest/payload consistency, not the payload's correspondence to material
experiment inputs.

Before committing recovery records, staging validates the effective
Trainer settings against the corresponding values in `fingerprint.json`'s
configuration: device, precision, logging cadence, epoch budget, train and
validation batch limits, gradient accumulation and clipping threshold. It also
requires the fixed norm-clipping policy, a single supported CPU, MPS or CUDA
device, per-epoch validation and an update-indexed scheduler boundary. Every
listed configuration field must be present and have its schema-valid type and
domain; only the train and validation batch limits may be null. A missing limit
is not equivalent to explicit null. A null batch limit maps to Lightning's
full-loader setting (`1.0`); an integer cap (including `1`) remains a batch
count and must not be treated as the float fraction `1.0`. Reject missing,
invalid or mismatched settings rather than storing a recovery record under a
fingerprint that does not identify the effective Trainer.

This is a partial consistency check, not full fingerprint verification. It does
not establish that the model, optimizer parameters, data module, persisted split,
dataset bytes, repository tree or runtime environment match the fingerprint.
The training entry point computes the fingerprint and constructs the model, data
module and Trainer from the same validated configuration; it establishes the
persisted split, dataset bytes, repository tree and runtime environment before
creating the attempt. The staging validator remains a defensive check of the
Trainer settings listed above, not a substitute for that input binding.

Only `latest.json` additionally contains `best`: a complete, immutable snapshot
of the Best recovery record applicable at Latest's boundary, including its
checkpoint path, digest, size, epoch, update and score. It is not a reference to
the mutable `best.json` file. The snapshot has role `best`, the same `run_id`
and `fingerprint` as Latest, and an epoch no later than Latest's epoch.

The latest full checkpoint's callback state preserves the ordered logical
validation-history prefix through its epoch, with `epoch`, `global_step` and
`val_accuracy` for each point, and the corresponding best-selection state.
Require one point per completed epoch, increasing epochs and update counts,
and agreement with Latest's epoch, update and score. Its earliest maximum must
match the bound Best record's epoch, update and score. The latest checkpoint's
digest protects this history alongside the model and recovery state. Future
resume reconstructs the cross-attempt prefix under the separate contract below;
metrics from work beyond a committed boundary remain historical, not eligible
selection points.

For each role, write the new checkpoint under its unique name and flush it to
disk; verify its digest; write the new record to a temporary file in the same
directory, flush it and atomically replace the old record. At an improving
epoch, commit Best first but retain its superseded checkpoint. Then write and
verify Latest with the updated history and best-selection state, and durably
replace `latest.json` with its exact Best snapshot. Without an improvement,
Latest binds the unchanged Best record. Only after Latest is durably committed
may superseded checkpoints no longer needed by the committed boundary be
removed; never remove a checkpoint named by Latest or its bound Best.

A crash before Latest commits leaves the previous Latest record, its full
checkpoint and its bound Best checkpoint valid. Recovery uses that bound Best
even if `best.json` is ahead; the ahead Best does not make its epoch committed
or eligible for the recovered trajectory. A checkpoint file named by neither
a committed role record nor Latest's embedded Best record is never evidence
of a committed point.

`completion.json` holds `schema_version`, `run_id`, `fingerprint`, the configured
epoch count, the selected best epoch and both checkpoint digests. Before writing
it, verify that every configured epoch is committed and `best.json` agrees with
Latest's bound Best snapshot. Completion uses those verified checkpoint
identities and does not establish successful publication.

#### Standalone training publication and recovery (S12.4 contract)

Training binds the material inputs and integrates this publication lifecycle.
Evaluation uses its own publication and recovery protocol. Training and
evaluation runs from the earlier artifact layout are neither migrated nor
supported by the current commands.

`DeferredPublicationMLFlowLogger(*, tracking_directory: Path,
run_id: str)` attaches to an existing training run in the directory's local
`mlflow.db`, logs synchronously, and disables native checkpoint upload. It
records `storage_protocol=staged-v1` and `publication_state=pending`. Lightning's
successful logger finalization does not terminate this run; fit failures remain
FAILED and fit interruptions KILLED.

`record_training_completion(*, trainer: Trainer, tracking_directory: Path,
run_id: str) -> None` is called sequentially only after `Trainer.fit` returns
successfully. It requires the finished fitting Trainer, the matching deferred
logger and staging callback, and the configured epoch and update budget. A shared
validator verifies staging before marker creation and again during unfinished-run
publication or recovery:

- Check record schemas, roles, run IDs and fingerprint, safe staging-relative
  checkpoint paths, checkpoint sizes and SHA-256 digests, and canonical
  fingerprint payload/digest consistency.
- Read the Latest checkpoint's callback state and require one ordered validation
  point per configured epoch, increasing updates, and agreement between its
  final point and Latest's epoch, update and score. Its selection must be the
  earliest maximum; its stored Best, Latest's embedded Best and `best.json`
  must agree. Check the Best and Latest checkpoint boundary fields and full
  checkpoint state against their records.
- For an existing completion marker, verify its identities against the validated
  records. For marker creation, check the live Trainer's completed epoch and
  update counts as well. Do not infer completion from a checkpoint alone.

The marker is durably created once before publication, without overwriting an
existing marker. Its exact fields are `schema_version=1`, `run_id`,
`fingerprint`, `epochs`, `best_epoch`, `best_checkpoint_sha256` and
`latest_checkpoint_sha256`. A crash after fit returns but before the marker is
committed leaves no automatic publication recovery, even when the last epoch
was committed. Retain staging for owner inspection. This proof assumes a
trusted local owner and sequential operation; it does not verify the actual
model, data, split, dataset, repository or environment against the fingerprint.

`publish_training(*, tracking_directory: Path, run_id: str) -> None` publishes
only a validated completed attempt. The caller must prevent concurrent writers.
`moe-experiments recover publish --tracking-dir PATH --run-id ID
--confirm-not-running` calls `recover_publish(*, tracking_directory: Path,
run_id: str, confirm_not_running: bool) -> None`. Confirmation is required for
every recovery; it records the owner's inspection, not a process-liveness
guarantee. Recovery never creates a completion marker, trains, resumes or
performs inference. Reject missing stores, invalid run IDs, evaluation or legacy
runs and unsupported artifact locations without creating a new store or run.

The required artifact paths, relative to the run's artifact root, are:

| Artifact path | Content |
| --- | --- |
| `config/resolved.json` | Previously logged complete resolved configuration. |
| `fingerprint/inputs.json` | Canonically encoded complete fingerprint payload. |
| `checkpoints/best-<epoch>.ckpt`, `checkpoints/latest-<epoch>.ckpt` | Original staged full checkpoint bytes, with their staged names. |
| `recovery/best.json`, `recovery/latest.json`, `recovery/completion.json` | Original staged records and completion marker. Their checkpoint paths are relative to the run artifact root. |
| `publication/manifest.json` | Schema-version-1 manifest with `run_id` and a `files` mapping from each other required artifact path to its `sha256` and byte count `bytes`. |

Before success, validate the previously logged configuration against the
fingerprint configuration except for its excluded `name`, and require the
`git_commit` and `git_dirty` provenance tags. Their presence is not proof of
material identity. Require one train and validation loss/accuracy record per
epoch and the per-layer/expert train and validation routing and conditional
auxiliary metric names required by the configured model. Validation-accuracy
records must agree with the checkpoint history. These checks do not impose new
numerical thresholds or establish metric correctness. LR remains logged at the
configured cadence without a fixed publication-time sample count.

Publish and reconcile individual files using the local MLflow artifact API.
For unfinished runs, read existing files, skip matching bytes, and replace
missing or mismatched files from validated staging. Read back the entire
required artifact set and verify sizes and digests before setting
`publication_state=verified`; record the fingerprint and schema-version tags
and the manifest digest as `publication_manifest_sha256`. The tag is not
successful completion: only after verification may the publisher set FINISHED,
then reread and confirm the status before cleanup.

For RUNNING, FAILED or KILLED runs, recovery requires an intact valid completion
marker and repeats validation and artifact verification, even if a verified tag
already exists. A FINISHED staged-v1 run is eligible only for read-only
verification of the published manifest, its tag digest and required artifacts,
followed by cleanup. Recovery verifies the full artifact set, checkpoints and
metric histories. Downstream consumers use the lightweight Best-only source
verification described above. It does not need an intact staging marker and
must never republish or overwrite artifacts. Missing or invalid protocol,
tag, manifest or artifacts is an error, not permission to repair a FINISHED
run. Cleanup may be
repeated when staging is partially or entirely absent.

An ordinary publication error is recorded as FAILED best-effort; a post-fit
KeyboardInterrupt is recorded as KILLED best-effort. Preserve an earlier FAILED
or KILLED status on a failed recovery. If a termination request may have
succeeded despite an error, reread status before any failure update; if status
cannot be established, leave it unchanged. Never downgrade a confirmed FINISHED
run. Surface the original error and retain staging before successful status;
cleanup failures after success can leave only part of staging. These checks and
local filesystem operations do not prove physical power-loss durability.

## Verification requirements

The [testing policy](testing_policy.md) owns test mechanics. Protect these behaviors,
not a prescribed test count, arrangement or coverage percentage:

- Model mathematics: attention layout/scaling, patch order, residual/norm
  placement, CLS classification and independent parameters.
- Routing: raw gates, top-k/ties, capacity/dropping, token order and separate
  task/auxiliary gradients, including overflow.
- Data: complete disjoint ordered partitions, image/label alignment,
  training-only augmentation and advancing/replayable loader sequences.
- Training: loss composition, actual update scheduling/accumulation tails,
  clipping, weighted metrics and independent stage/epoch reset.
- Learning: fixed balanced input-dependent multi-class data, substantial
  loss reduction and high accuracy within a justified bounded budget.
- Lifecycle: best-validation selection/reload, config/provenance,
  tracking failure/interrupt handling and preservation of existing outputs.
- Evaluation: saved config/selected weights, every example, once-only testing,
  publication recovery without inference and explicit retry only after an
  incomplete attempt.
- Recipes: shared settings, architecture and parameter-budget relationships.

Use synthetic/temporary inputs and real checkpoint/tracking integration.
Full-cardinality checks belong where cardinality is the requirement.
Distinguish tested/unexecuted behavior and backend limitations; instrumentation
does not establish production checks. Test changes and numerical criteria/
budgets need their own approved step.

### Synthetic learning smoke contract

- Fixed six RGB 4x4 images, two per class: only the target channel is nonzero,
  filled with intensity 0.5 or 1.0.
- Both models: patch 2, width 8, one block, two heads, three classes, zero
  dropout, CLS scale 0.02. Dense FFN width 16; MoE changes only the FFN to
  two width-16 experts, top-1, capacity factor 2.0 (no overflow).
- Seed 0, full six-example batches, exactly 40 updates. AdamW LR 0.03,
  decay 0, betas (0.9,0.999), epsilon 1e-8; zero warmup, min LR=base LR,
  smoothing 0, clipping 1.0, MoE-only auxiliary weight 0.01.
- Independently measure unsmoothed cross-entropy/accuracy with dropout off,
  reordering examples for final evaluation. Initial/final losses must be
  finite; final loss <=25% of initial, accuracy >=95% (all six correct).
  A constant predictor cannot exceed one-third accuracy.
- CPU required; selected MPS checks use the identical recipe, not an
  exact-replay guarantee. Report unexecuted backends. Do not weaken criteria
  or tune one variant separately; failures need investigation/approved revision.

### Existing compatibility allowances

- Existing localhost CIFAR archives, lazy FakeData dataset-constructor
  substitutes and tracking-initialization failure injection are permitted.
  New boundary substitutes require Plan approval.
- Separately approved owner-data loading smokes use a few train/validation
  batches and an explicit temporary split, never downloads/training/test images.
- Narrow reviewed filters may handle known Lightning missing-Trainer,
  low-worker/unused-GPU advisories, LeafSpec/SQLAlchemy noload deprecations
  and MPS determinism warnings, not freeze their occurrence/prose/filenames.
- MPS MoE exact replay remains the unexecuted exception described above;
  CPU, dense MPS and loader replay remain enforced.
- Six line-specific `# ty: ignore[missing-argument]` annotations cover
  verified wrapped-TorchMetrics false missing-self diagnostics; no other
  type rules are suppressed. Native JSON alias/typed target-shape constant
  retain runtime checking without exemptions.

No global/production suppression or dependency change is authorized.
Existing exceptions remain until separately reviewed; revisit upstream fixes.
Recipe conformance does not prove combined MoE/AutoAugment/smoothing training
was exercised; the optional additional family smoke was skipped.

## Future comparison and open decisions

These future requirements remain approved; their implementation status is
stated separately from the active contracts above.

### Future interrupted-training resume

This contract depends on the MLflow-owned storage and recovery lifecycle
implemented for training in S12.5. Resume itself is not implemented. It applies
to an interrupted or failed training attempt continuing toward its **original**
configured epoch and update budget.
It does not extend a successfully completed run, change its schedule, perform
fine-tuning or authorize model selection using test results. A failure after
training completed but before successful publication uses publication recovery,
not training resume.

Resume is an explicit action, provisionally exposed as `moe-experiments resume`
and `task resume RUN_ID=...`; repeated ordinary training commands do not resume
or retry implicitly. The source is an identified interrupted/failed training
attempt with a complete, verified epoch-boundary recovery point and compatible
best checkpoint and selection history. An apparently running attempt after a
crash must be inspected to establish that no process is still writing before
resume; concurrent or distributed resume is unsupported. Reject successful
training runs, evaluation runs, missing/corrupt recovery points and checkpoints
at or beyond the original completed budget. A failure before the first valid
recovery point cannot be resumed; starting fresh is a separate explicit action.

Before creating a new attempt or modifying retained files, validate the recovery
record, checkpoint integrity and original material-input fingerprint against the
resolved saved configuration, exact ordered split, dataset identity, the
schema-version-2 full-repository Git tree identity and clean-worktree
requirement, and toolchain/runtime environment. Paths may differ if the
validated inputs are identical. Reject mismatches and unsupported restoration
explicitly; no `--force`, current recipe override or silent fallback changes
the experiment.
The original persisted split remains an external required input. The resume
interface must identify the source run and provide the paths needed to verify
that data, tracking and repository inputs match; exact options are decided before
implementation.

Create a new MLflow training attempt linked to its immediate predecessor and
logical job. Preserve the predecessor's status, metrics, artifacts and retained
staging; never erase failed work or turn the predecessor into a successful run.
Use a separate new staging workspace, with the verified recovery state and
best-selection history established from the predecessor's committed Latest and
its bound Best, not an ahead `best.json`. Copy that selected Best checkpoint
without changing its bytes into the new workspace and create an attempt-local
Best recovery record. Only its owning `run_id` and staging-relative checkpoint
path change; preserve the selected epoch, update, score, fingerprint, digest and
size. New Latest records bind this attempt-local Best record, so both records
belong to the new attempt even when its selected checkpoint originated earlier.

Preserve the predecessor run ID and complete source Best recovery record as
immutable lineage metadata; do not rewrite the copied checkpoint's original
provenance or modify the predecessor's records. Retain earlier attempt lineage
across multiple interruptions. Exact lineage serialization is decided before
resume implementation. A new failure retains the new staging indefinitely; a
successful attempt follows the storage contract's verified publication and
cleanup rules. The owner alone decides whether to discard each incomplete
attempt's retained staging.

Restore the full epoch-boundary state: model parameters and buffers, optimizer,
learning-rate scheduler, progress and callback state, and soft-routing
allocation/temperature state when applicable. Restore all saved random and
loader/augmentation state required for the next epoch, including independent
loader generators. The next update, original total-step budget, learning-rate
and soft-temperature schedules must continue from that checkpoint; do not
substitute reseeding for restored random state or recompute a different schedule
as if training had just begun. Redo work after the committed boundary; do not
claim mid-epoch resume.

Reconstruct one authoritative logical validation history across the committed
prefix of each attempt and the new continuation. Exclude metrics written after
a recovery boundary if that work is redone; preserve those original metrics as
historical records rather than deleting them. Select the maximum validation
accuracy across the full history, retaining the earliest epoch on ties. A best
checkpoint from an earlier attempt remains eligible and must be published under
the successful continuation if it wins. Successful publication includes both
best and latest full checkpoints, the source/checkpoint identities and enough
lineage/history evidence to validate the selection without relying on failed
staging that the owner might later discard. Do not mark the continuation
successful unless its original budget and complete selection history are
verified. Final evaluation uses the successful continuation's selected best
weights and the evaluation reservation/retry rules above.

Same-stack replay must be verified for supported deterministic configurations:
compare uninterrupted training with an interrupted epoch-boundary continuation,
including next-epoch sample/augmentation sequences, optimizer/schedule progress,
model state, validation selection and tracked history. Restore random state even
when exact numerical replay is unavailable. Existing backend limits remain:
MPS MoE indexing is nondeterministic, so do not claim exact MoE replay there or
silently fall back to another device. Record the actual device/toolchain and
clearly distinguish verified configurations from unsupported ones. Numerical
comparison criteria and the exact implementation/test boundaries require their
own approved Plan before implementation.

Use small real synthetic training, checkpoints and local MLflow integration to
verify restoration, source preservation, multi-attempt lineage, earlier-best and
tie selection, discarded post-boundary metrics, fingerprint mismatches,
corrupt/missing checkpoints and failed resumed attempts. Also verify the
successful continuation remains evaluable after retained failed staging is
explicitly discarded. Do not download data, run full training or repeatedly
evaluate official test data as verification.

### Deferred alignment work

The reference's attention scaling, second FFN GELU and token initialization
remain deferred to separately approved one-factor ablations.
No additional S8.7 smoke verification or S8.8 launch/reporting update is planned;
existing launch instructions apply with AA recipes and distinct MLflow runs.
Report protocol, capacity and budget differences; do not attribute improvement
to an individual change without a controlled comparison.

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

### Future class-conditioned routing analysis

This contract defines a future descriptive analysis for discrete top-k MoE at
any valid configured K, including top-1 and top-2. Dense models and SoftMoE are
outside the initial scope. Compare true-class routing usage with overall usage
in the same model, layer and counting view. An association on the test set does
not establish what an expert learned or whether it improves accuracy.

#### Analysis questions

- **Class specialization:** Do images of the same true class favor particular
  experts relative to overall usage?
- **CLS versus patches:** Does the pattern appear for CLS, patches, or both?
  Do those views favor the same experts?
- **Within-image patch usage:** Do images of a class tend to share a dominant
  patch expert? Use the per-image expert counts and shares to show how clear
  the winner is and whether classes with the same winner differ in runner-up
  experts or full usage distributions.
- **Across layers:** Do images of a class share sequences of dominant patch
  experts? Follow the same image across layers; these are image-level paths
  through patch-usage ranks, not individual patch trajectories.
- **Secondary choices:** Does counting all choices reveal class patterns missed
  by the first choice? For discrete top-2, compare frequencies of unordered
  expert pairs requested for the same patch with overall pair frequencies in
  the same layer and counting view.
- **Capacity filtering:** Compare requested with executed assignments. In the
  executed first-choice view, a retained second choice does not replace a
  rejected first choice. An executed top-2 pair requires both assignments to
  have run. Label denominators and show when no assignment ran.

Use the verified artifact from [routing capture](#routing-capture) and the
[offline routing summaries](#offline-routing-summaries). Plotting tooling,
output formats and CLI/Task wiring remain decisions for S13.4.

### Future optimizer support

Further optimizers need typed recipes and a
name-discriminated union, not dictionaries/registries; Muon may need a hybrid
recipe with explicit parameter selection rather than a new name alone.

### Comparison runs and measurements

- Keep the shared baseline optimizer, schedule and budget, with fixed
  `aux_loss_weight=0.01` for top-k MoE variants and explicit zero for soft
  variants without a defined balancing loss. Disclose this objective difference;
  it is not a routing-only ablation. Exploration may use one seed;
  final comparisons use seeds 1, 2, 3 and report test-accuracy mean/std.
- Launch the original/discrete families and the three soft AA variants as
  described in the [launch guide](../README.md#launching-all-six-comparison-variants)
  and [soft recipe guide](../README.md#softmoe-comparison-variants).
  Tracked recipes provide seed 1. Prepare standalone seed-2/seed-3 copies manually,
  changing only the top-level run seed and optionally descriptive name; preserve
  split seed 42 and other settings. Any owner-selected device change applies
  consistently to all recipes before launching. No CLI seed/device overrides,
  automatic recipe discovery, recipe generator or multi-run scheduler.
  Supply each recipe explicitly, sharing prepared data, persisted split and the
  tracking store. Evaluate each training run by ID using its MLflow artifacts.
  Preserve experiment recipes.
- Select each run's best-validation checkpoint and evaluate it once on the
  official test set; ordinary training never invokes this.
  Preserve resolved config, git provenance, classification and per-layer routing
  metrics according to the current tracking contract.
- Record total/active parameters, experts/top-k, FFN sizes, FLOPs per token/sample,
  training/inference compute, training throughput and device memory. Track load
  imbalance and routing stability across epochs with train/validation loss and
  final test accuracy. Launch instructions do not automate aggregation or these
  additional measurements.
