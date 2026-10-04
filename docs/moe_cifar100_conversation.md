# Conversation Export — Mixture-of-Experts (MoE) Experimentation

Historical background only. The approved requirements and open decisions are
in [experiment_spec.md](experiment_spec.md), which supersedes this conversation.
The export is preserved as written, including conflicting dataset counts,
matched-MoE compute claims, and gating/sanity-test requirements.

## User

I want to experiment with Mixture-of-Experts architectures (say compare the performance of dense architectures with very similar architectures but designed as MoE). I do not have industrial grade GPU access, so I would need to train the models with some smaller datasets. I was thinking about some vision problems first and then maybe text. Are there any typical settings in papers concerning these type of architectures? Typical datasets/benchmarks used? What would be a good starting point (say to replicate)?

## Assistant

A good way to make this tractable is to reproduce the *experimental shape* of MoE papers rather than their scale: keep the backbone and training recipe nearly fixed, swap only the FFN for experts, and match either active FLOPs or parameter count.

### 1. What the canonical vision MoE setup looks like

The standard modern formulation is essentially:

```text
Transformer block

x
│
├── self-attention
│
└── FFN / MLP
      │
      ├── Dense: one FFN
      │
      └── MoE:
            router(x)
              │
              ├── expert 1 FFN
              ├── expert 2 FFN
              ├── ...
              └── expert N FFN
```

The important point is that **the MoE usually replaces the FFN, not the attention layer**.

For sparse MoE:

\[
y = \sum_{i\in TopK(x)} p_i(x) E_i(x)
\]

where the router produces probabilities \(p_i(x)\), and only \(K\) experts are actually evaluated.

This is the basic pattern behind V-MoE and many later Transformer MoEs. V-MoE is explicitly a sparse version of ViT, and reports experiments on ImageNet at many scales.

A useful practical distinction is:

| Variant | Routing | Experts used per token |
|---|---|---:|
| Dense FFN | none | 1 |
| Sparse MoE | top-k router | usually 1 or 2 |
| Soft MoE | continuous routing | effectively all experts |
| Expert-choice MoE | experts choose tokens | variable |

For a first experiment I would **not start with Soft MoE**. Top-1/top-2 sparse MoE gets you into the interesting routing/capacity/load-balancing issues much more directly.

### 2. What papers typically compare

There are really three different experimental questions in the literature.

#### A. Same compute, more parameters

This is the classic MoE motivation.

For example:

```text
Dense ViT:
12 layers
MLP hidden dimension = 4d

MoE ViT:
12 layers
8 experts
each expert MLP hidden dimension = 4d
top-1 routing
```

The MoE has roughly 8× as many FFN parameters, but each token only evaluates one expert.

So:

```text
                  parameters        active compute
Dense                 1×                 1×
MoE, 8 experts        ~8×                 ~1×
```

This is the most interesting regime if your question is:

> Can conditional computation give better accuracy for approximately the same FLOPs?

That's the fundamental V-MoE/Switch-style experiment.

#### B. Same parameter count, different architecture

You can instead construct:

```text
Dense:
hidden dimension = H

MoE:
N experts
each expert hidden dimension ≈ H/N
```

Now the total parameter count is roughly comparable.

This answers a different question:

> Is specialization/routing itself useful, independent of simply giving the model more capacity?

This is an extremely useful experiment for your project because otherwise the MoE can trivially win simply by having 8× more parameters.

#### C. Dense → MoE upcycling

This has become a particularly interesting paradigm.

Train:

```text
Dense ViT
    ↓
convert FFN into N experts
    ↓
initialize experts from dense FFN
    ↓
continue training
```

rather than randomly initializing the MoE.

This is called **Sparse Upcycling**, and the paper demonstrates it for both language models and Vision Transformers. They report better performance than training the sparse model from scratch for the same additional compute, while reusing the dense model's training cost.

For someone with limited compute, this is potentially **the most interesting experiment of the whole project**.

### 3. The vision benchmarks used in the literature

#### Big / canonical

**ImageNet-1K**

This is the main benchmark for vision MoE.

Typical setup:

```text
224 × 224
1000 classes
ViT/DeiT-like architecture
```

This is not absurdly large by current standards, but training a serious ViT-MoE from scratch is still considerably more expensive than CIFAR.

#### Medium / very useful for experimentation

**CIFAR-100**

100 classes, 50k training images.

This is probably my first choice for your experiments.

It is large enough that:

* routing isn't completely trivial,
* a small Transformer can learn meaningful representations,
* differences between architectures are measurable,
* dozens of experiments are feasible.

Recent work studying when sparse MoE helps in vision explicitly evaluates **CIFAR-10, CIFAR-100, Tiny-ImageNet and ImageNet-1K** under tightly controlled comparisons.

#### Small

**CIFAR-10**

Excellent for debugging.

I would use it for:

* validating router implementation,
* checking expert load balancing,
* visualization,
* ablations.

But I would not use CIFAR-10 as the main scientific result because the models can become too easy and architectural differences disappear.

#### Intermediate

**Tiny-ImageNet**

A very good bridge between CIFAR-100 and ImageNet.

It has enough visual diversity to make the routing problem more interesting without the computational burden of full ImageNet.

### 4. What I would actually build

I'd start with a **tiny ViT** rather than a CNN.

Something like:

```text
Input:                  32 × 32
Patch size:             4
Tokens:                 64 + CLS

Transformer layers:     6
Embedding dim:          192
Attention heads:        3
FFN dim:                768
```

Then define three models.

#### Model A — Dense

```text
6 Transformer blocks
every block:
    attention
    dense FFN(192 → 768 → 192)
```

#### Model B — sparse MoE

```text
6 Transformer blocks
every block:
    attention
    MoE FFN:
        4 experts
        each 192 → 768 → 192
        top-1 routing
```

#### Model C — parameter-matched MoE

```text
6 Transformer blocks
every block:
    attention
    MoE FFN:
        4 experts
        each 192 → 192 → 192
        top-1 routing
```

The resulting comparisons become very interesting:

```text
                  total params      active params       FLOPs
Dense                  ~1×               ~1×              ~1×
MoE-large              ~4×               ~1×              ~1×
MoE-equal              ~1×               ~1×              ~1×
```

Then you can ask:

1. Does extra conditional capacity help?
2. Does routing help when total capacity is fixed?
3. Does top-2 beat top-1?
4. Does increasing the number of experts help?
5. Do experts actually specialize?
6. What happens when capacity is constrained?
7. What happens when the router collapses?

### 5. The router is where most of the interesting experimentation lives

A typical router is simply:

\[
g(x)=softmax(W_r x)
\]

Then:

```python
scores = router(x)
indices = scores.topk(k)
```

For example, 4 experts and top-1:

```text
             token
               │
          router softmax
               │
        ┌──────┼──────┐
        │      │      │
       .1     .7     .15   .05
               │
               ▼
            Expert 2
```

But that immediately raises a problem.

Suppose the router learns:

```text
Expert 1 → 90% of tokens
Expert 2 →  5%
Expert 3 →  3%
Expert 4 →  2%
```

Then you've basically constructed a dense model plus three nearly useless experts.

Consequently, **load balancing is central to essentially every serious MoE experiment**.

Switch Transformer, V-MoE and related models introduce auxiliary objectives / capacity mechanisms to prevent this behaviour.

I would explicitly log:

```text
expert_fraction
expert_probability
expert_tokens
expert_overflow
router_entropy
tokens_dropped
```

per layer and per epoch.

### 6. Capacity factor is another experiment worth doing

Sparse MoEs usually don't allow an unlimited number of tokens to enter an expert.

For example:

\[
capacity =
\frac{tokens \times capacity\_factor}{N_{experts}}
\]

Say you have:

```text
batch = 128
sequence = 65
experts = 4
capacity_factor = 1.25
```

Then each expert can receive roughly:

\[
\frac{128\cdot65}{4}\times1.25 \approx 2600
\]

tokens.

Tokens beyond capacity can be dropped or handled through alternative mechanisms.

This gives you a useful small experiment:

```text
capacity factor
0.5   0.75   1.0   1.25   1.5
```

and measure:

```text
accuracy
FLOPs
training time
dropped tokens
expert imbalance
```

### 7. A very good progression of experiments

#### Phase 1 — Make the architecture work

**CIFAR-10**

Dense:

```text
ViT-Tiny
```

MoE:

```text
same ViT
FFN → 4-expert top-1 MoE
```

Verify:

* same training curve initially
* router learns
* expert usage isn't pathological
* inference works

Don't worry about squeezing out the last 0.2%.

#### Phase 2 — Proper experiment

**CIFAR-100**

Run:

```text
Dense
MoE-2
MoE-4
MoE-8
```

and:

```text
top-1
top-2
```

Keep:

```text
same depth
same hidden dimension
same attention
same optimizer
same dataset
same augmentation
same training steps
```

Then produce curves such as:

```text
accuracy vs active FLOPs
accuracy vs total parameters
accuracy vs training compute
```

#### Phase 3 — Tiny-ImageNet

Now use a more realistic visual scale and test whether the conclusions survive.

#### Phase 4 — ImageNet-1K subset/full ImageNet

At this point you could move towards the literature.

### 8. One particularly good replication target: V-MoE

Of the classic papers, **V-MoE is probably the one I'd start from**.

The architecture is conceptually clean:

```text
ViT
 ↓
some blocks have MoE FFN
 ↓
sparse router
 ↓
top-k experts
```

You don't need to reproduce their giant models.

Instead, make:

```text
ViT-Tiny
8 blocks
MoE in blocks 1,3,5,7
4 or 8 experts
top-1
```

and reproduce the *experimental relationship*, rather than their absolute numbers.

### 9. A second very interesting replication target: Soft MoE

Soft MoE is conceptually very different.

Instead of:

```text
token → select experts
```

it effectively performs continuous token/expert mixing.

This avoids some of the ugly discrete routing/capacity problems of sparse MoE.

I would make this **experiment #2**, rather than your first implementation.

### 10. Sparse upcycling is probably the most interesting experiment for your hardware constraints

Train:

```text
Dense ViT
    ↓
save checkpoint
    ↓
convert FFN → 4 experts
    ↓
copy dense FFN weights into experts
    ↓
continue training
```

Compare:

```text
Dense continued training

vs

MoE from random initialization

vs

MoE from dense checkpoint
```

The Sparse Upcycling paper specifically argues that this can significantly reduce the cost of obtaining a strong MoE and demonstrates it for both ViT and T5.

For you, this could be a very nice research project because you can actually afford the experiment.

### 11. What about text?

I would do text **after** vision.

The basic Transformer architecture is almost identical:

```text
Transformer

attention
   +
FFN
```

becomes:

```text
attention
   +
MoE FFN
```

Switch Transformer is probably the best conceptual starting point. It uses **top-1 routing**, which makes the architecture considerably simpler than top-2 MoEs.

For something you can actually train yourself, I'd avoid trying to recreate an LLM benchmark.

Use something like:

```text
WikiText-103
```

or a smaller corpus and train a tiny decoder-only Transformer:

```text
6 layers
d_model = 256–512
8 attention heads
vocab ~30k
```

Then compare:

```text
Dense FFN
MoE-4 top-1
MoE-4 top-2
MoE-8 top-1
```

with next-token perplexity.

### 12. A subtle point: don't use "same parameter count" as your only comparison

Suppose:

```text
Dense = 20M parameters

MoE = 80M parameters
```

and each token only touches 20M of them.

If the MoE gets lower perplexity, what have you learned?

Not necessarily that MoE is better.

You may simply have discovered:

> Increasing model capacity while keeping inference compute approximately constant improves performance.

That *is* the point of MoE, but you should separate:

#### Capacity experiment

```text
active FLOPs ≈ constant
total parameters ↑
```

from:

#### Architecture experiment

```text
total parameters ≈ constant
active FLOPs ≈ constant
routing changes
```

I would report both.

### 13. What I'd measure beyond accuracy

For every experiment record:

#### Model

```text
total parameters
active parameters/token
number of experts
experts per token
MoE layers
FFN size
```

#### Compute

```text
FLOPs/token
FLOPs/sample
training FLOPs
inference FLOPs
```

#### Router behaviour

```text
expert utilization
routing entropy
load imbalance
fraction dropped
fraction overflow
routing stability across epochs
```

#### Performance

```text
train loss
validation loss
accuracy / perplexity
training throughput
GPU memory
```

### 14. Recommended project

Given the hardware constraint:

```text
                 CIFAR-100
                     │
             ┌───────┴────────┐
             │                │
           Dense             MoE
             │                │
        ViT-Tiny         4 experts
                         top-1 / top-2
             │                │
             └───────┬────────┘
                     │
               matched experiments
                     │
             Tiny-ImageNet
                     │
                     ▼
              ImageNet-1K
```

Experiment matrix:

| Experiment | Experts | Routing | Params | Purpose |
|---|---:|---|---|---|
| Dense | 1 | — | baseline | baseline |
| MoE-2 | 2 | top-1 | ↑ | capacity scaling |
| MoE-4 | 4 | top-1 | ↑ | capacity scaling |
| MoE-8 | 8 | top-1 | ↑ | capacity scaling |
| MoE-4 matched | 4 | top-1 | ≈ dense | specialization |
| MoE-4 upcycled | 4 | top-1 | ↑ | sparse upcycling |

Then repeat the most interesting 2–3 conditions on Tiny-ImageNet.

That would give you a respectable MoE experimental framework without requiring industrial compute.

---

## User

Give me a specific CIFAR-100 experiment specification

## Assistant

I would make the first experiment deliberately small and tightly controlled. The goal is not to get state-of-the-art CIFAR-100 accuracy; it is to get a clean answer to:

> **At approximately the same active compute, does replacing a ViT FFN with a sparse MoE improve scaling, and what is the effect of number of experts and routing?**

### 1. Experimental setup

Use **CIFAR-100**, standard 50k train / 10k test split.

Resize images from 32×32 to **128×128** rather than using 32×32 directly. This gives the ViT enough tokens for routing to be meaningful while remaining cheap.

```text
Dataset
  CIFAR-100
  train: 50,000
  validation: 5,000
  test: 5,000

Image:
  128 × 128
  3 channels

Patch:
  8 × 8

Number of patches:
  16 × 16 = 256

+ CLS token:
  sequence length = 257
```

Create the validation split once using a fixed seed, e.g. 5,000 examples from the training set, and leave the official test set untouched.

### 2. Base ViT

Use the same attention stack for every model.

```text
d_model             = 256
layers              = 8
attention heads     = 8
head dimension      = 32
FFN dimension       = 1024
dropout             = 0.0
attention dropout   = 0.0
activation          = GELU
LayerNorm           = pre-norm
```

Architecture:

```text
image
  ↓
8×8 patch embedding
  ↓
256 patch tokens + CLS
  ↓
┌──────────────────────────────┐
│ Transformer block × 8        │
│                              │
│  LN → MHSA → residual        │
│  LN → FFN  → residual        │
└──────────────────────────────┘
  ↓
LN
  ↓
CLS
  ↓
Linear(256 → 100)
```

Use learnable positional embeddings initially.

### 3. Dense baseline

The dense FFN is:

\[
FFN(x) = W_2\, GELU(W_1x)
\]

with:

```text
256 → 1024 → 256
```

Ignoring biases, one FFN has:

\[
2(256)(1024)=524,288
\]

parameters.

Across 8 blocks:

\[
4.19M
\]

FFN parameters.

The complete model should be roughly **5–6M parameters**, depending on exact embedding/normalization details.

This is the baseline.

### 4. First MoE model

Replace the FFN in **every Transformer block** with an MoE.

Start with:

```text
experts             = 4
experts selected    = top-1
expert FFN          = 256 → 1024 → 256
router              = Linear(256 → 4)
```

For token \(x\):

\[
p = softmax(W_r x)
\]

and:

\[
e = \arg\max_i p_i
\]

then:

\[
y=p_e E_e(x)
\]

using top-1 routing.

Don't put the router after LayerNorm or before it arbitrarily. Use the standard pre-norm block:

\[
x' = x + Attention(LN(x))
\]

\[
y = x' + MoE(LN(x'))
\]

### 5. Capacity

Use a capacity factor of:

```text
capacity_factor = 1.25
```

For \(T\) tokens and \(E\) experts:

\[
C =
\left\lceil
\frac{T}{E} \cdot 1.25
\right\rceil
\]

where \(T\) is the number of tokens in the routing batch.

With:

```text
batch = 128
tokens/image = 257
```

you have:

\[
T = 128\times257=32,896
\]

Thus for 4 experts:

\[
C \approx \frac{32896}{4}\times1.25
\approx 10,280
\]

tokens/expert.

Because you're on one GPU, don't attempt elaborate distributed dispatch. A simple gather/scatter implementation is perfectly adequate.

### 6. Load-balancing loss

For a batch, define:

\[
f_i =
\frac{\text{number of tokens routed to expert }i}{T}
\]

and:

\[
P_i =
\frac{1}{T}
\sum_x p_i(x)
\]

A standard auxiliary loss is proportional to:

\[
L_{balance}
=
E\sum_i f_i P_i
\]

where \(E\) is the number of experts.

For 4 experts, perfect balance gives approximately:

\[
f_i=P_i=0.25
\]

and therefore:

\[
L_{balance}\approx1
\]

Use:

```text
aux_loss_weight = 0.01
```

to start.

Your total loss is:

\[
L = L_{CE} + 0.01 L_{balance}
\]

Do not tune the auxiliary coefficient independently for the first experiment. Keep it fixed across all MoE models.

### 7. Optimizer

Use AdamW:

```text
optimizer        = AdamW
learning rate    = 3e-4
weight decay     = 0.05
betas            = (0.9, 0.999)
eps              = 1e-8
gradient clip    = 1.0
```

Use a **10-epoch linear warmup**, followed by cosine decay.

```text
total epochs = 200
warmup       = 10
```

So:

```text
epochs 0–10      linear LR warmup
epochs 10–200    cosine decay → ~1e-6
```

Use the same number of optimization steps, not simply "train each model until it looks converged."

### 8. Batch size

Start with:

```text
batch size = 128
```

If the GPU handles it comfortably, use 256.

Keep the **effective batch size identical** across dense and MoE experiments.

If memory is insufficient:

```text
physical batch = 32
gradient accumulation = 4
effective batch = 128
```

### 9. Data augmentation

Start simple:

```text
RandomCrop(32, padding=4)
RandomHorizontalFlip()
Resize(128, 128)
Normalize
```

Then introduce stronger augmentation later. Don't use Mixup/CutMix initially, because they introduce another potential variable.

### 10. Model variants

#### Experiment A — Dense baseline

```text
Dense FFN
4.19M FFN parameters
```

#### Experiment B — MoE-2

```text
experts          = 2
top_k            = 1
expert FFN       = 256 → 1024 → 256
```

#### Experiment C — MoE-4

```text
experts          = 4
top_k            = 1
expert FFN       = 256 → 1024 → 256
```

#### Experiment D — MoE-8

```text
experts          = 8
top_k            = 1
expert FFN       = 256 → 1024 → 256
```

These give the capacity scaling experiment.

### 11. Parameter-matched MoE

For 4 experts:

```text
Dense:
    256 → 1024 → 256

MoE-4:
    256 → 256 → 256
    ×4 experts
```

Each expert has:

\[
2(256)(256)=131,072
\]

parameters.

Four experts therefore have:

\[
524,288
\]

which is approximately identical to the dense FFN's:

\[
524,288
\]

parameters.

So:

```text
Dense:
    one 1,024-wide FFN

MoE-4 matched:
    four 256-wide FFNs
```

Both have essentially the same parameter count and roughly the same active compute.

This asks:

> Does having multiple specialized pathways help even when total FFN capacity is unchanged?

### 12. Top-2 routing

Once top-1 works:

```text
MoE-4:
    top_k = 2
```

Now:

\[
y = p_1 E_1(x)+p_2E_2(x)
\]

This approximately doubles active expert compute.

Therefore compare top-2 using **accuracy vs active FLOPs**, not as though it were computationally equivalent to top-1.

### 13. Exact experiment table

| Model | Experts | Top-k | Expert dim | Total FFN params | Active FFN params |
|---|---:|---:|---:|---:|---:|
| Dense | 1 | — | 1024 | 1× | 1× |
| MoE-2 | 2 | 1 | 1024 | 2× | 1× |
| MoE-4 | 4 | 1 | 1024 | 4× | 1× |
| MoE-8 | 8 | 1 | 1024 | 8× | 1× |
| MoE-4-Matched | 4 | 1 | 256 | 1× | 1× |
| MoE-4-Top2 | 4 | 2 | 1024 | 4× | 2× |

### 14. Metrics

For every experiment record:

#### Model

```text
total parameters
active parameters/token
number of experts
experts per token
MoE layers
FFN size
```

#### Compute

```text
FLOPs/token
FLOPs/sample
training FLOPs
inference FLOPs
```

#### Router

```text
expert utilization
routing entropy
load imbalance
fraction dropped
fraction overflow
routing stability across epochs
```

#### Performance

```text
train loss
validation loss
test accuracy
training throughput
GPU memory
```

For each MoE layer, log:

```python
{
    "expert_fraction": [...],
    "mean_router_prob": [...],
    "router_entropy": ...,
    "tokens_dropped": ...,
    "capacity_overflow": ...,
    "aux_loss": ...,
}
```

### 15. Reproducibility

Use:

```text
seed = 1
seed = 2
seed = 3
```

for final configurations.

Exploration can use a single seed; use three seeds for final comparisons.

Report:

\[
mean \pm std
\]

of test accuracy.

### 16. Evaluation protocol

Use:

```text
50,000 training images
    ↓
45,000 train
5,000 validation

10,000 official test
```

Choose the checkpoint with the best validation accuracy.

Then evaluate once on the official test set.

### 17. Recommended implementation structure

```text
src/
    models/
        vit.py
        transformer_block.py
        attention.py
        ffn.py
        moe.py
        router.py

    data/
        cifar100.py

    training/
        trainer.py
        losses.py
        scheduler.py

    metrics/
        classification.py
        moe_metrics.py

    experiments/
        dense.yaml
        moe2.yaml
        moe4.yaml
        moe8.yaml
        moe4_matched.yaml
        moe4_top2.yaml
```

Keep the Transformer block shared:

```python
class TransformerBlock(nn.Module):
    def forward(self, x):
        x = x + self.attn(self.norm1(x))
        x = x + self.ffn(self.norm2(x))
        return x
```

where `self.ffn` is either `DenseFFN` or `MoEFFN`.

### 18. Sanity checks

Before serious training:

#### Identical-expert test

Set all MoE experts equal to the dense FFN:

```text
E1 = E2 = E3 = E4 = DenseFFN
```

For top-1 routing, the MoE output should be equivalent to the dense FFN when all expert weights are identical.

#### Gradient test

Verify:

* selected experts receive gradients;
* unselected experts don't;
* router receives gradients;
* token ordering is preserved through dispatch/scatter.

### 19. First actual run

If implementing only one experiment initially:

```text
Dataset:
    CIFAR-100

Image:
    128×128

ViT:
    8 layers
    d_model=256
    heads=8
    FFN=1024
    patch=8

Training:
    AdamW
    lr=3e-4
    wd=0.05
    batch=128
    200 epochs
    10 epoch warmup
    cosine decay
    grad clip=1.0

Baseline:
    dense FFN

MoE:
    4 experts
    top-1
    capacity factor=1.25
    auxiliary loss=0.01

Seeds:
    1 initially
    3 for final comparison
```

Then run:

```text
Dense
MoE-4
MoE-4-Matched
MoE-4-Top2
```

This gives you a coherent progression:

**dense baseline → more conditional capacity → specialization at fixed capacity → more active computation via top-2 routing.**
