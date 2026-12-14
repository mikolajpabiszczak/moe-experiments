# Implementation plan

Ordered list of implementation steps. Every step follows the step protocol in
[agent workflow](agent_workflow.md#step-protocol): Plan gate → separately committed implementation
stages → Verify → Review gate → finalize and push. One step = one concept,
recorded in separate stage commits; an implementation phase may contain several
steps on one branch and in one user-managed MR.

Status: `[ ]` not yet complete · `[x]` done (marked only after verification
passes and the user approves the review, then committed as completion bookkeeping).
Steps labelled skipped or deferred remain unchecked; neither status means done.

Open decisions are listed under the step where they will be raised at the Plan
gate. They are not decided in advance. Requirements and approved decisions
belong in [experiment_spec.md](experiment_spec.md); this plan schedules work.
Unnumbered maintenance follows the same gates without changing these statuses.

Completed-step descriptions record historical behavior, approvals and evidence,
not current contracts or testing requirements. Follow the current
[testing policy](testing_policy.md) and
[verification requirements](experiment_spec.md#verification-requirements).
The policy revision does not authorize test cleanup outside a separately
approved maintenance step.

## Phase 0: Setup

- [x] **S0.1** `AGENTS.md`, this plan and `OBSERVATIONS.md`.
- [x] **S0.2** Switch to Python 3.14: `.python-version` and `requires-python`.
  - torchvision declares `!=3.14.1`; uv provides 3.14.6.
- [x] **S0.3** Dev dependencies: `uv add --dev ruff ty pytest`. (pre-commit and
  commitizen are not project dependencies; they run via `uvx`.) Also
  commitizen: `[tool.commitizen]` (Conventional Commits, `cz bump` with the
  `uv` version provider and changelog) and a `commit-msg` hook in
  `.pre-commit-config.yaml`.
- [x] **S0.4** Runtime dependencies: `torch`, `torchvision`; check import and
  available devices.
  - Open: torch build and device support on macOS (CPU / MPS).
- [x] **S0.5** Runtime dependencies: `lightning`, `mlflow`, `pydantic`,
  `pyyaml`, `typer`, `loguru`.
- [x] **S0.6** `[tool.ruff]` configuration; `ruff check` and
  `ruff format --check` pass. Disable F722 (jaxtyping shape strings). Align the
  ruff version in `.pre-commit-config.yaml` with the locked version.
- [x] **S0.7** `[tool.ty]` configuration; `ty check` passes.
- [x] **S0.8** `[tool.pytest]` configuration, `tests/` with a first test,
  `--device=cpu|mps|cuda` option (default `cpu`) exposed as a `device` fixture
  in `tests/conftest.py`; `uvx pre-commit run --all-files` passes.
- [x] **S0.9** jaxtyping (runtime) and beartype (dev); enable shape checks in
  tests via `--jaxtyping-packages=moe_experiments,beartype.beartype`; confirm
  ty understands jaxtyping annotations.
- [x] **S0.10** README section listing the developer tools (uv, pre-commit,
  commitizen) with links to their documentation, and the one-time
  `uvx pre-commit install`.

## Phase 1: Configuration

- [x] **S1.1** Pydantic `ModelConfig` and `MoEConfig`.
  - Approved: described, strictly validated fields; optional nested MoE
    config with explicit `expert_hidden_dim` (192 for `moe4_matched`, revised
    at S2.5).
- [x] **S1.2** Pydantic `DataConfig` and `OptimConfig`.
  - Approved: described, strictly validated fields; nested `AdamWConfig`
    and training controls grouped under `config/optimization/`.
- [x] **S1.3** `ExperimentConfig` composing the above, YAML loader, `dense.yaml`,
  round-trip test.
  - Approved: recipes in top-level `configs/`; tests use self-contained
    temporary YAML fixtures, never user-editable experiment recipes.

## Phase 2: Dense ViT

- [x] **S2.1** Multi-head self-attention. Its tests include a wrongly shaped
  input that must raise, which proves the jaxtyping/beartype hook (S0.9) is
  active on real code.
- [x] **S2.2** Dense FFN (Linear → GELU → Linear).
- [x] **S2.3** Pre-norm `TransformerBlock` with a swappable FFN slot.
- [x] **S2.4** Patch embedding, CLS token, learnable positional embedding.
- [x] **S2.5** Complete dense tiny `ViT` (d_model 192, 6 layers, 3 heads,
  FFN 768, patch 4, native 32×32 input); revise the initial baseline defaults.
- [x] **S2.6** Parameter counts (2,710,948 total; 1,769,472 FFN linear
  weights excluding biases, 1,775,232 FFN parameters including biases).

## Phase 3: Pipeline and data

- [x] **S3.1** Taskfile orchestration and SQLite-backed MLflow artifacts.
  - Approved: the owner selected Taskfile without comparing other tools.
    The root Taskfile provides default listing, quality checks, pytest
    argument forwarding and a working local MLflow UI target.
  - SQLite metadata defaults to `mlflow/mlflow.db`, with separate local
    artifacts under `mlflow/artifacts/`; storage and port overrides are
    explicit. Run artifacts live in gitignored `data/`, `models/` and
    `mlflow/` directories.
  - Verified: tiny pipeline dependency/freshness/failure checks, production
    Taskfile tests, live tracking health/UI and exact artifact retrieval.
  - Download, split, train and evaluate tasks are added alongside their
    implementations, with explicit dependencies, inputs and outputs.
    Ordinary training does not automatically evaluate the official test set.
- [x] **S3.2** Fixed-seed 45k / 5k train/validation split.
  - Approved: `data.split_seed=42`, independent of the run seed; private
    standard-library shuffle, no stratification. Persist ordered indices
    and seed as strictly validated JSON covering the full training pool.
  - Production `data:split` task requires explicit `CONFIG` and `OUTPUT`
    paths, declares checksum inputs/output and needs no downloaded images.
  - Verified: partition, reproducibility, validation, JSON round-trip,
    real CLI/Task integration and dense-recipe smoke checks.
- [x] **S3.3** Transforms: RandomCrop(32, padding 4) → horizontal flip →
  Normalize (train); Normalize (eval), native 32×32 with no resize.
  - Approved: torchvision v2 factories, uint8-to-float32 scaling and
    shared dataset-keyed hardcoded normalization. `data.dataset` initially
    accepts only `cifar100`; mean/std are not editable recipe fields.
  - Configurable crop padding and flip probability default to 4 and 0.5.
    Factories do not reset seeds; loader integration follows in S3.4.
  - Verified: manual normalization and spatial references, shape/dtype,
    evaluation determinism, seeded augmentation, PIL inputs and config
    validation, with split and pipeline regression checks.
- [x] **S3.4a** Official CIFAR-100 download and verification.
  - Approved split of S3.4: dataset preparation and Lightning integration
    are separate steps, reviews and commits.
  - Explicit-root download task using torchvision's archive and checksums;
    verify training, test and metadata files. Downloading is not evaluation.
  - Approved offline tests use real tiny CIFAR-format files served locally,
    with test-only URL/checksum metadata overrides, not fake download code.
  - Verified: reuse, cache repair/refetch, integrity and failure propagation,
    real CIFAR100 loading and CLI behavior; Task path/error checks and data
    regressions pass. No official dataset download ran.
- [x] **S3.4b** CIFAR-100 `LightningDataModule`.
  - Approved: explicit dataset/split paths, verification-only preparation,
    isolated fit/validate/test setup and persisted partition compatibility.
  - Configured workers, pinning and training-tail policy; train-only shuffle,
    independent advancing loader generators and Lightning worker seeding.
    Main-process augmentation seeding remains the caller's responsibility.
  - Verified: 248 related regression cases, quality and syntax checks,
    and six real train/validation smoke batches with a temporary split.
    No official test images were loaded; final evaluation remains S7.3.

## Phase 4: Training (dense baseline)

- [x] **S4.1** Loss (cross-entropy; place for the MoE auxiliary loss).
- [x] **S4.2** Linear warmup → cosine decay learning-rate schedule.
- [x] **S4.3** `LightningModule`: train / validation / test steps, accuracy.
- [x] **S4.4** AdamW (lr 3e-4, weight decay 0.05), schedule, gradient clipping
  1.0.
- [x] **S4.5** MLflow logging (config, git commit, dirty-tree flag, metrics).
- [x] **S4.6a** Validated single-device execution configuration.
  - Approved split of S4.6: configuration and CLI/pipeline assembly are
    separate steps, reviews and commits.
  - YAML runtime settings cover device, float32 precision, logging cadence
    and optional positive per-epoch train/validation batch limits.
  - Defaults use CPU and all batches. Stage paths remain explicit CLI/Task
    inputs rather than recipe fields.
- [x] **S4.6b** Training entry point (typer CLI with `--config`) and Task wiring.
  - Seed from the run config before model construction; S7.1 retains
    deterministic-execution checks and multi-seed comparison work.
  - Explicit CLI/Task paths and protected final-epoch checkpoints; training
    depends on data verification and split generation, with checksum freshness.
    Offline integration uses the approved tiny CIFAR/FakeData boundary.
- [x] **S4.7** Smoke run on a tiny subset: trains, logs, saves a checkpoint.

## Phase 5: MoE components

- [x] **S5.1** Top-1 router (softmax gating).
  - Approved: raw selected softmax gates; identical experts yield
    `p_selected * DenseFFN(x)`. Task-loss router gradients flow through the
    selected probability, not discrete selection. No router noise initially;
    future noisy routing needs a separately approved contract.
  - Verified: 14 router cases on CPU and MPS, analytical gate gradients,
    100% router statement coverage and 119 model regression cases on CPU.
- [x] **S5.2** Expert bank (N independent FFNs).
  - Approved: `ExpertBank` subclasses `nn.ModuleList`, with fresh `DenseFFN`
    experts using explicit expert width and dropout. Standard indexing;
    no separate forward, routing or combination logic.
  - Verified: 16 expert-bank cases on CPU and MPS, independent parameters,
    reference outputs, gradient isolation, state round-trip and dropout;
    100% bank statement coverage and 135 model regression cases on CPU.
- [x] **S5.3** `MoEFFN` top-1 dispatch and combine via gather/scatter (no
  capacity limit yet).
  - Approved: tensor-only FFN interface; gather selected tokens per nonempty
    expert, multiply outputs by raw gates and scatter to original positions.
    No normalization, residual, auxiliary loss or retained routing state.
  - Verified: 25 MoE cases on CPU and MPS, per-token output/backward reference,
    identical-expert formula, selective expert gradients, analytical task-loss
    router gradients, token order, uncapped routing and dropout; 100% MoE
    statement coverage and 160 model regression cases on CPU.
- [x] **S5.4** Capacity factor, token dropping and overflow handling.
  - Approved: capacity ceil(T / E * capacity_factor) in training and
    evaluation; highest raw gates retained, ties by original token position.
    Overflow produces zero FFN output without expert execution or
    renormalization. Future rerouting needs a separately approved contract.
  - Verified: 43 MoE cases on CPU and MPS, exact capacity/rounding, confidence
    and tie selection, capped output/backward reference, dropped-token
    gradients and residual preservation; 100% MoE statement coverage and
    223 model/config regression cases on CPU.
- [x] **S5.5** Load-balancing auxiliary loss, E · Σ f_i · P_i.
  - Approved: stateless per-layer loss over all pre-capacity assignments,
    including overflow; gradients through probabilities, not assignment
    counts. S6.2 averages layer losses and applies the auxiliary weight once.
  - Verified: 21 balancing-loss cases on CPU and MPS, hand-calculated values,
    invariants, analytical auxiliary router gradients, overflow gradients and
    invalid inputs; 100% loss statement coverage and 199 model regressions
    on CPU. Approved one-hot keyword compatibility exception and explicit
    index guard handle observed PyTorch runtime/stub and MPS behavior.

## Phase 6: Integration and experiments

- [x] **S6.1** Choose dense FFN or MoE from the config.
  - Approved: ViT constructs fresh FFNs from explicit primitive MoE settings;
    all None preserves dense construction, partial settings raise an error.
    The CLI supports top-1 and rejects other top-k values before tracking.
    MoE training remains classification-only until S6.2.
  - Verified: 292 model/training/Task regression cases on CPU, 40 ViT/CLI
    cases on MPS, per-token reference logits and task gradients, independent
    parameters, dense initialization preservation and real offline MoE
    training/checkpoint/MLflow checks; quality checks pass.
- [x] **S6.2** Add the auxiliary loss to the training loss (fixed weight 0.01).
  - Approved: explicit auxiliary-forward methods preserve ordinary tensor-only
    forwards, use pre-capacity assignments and average MoE-layer losses.
    Training applies the configured weight once (0.01 for comparisons);
    zero weight skips auxiliary computation. Validation/test remain
    cross-entropy. Enabled training logs total, classification and unweighted
    mean auxiliary loss without retained routing state.
  - Verified: 308 model/training/Task cases on CPU and 130 affected cases on
    MPS, analytical overflow/weighted router gradients, independent loss/mean
    references, dropout/execution preservation, stage/zero-weight bypass,
    sample-weighted metrics and real offline CLI/MLflow checks; quality checks
    pass, with 100% MoEFFN/TransformerBlock/ViT statement coverage.
- [x] **S6.3** Collect per-layer MoE metrics: expert_fraction,
  mean_router_prob, router_entropy, tokens_dropped, capacity_overflow,
  aux_loss.
  - Approved: explicit metrics-forward methods return detached per-layer
    tensors alongside differentiable auxiliary losses, without cached state.
    Fractions/probabilities include pre-capacity assignments; entropy uses
    natural-log units. Actual dispatch supplies scalar dropped-token and
    per-expert overflow counts, with token-count/capacity metadata.
    Logging names, stage coverage and epoch aggregation remain S6.4.
  - Verified: 19 new cases failed before implementation; 327 model/training/
    Task regression cases passed on CPU and 118 affected cases on MPS.
    Hand-calculated metrics, repeated-forward/layer identity, dense behavior,
    dropout/execution and gradient preservation pass, with 100% statement
    coverage of metrics/MoEFFN/TransformerBlock/ViT; quality checks pass.
- [x] **S6.4** Log the MoE metrics to MLflow.
  - Approved: epoch-only zero-based layer/expert names for train, validation
    and explicitly invoked test. Fractions, probabilities, entropy and
    auxiliary loss use token-weighted means; dropped/overflow counts use sums.
    Zero-weight MoE steps still collect diagnostics, without adding auxiliary
    loss to classification-only objectives. Dense steps remain unchanged.
  - Verified: 95 training/CLI/Task cases on CPU and 54 affected cases on MPS.
    Real temporary SQLite round-trips match independent names/values across
    unequal batches, layers, stages and epochs; objective/router gradients,
    single execution, dense behavior and checkpoint regressions pass.
    Quality checks pass; review approved. The CLI observation-hook update
    was separately approved and preserves its existing assertions.
- [x] **S6.5** Top-2 routing, generalized to parameterized top-k.
  - Approved: support every 1 <= top_k <= num_experts with raw softmax
    gates and no renormalization or rerouting. Capacity is
    ceil(top_k * T / E * capacity_factor); all selection ranks compete by
    probability, with original token order breaking ties. Requested fractions
    divide by top_k * T; dropped tokens have no retained assignment, while
    per-expert overflow counts rejected assignments. Top-1 interfaces and
    checkpoint parameter names remain unchanged.
  - Verified: 48 selected cases failed before implementation; 438 model/
    training/Task/MoE-config cases passed on CPU and 201 affected cases on MPS.
    Independent output/backward references cover top-2, intermediate K and
    K=E; capacity, selective expert gradients, auxiliary overflow gradients,
    detached current metrics, offline CLI/checkpoint and real SQLite epoch
    aggregation checks pass. Quality checks pass, with 100% statement coverage
    of router/MoEFFN/balancing loss/TransformerBlock/ViT. Test compatibility
    repairs were separately approved without changing expected values;
    review approved.
- [x] **S6.6** Experiment configs: moe2, moe4, moe8.
  - Approved: complete explicit top-1 recipes with expert width 768,
    capacity factor 1.25 and auxiliary weight 0.01. Only name and model.moe
    differ from dense; seed 1 and all shared settings remain identical.
  - Verified: 82 configuration/parameter-count regressions passed before
    and after. Actual raw/resolved recipes match independent expectations;
    constructed whole-model totals are 4,488,496 / 8,041,276 / 15,146,836,
    with expert-weight ratios 2x/4x/8x total and 1x nominal active.
    Quality checks pass; review approved. No training or downloads.
- [x] **S6.7** Experiment configs: moe4_matched, moe4_top2.
  - Approved: complete explicit four-expert recipes with width 192/top-k 1
    for matched and width 768/top-k 2 for top-2. Capacity factor 1.25,
    auxiliary weight 0.01 and all shared dense settings remain unchanged.
  - Verified: 82 configuration/parameter-count regressions passed before
    and after. All six comparison recipes match raw/resolved expectations
    and shared settings; whole-model totals are 2,719,036 / 8,041,276,
    with expert-weight ratios 1x/4x total and 0.25x/2x nominal active.
    Quality checks pass; review approved. No training or downloads.

## Phase 7: Reproducibility and evaluation

- [x] **S7.1** Deterministic seeding and reproducible execution.
  - Approved: warning-only deterministic algorithms with cuDNN benchmarking
    disabled; seed-67 replay checks. Final comparison seeds remain 1, 2, 3.
    Routing is unchanged, with no CPU indexing fallback.
  - Verified: 41 related CPU cases and 37 MPS cases passed. Only the two MPS
    MoE exact-replay cases are expected failures because deterministic
    indexing/reduction is unsupported; ordinary MPS MoE training remains tested
    with narrowly asserted warnings. Quality checks pass; review approved.
- [x] **S7.2** Best-validation checkpoint selection.
  - Approved: maximize sample-weighted epoch val_accuracy, retaining the
    earliest best epoch on ties. Save one full checkpoint at the explicit
    output after validation; no last/final output, early stopping or resume.
    Native MLflow finalization uploads the retained checkpoint and metadata.
  - Verified: 13 new selection/artifact cases failed before implementation.
    Related checks passed 122 CPU cases and 43 MPS cases, with only the two
    existing S7.1 MoE exact-replay expected failures. Independent accuracy
    histories, exact selected model/optimizer/scheduler state, reload logits
    and byte-identical artifact retrieval pass. Quality checks pass; review
    approved. No downloads, full training or official-test evaluation.
- [x] **S7.3** Single final evaluation on the test set.
  - Approved: separate CLI/Task verifies the successful source run's native
    best-validation artifact and uses its resolved config for all 10000 test
    examples. A linked evaluation run records provenance, metrics and JSON
    results; a persistent source reservation prevents automatic repeats after
    inference or failure. Test-only split_path=None and identity-based Task
    freshness were separately approved; no concurrent-launch guarantee.
  - Verified: 26 new cases failed before implementation; 27 new cases and
    affected regressions passed in 107 CPU cases, with six selected MPS cases.
    Independent loss/routing references, exact selected weights, full/tail
    coverage, artifact/provenance round-trips, failed writes, repeat and forced
    no-overwrite protection pass. Quality checks and real Task freshness probes
    pass; review approved. No downloads, official-test evaluation or full
    training.
- [x] **S7.4** Documentation: how to launch each experiment.
  - Approved: documentation-only launch guide for all six variants and seeds
    1, 2, 3. Prepare standalone seed-2/seed-3 recipes manually; keep split
    seed 42 and shared comparison settings unchanged. Explicit per-run outputs,
    successful-run/artifact checks and once-only evaluation remain required.
  - Verified: eight existing train/evaluate Task tests and twelve seed-1
    launch/evaluation dry-runs passed; quality and whitespace checks pass.
    No code, recipes, dependencies, downloads, experiment training or
    official-test evaluation changed or ran; review approved.

## Phase 8: CIFAR-oriented baseline and controlled comparisons

Approximate alignment with [ViT-CIFAR at ab9043e](https://github.com/omihub777/ViT-CIFAR/tree/ab9043ea44cfe8311d30295fc0e0467d676187f1).
The owner subsequently selected the current [dense-aa recipe](../configs/dense-aa.yaml)
as the full S8.6 baseline, without increasing its backbone size or changing
its optimizer settings; S8.4/S8.5 are skipped. These steps
schedule work, not approve new implementation contracts; resolve open choices
at each Plan gate and record approved decisions in the experiment specification.
Preserve existing recipes and run artifacts. The reference reports 66.54% on
CIFAR-100, but trains on all 50000 training images and uses the official test
set for validation, so its accuracy is not a directly comparable target.

- [x] **S8.1** Define the approximate-alignment contract.
  - Approved: approximate alignment, not exact reproduction or an accuracy
    promise. Preserve native 32x32 inputs, 4x4 patches, the fixed 45k/5k split,
    best-validation selection and once-only final test evaluation.
  - Retain standard attention scaling, the one-GELU FFN, current initialization,
    configured clipping, float32, the update-indexed schedule and existing MoE
    contracts. Preserve defaults/recipes/artifacts; separate training-recipe
    changes from resizing and keep shared dense/MoE settings identical.
  - Record protocol/budget and implementation differences from the pinned
    reference. Nonstandard architecture ablations remain deferred; S8.2-S8.8
    feature settings and proposed recipe values remain open.
  - Verified: documentation-only contract and observation entry checked
    against inspected reference/current requirements; lint, format, type and
    whitespace checks pass. No runtime changes, downloads or training;
    review approved.
- [x] **S8.2** Configurable training-only AutoAugment.
  - Use torchvision's CIFAR-10 policy for CIFAR-100 after crop/flip and before
    float conversion/normalization; no new dependency or copied policy code.
    Wire configuration through DataModule and transform construction.
  - Preserve current behavior when disabled and leave evaluation transforms
    unchanged. Verify output shape/dtype, seeded replay, augmentation behavior
    and independent evaluation-normalization expectations.
  - Approved scope: strict `data.autoaugment=False`, required keyword-only
    transform/DataModule flag, fixed CIFAR10/NEAREST/fill=0 settings and
    training/evaluation constructor wiring. Old configs default to false;
    evaluation remains unaugmented. No recipe, model or Taskfile changes.
  - Implemented with strict config/roundtrip tests, independent seeded
    inversion and disabled output/RNG oracles, worker/epoch replay and offline
    CLI/MLflow wiring checks. Baseline: 223 affected tests passed; initial
    contract tests failed before implementation (19 failed, 90 passed).
    Final verification: 247 affected CPU tests and 36 selected MPS tests pass;
    Ruff lint/format, ty and diff whitespace checks pass; review approved.
- [x] **S8.3** Configurable label smoothing.
  - Wire configuration through classification loss, LightningModule and both
    training/evaluation construction, including resolved-config provenance.
  - Verify loss/gradient values from an independently constructed target
    distribution and exact ordinary cross-entropy preservation at zero.
  - Approved: finite strict `optim.label_smoothing` in `[0,1]`, default 0.0;
    PyTorch uniform-mixture smoothing during training only. Validation/test
    explicitly use zero. Required keyword-only implementation settings,
    old-config zero fallback and unchanged state-dict keys. Existing recipes
    and auxiliary weighting remain unchanged.
  - Verified: 21 new cases failed before implementation; final configuration,
    training and pipeline regressions passed 751 cases on CPU. Independent
    loss/gradient references, stage separation, MoE objectives, provenance,
    old-config compatibility and checkpoint keys pass. Lint, format, type
    and whitespace checks pass; review approved. No recipe/dependency changes,
    downloads or full training.
- [ ] **S8.4** Explicit Adam optimizer recipe — skipped by user decision.
  - Not planned for implementation. Retain AdamW; do not add Adam support.
- [ ] **S8.5** Training-recipe-only dense comparison — skipped by user decision.
  - Not planned for implementation. The owner supplied the existing dense-aa
    baseline instead; do not create the previously proposed Adam recipe.
- [x] **S8.6** User-specified dense-aa baseline and matching MoE recipes.
  - Approved baseline: the current [dense-aa recipe](../configs/dense-aa.yaml),
    selected by the user, not an agent-chosen optimum. Retain all its shared
    settings, including d_model=192, num_layers=6, num_heads=3,
    ffn_hidden_dim=768, 4x4 patches and 65 tokens; no backbone enlargement.
  - Keep AdamW with lr=0.0003, weight_decay=0.05, betas=(0.9, 0.999),
    eps=1e-8; 200 epochs, 10 warmup epochs, min_lr=0.000001,
    gradient_clip_val=1.0 and accumulation 1. Keep training AutoAugment,
    smoothing 0.1, the 45k/5k split with split_seed=42, batch size 128,
    seed 1, MPS/float32 and the remaining recipe settings unchanged.
  - Implemented five standalone recipes: `moe2-aa.yaml`, `moe4-aa.yaml`,
    `moe8-aa.yaml`, `moe4_matched-aa.yaml` and `moe4_top2-aa.yaml`, alongside
    the user-supplied dense-aa sixth member, added earlier in this PR and
    reused unchanged during S8.6. Names and exact settings
    are recorded in the [approved family](experiment_spec.md#approved-s86-autoaugment-comparison-family).
    Only name/model.moe differ; capacity_factor=1.25 and aux_loss_weight=0.01.
  - Expert count/top-k/width: 2/1/768, 4/1/768, 8/1/768, 4/1/192 and 4/2/768.
    Model totals (dense first) are 2,710,948; 4,488,496; 8,041,276;
    15,146,836; 2,719,036; 8,041,276. Total/active FFN linear-weight ratios
    are 1/1, 2/1, 4/1, 8/1, 1/0.25 and 4/2, excluding biases/routers.
    Four width-192 experts match dense FFN linear weights, not active compute;
    whole-model parameter matching remains approximate.
  - Verification passed: existing configuration and parameter-count regression
    tests (530 tests), raw/resolved shared-setting equality, explicit approved
    settings including runtime, JSON roundtrips and constructed-model counts;
    Ruff lint/format, ty and git diff whitespace checks passed.
    No new/modified tests or shape/MPS-specific checks: existing configuration
    coverage was accepted by the owner. No forward pass or training was run.
  - The seven original configs remain byte-identical to `d624cdc`.
    S8.6 started from `0ff629c`, which also contains the user-supplied dense-aa:
    all eight configs present at that step's start, plus source and tests,
    remain unchanged by S8.6. All six AA recipes are additions relative to
    the PR base. Dense-aa SHA-256 before/after S8.6:
    `2f2ff1b8e3801e25452977116b68562835c2d86ffb72864ad7e0fef1b1ed2f92`.
    No defaults, Adam, deferred Phase 9 or launch-documentation changes.
  - Implementation verified; review approved. No commit has been made.
- [ ] **S8.7** Bounded candidate smoke verification — skipped by user decision.
  - No additional smoke run is planned. S8.6 verified recipes and parameter
    counts, not combined MoE/AutoAugment/smoothing training; skipping this
    optional integration check does not mean it was performed.
- [ ] **S8.8** Controlled-comparison launch and reporting documentation — skipped by user decision.
  - No separate launch-guide update is planned. Existing instructions apply
    using the AA recipe paths and distinct output directories.
  - Shared-setting fairness, validation-based selection, final comparison
    seeds 1, 2, 3 and once-only test evaluation remain required. Full runs
    remain owner-launched; report protocol/capacity/budget differences and
    do not attribute gains without controlled comparisons.

## Phase 9: Deferred accuracy experiments

Idea backlog only: the owner is not planning to implement these steps now.
All steps remain unchecked and need fresh Plan-gate approval before any code,
recipe changes or runs. Keep the current dense-aa backbone size and AdamW
optimizer fixed. Suggested settings below are experimental starting points,
not approved defaults or promised accuracy gains. Do not incorporate them
into S8.6.

Use validation, not repeated test-set comparisons, to choose candidates.
Test changes separately before combining them; confirm promising settings
across seeds. Final evaluations retain the once-only protocol. If a chosen
recipe later becomes a dense/MoE baseline, apply its shared settings equally
to all variants. Full runs remain owner-launched.

- [ ] **S9.1** Longer-training ablation — deferred.
  - Candidate: 300-400 epochs, retaining 10 warmup epochs and other baseline
    settings. Extending duration stretches the existing cosine schedule;
    this is a fresh run, not resumption at the old final learning rate.
  - No extra inference cost. Open: training budget and run matrix.
    Compare validation curves and best-validation accuracy under the stated
    budgets; additional training is not guaranteed to improve generalization.
- [ ] **S9.2** Dropout ablation — deferred.
  - Candidate: model.dropout=0.1 with attention_dropout=0.0; keep other
    settings fixed. Parameter count stays unchanged and evaluation disables
    dropout. Additional regularization can also hurt an augmented model.
  - Open: tested probabilities/run matrix. Verify dropout training/evaluation
    behavior and unchanged parameter accounting before comparisons.
- [ ] **S9.3** Label-smoothing-strength ablation — deferred.
  - Compare training smoothing 0.05 and 0.2 with the baseline 0.1, separately
    from other changes. Validation/test remain ordinary cross-entropy.
  - Open: values/run matrix. Use validation accuracy for selection; stronger
    smoothing need not improve top-1 accuracy. No extra inference cost.
- [ ] **S9.4** Training-only MixUp — deferred.
  - Blend images and targets; alpha=0.2 is a candidate starting point.
    No inference-model enlargement or extra forward-pass cost.
  - Open: alpha, application probability, target/loss contract, interaction
    with smoothing and interpretation of training accuracy. Verify outputs,
    independently weighted losses/gradients and unchanged validation/test.
    Do not immediately stack it with CutMix or stronger smoothing.
- [ ] **S9.5** Training-only CutMix — deferred.
  - Replace image regions and weight targets by actual clipped replacement
    area; candidate alpha=1.0 on roughly half of training batches.
    No inference-model enlargement or extra forward-pass cost.
  - Open: sampling/application probability, area rounding, target/loss
    contract, smoothing interaction and training-accuracy interpretation.
    Verify patch placement, actual area and independent loss/gradient
    expectations; keep validation/test unmixed.
- [ ] **S9.6** Exponential moving average weights — deferred.
  - Maintain a smoothed weight copy during training and deploy one model
    using selected EMA weights, not an ensemble. Extra training memory/work,
    but unchanged deployed parameter count and forward-pass cost.
  - Open: decay, initialization/warmup, update timing, buffer policy and
    raw-versus-EMA validation/checkpoint selection. Verify analytical updates,
    checkpoint/provenance round-trips and exact selected inference weights.
    Wire the selected-weight policy through final evaluation.
- [ ] **S9.7** Optional horizontal-flip test-time augmentation — deferred.
  - Candidate: average original/flipped-image class probabilities using the
    same weights. Parameter count is unchanged, but inference work roughly
    doubles; it is not a free inference improvement.
  - Open: inference budget, aggregation rule and evaluation/provenance
    contract. Choose the policy on validation before final evaluation.
    Verify independent two-view aggregation, output shapes and once-only
    final-test behavior.

## Phase 10: SoftMoE (differentiable routing and dynamic expert allocation)

Differentiable routing and layer-wise learned expert allocation based on
[Zasada et al., ICML 2026](https://arxiv.org/abs/2606.17952) and the
[dlcuda/SoftMoE reference implementation](https://github.com/dlcuda/SoftMoE).
Unlike standard discrete top-$k$, SoftMoE uses a continuous LapSum relaxation
yielding fully differentiable routing gates, dynamic per-token expert truncation,
and an optional global expert budget parameterized across layers (`learn_k`).

Unchecked steps schedule future candidate work. Each step
requires fresh Plan-gate approval, formal specification in `experiment_spec.md`,
failing tests, and surgical implementation following the project standards.

- [x] **S10.1** Continuous `SoftTopK` autograd operator.
  - Custom `torch.autograd.Function` implementing the continuous LapSum soft
    top-$k$ relaxation; hard gate truncation belongs to S10.2.
  - Forward pass finds the root shift $b$ via cumulative log-sum-exp,
    `torch.searchsorted` interval lookup, and closed-form quadratic solving,
    evaluating Laplace CDFs such that $\sum_j p_j = k$ for target $k \in (0, E)$.
  - Analytical backward pass computes exact gradients $\partial \mathcal{L}/\partial r$
    w.r.t. router logits $r$, $\partial \mathcal{L}/\partial k$ w.r.t. target $k$,
    and $\partial \mathcal{L}/\partial \alpha$ w.r.t. temperature $\alpha$.
  - Pure PyTorch on CPU, MPS, and CUDA; verified against finite differences via
    `torch.autograd.gradcheck` and invariance $\sum p = k$.
  - Verified: CPU float64 reference/gradcheck, native CPU/MPS float32 forward
    and gradients, immutable retained graphs and existing routing regressions.
    CUDA is unavailable and remains unexecuted.
- [x] **S10.2** SoftMoE router and dynamic score truncation.
  - `SoftTopKRouter` module in `models/router.py`. Projects normalized tokens
    to logits, applies `soft_top_k`, and imposes dynamic thresholding:
    $\text{threshold} = \text{clamp}(\tau \cdot \frac{k}{E}, \min=p_{(\text{cap})}, \max=p_{(1)})$
    where $\text{cap} = \lceil k \cdot \text{hard\_threshold\_coeff} \rceil$.
  - Gates below threshold are zeroed, producing dynamic sparsity where each token
    activates a variable number of experts $K_t \in [1, \text{cap}]$.
  - Optional cosine temperature schedule for $\alpha$ during training.
- [x] **S10.3** Variable-expert dispatch and capacity handling in `MoEFFN`.
  - Generalize `MoEFFN._dispatch` from fixed-$K$ to variable non-zero expert
    assignments per token without padding or fixed-$K$ scatter shapes.
  - Per-expert assignment capacity $C = \lceil k \cdot \frac{T}{E} \cdot \text{capacity\_factor} \rceil$,
    overflow truncation prioritizing highest gate weights, and weighted output
    accumulation preserving token order.
  - Verify identical-expert behavior, selective gradients, and dropped-token
    handling.
  - Implemented the approved `forward_with_gates(x, *, gates, k)` entry point
    and a shared packed-assignment engine. Existing discrete routes retain
    zero-valued selected requests; constructor/state-dict layout, auxiliary
    loss and metrics remain unchanged. Soft model/configuration integration
    is deferred.
  - Independent loop and raw-mass references verify fractional capacity,
    stable ties, token order, noncontiguous inputs, dropping and selective
    gradients, including real-router k/alpha gradients and zero-request
    backward. Two staged numerical assertion failures established behavioral
    regression evidence; a fixture setup failure was not counted as evidence.
  - Verified: 167 CPU model tests, six uninstrumented boundary cases and nine
    selected native MPS checks passed. After the review naming clarification,
    all 54 MoEFFN tests and lint/format/type/whitespace checks passed again.
    CUDA remains unexecuted. Review approved; no commit or training run.
- [x] **S10.4** Global layer-wise budget and learnable $k$ (`learn_k`).
  - Add learnable scalar parameter $\eta_l \in \mathbb{R}$ per MoE layer.
  - In `ViT`, assemble $\boldsymbol{\eta} = [\eta_1, \dots, \eta_L]$ and compute
    layer capacities $k_l = \text{softmax}(\boldsymbol{\eta})_l \cdot L \cdot (k_{\text{target}} - 1) + 1$,
    strictly conserving the network-wide average active expert budget $k_{\text{target}}$.
  - Pass dynamic $k_l$ to each block's router and dispatch during forward passes;
    verify gradient flow through $\boldsymbol{\eta}$ and conservation invariants.
  - Approved explicit programmatic soft-forward composition; configuration,
    production training, soft auxiliary loss and metrics remain deferred.
    Zero-initialized per-router eta parameters conserve continuous budgets.
    Learned targets require `1 <= k_target < 1+(E-1)/M`; fixed soft budgets
    retain `(0, E)`. Invalid budgets raise without clamping.
  - Verified analytical allocation/Jacobians, conservation after updates,
    independent multi-layer logits/task gradients and distinct capacities,
    registration/reload and uninstrumented operational boundaries.
    Fixed-budget staging produced two behavioral assertion failures.
    128 CPU model regressions, two existing CLI checkpoint integrations and
    three selected native MPS checks passed; CPU float64 Jacobians and
    lint/format/type/whitespace checks passed. CUDA is unexecuted.
    Review approved; no commit or experiment run.
- [x] **S10.5** SoftMoE configuration schemas.
  - Extend Pydantic configuration schemas under `config/moe.py` with validated
    routing mode (`top_k` vs `soft_moe`), float $k$ target, temperature $\alpha$
    endpoints (no clock or total_steps), threshold coefficients, and `learn_k`
    toggle. All blocks participate in learned-budget validation. Keep legacy
    top-k defaults and reject production soft training/evaluation explicitly
    until lifecycle integration is implemented.
  - Strict validation, JSON schema descriptions, and YAML round-trip tests.
- [x] **S10.6** SoftMoE metrics collection and MLflow logging.
  - Track SoftMoE diagnostics per layer and epoch: mean active experts per token
    $\bar{K}_l = \frac{1}{T}\sum_t \sum_e \mathbb{I}(p_{t,e} > 0)$, distribution
    of learned $k_l$ across layers, router entropy, overflow count, and tokens dropped.
  - Log to SQLite-backed MLflow run artifacts with unit tests for metric reduction.
  - Approved diagnostics-only boundary: explicit soft metric forwards and a
    Lightning logging adapter, with production soft guards retained. Alpha
    clock and soft-loss policy require separate lifecycle approval.
    Active counts are pre-capacity sparse requests; entropy normalizes full
    continuous gates; per-layer k is a token-weighted epoch mean.
    Diagnostics use SQLite metric histories, not duplicate JSON artifacts.
  - Verified: 135 related CPU regressions, four selected native MPS checks,
    Ruff lint/format, ty and whitespace checks passed. CUDA unexecuted.
    Review approved; no commit or experiment run.
- [x] **S10.7a** Production SoftMoE lifecycle.
  - Approved prerequisite split: wire fixed/learned soft construction,
    classification-only training and automatic diagnostics into production.
  - Temperature follows actual optimizer updates; validation uses the last
    completed update and selected checkpoints persist its alpha for final
    evaluation. Soft production requires explicit zero auxiliary weight.
  - Preserve dense/top-k behavior, checkpoint compatibility, native best
    selection and once-only evaluation; verify with real tiny lifecycle tests.
  - Verified: 252 CPU training/configuration/pipeline regressions and seven
    selected native MPS lifecycle checks passed, including all-example
    synthetic evaluation. Ruff lint/format, ty and whitespace checks passed.
    CUDA is unexecuted. Review approved; no commit or experiment run.
- [x] **S10.7b** Controlled comparison recipes and evaluation protocol.
  - Approved three standalone soft AA recipes: fixed k=1, fixed k=1.25,
    learned k=1.25. The equal-budget pair differs only in name/learn_k.
  - Shared alpha 1.0→0.1, tau 1.0, hard_threshold_coeff 1.25, capacity_factor
    1.25 and zero auxiliary weight; preserve S8.6 shared settings and seed.
  - Document parameter counts, active compute ratios, and validation-based
    comparison protocol without claiming matched realized compute or launching
    runs. Verify conformance and real CPU parameter registration counts.
  - Verified: all 34 recipe checks passed, including original/discrete family
    compatibility, exact soft pair isolation and real fixed/learned counts.
    Ruff lint/format, ty and whitespace checks passed. No training, forwards,
    downloads or accelerator checks were run in this recipe/documentation step.
    Review approved; no commit or comparison run.

## Phase 11: Performance investigation and optimization

Completed investigation. The S11.1 component benchmark tooling is retired;
the steps below record the historical work and its evidence.
The [preliminary MPS review](../OBSERVATIONS.md#2026-10-16--implementation--preliminary-mps-performance-review)
identified routing diagnostics, scalar synchronization, expert dispatch and
data loading as candidates. Its synthetic FFN timings are not full-training
throughput measurements.

Initial benchmarks cover isolated, locally tested real components, not the
whole pipeline. Model-component benchmarks need no Trainer, MLflow, checkpoint
I/O or training run. Whole-pipeline throughput measurement is an optional,
separately approved follow-up, not an acceptance requirement for Phase 11.
Component improvements must not be reported as whole-training speedups.

Preserve current experiment contracts unless a separate revision is approved:
raw gates, stable ties, capacity/drop behavior, gradients, metric definitions
and reductions, seeding, checkpoint selection and once-only final testing.
Do not silently sample diagnostics, remove operational validation, change
precision or alter recipes to obtain a speedup. Use synthetic or training/
validation inputs, never repeated official-test evaluation. New dependencies,
downloads and runs longer than smoke checks need separate approval; full
comparisons remain owner-launched.

- [x] **S11.1** Establish repeatable component performance baselines.
  - Benchmark real dense/MoE FFNs, routers, soft top-k, dispatch through public
    component interfaces and diagnostic computation. Reuse inputs/builders
    from existing correctness tests where useful, not test-run timings or
    doubles replacing the behavior being measured.
  - Select a small set of distinct cases: representative recipe dimensions,
    balanced/overloaded experts, capacity overflow, fixed top-1/top-2,
    fixed/learned soft budgets and diagnostics enabled/disabled. Avoid an
    exhaustive cross-product.
  - Record revision/worktree state, tool versions, backend, precision, seeds,
    shapes, warmup/repetition policy and instrumentation. Measure forward and
    forward/backward latency, component throughput, variability and
    backend-supported memory use. Run timing outside coverage and test-only
    jaxtyping/beartype instrumentation; collect operator counts separately.
  - Use local MPS for production-backend measurements, synchronizing timing
    boundaries; CPU checks do not establish MPS performance. Report unavailable
    backends explicitly, without fallback or unexecuted performance claims.
  - Distinguish requested and retained expert work from overhead. Equal-width
    top-1 experts have roughly dense FFN arithmetic before dropping; top-2
    roughly doubles it. Expert count alone does not imply a speedup.
  - Implemented the isolated `benchmark` CLI, strict recipe-referencing YAML,
    separate timing/profiling/memory passes and exclusive JSON reporting,
    split across `workload.py`, `verification.py`, `runner.py` and
    `components.py`. The shipped MPS baseline has 18 cases and 35 forward/
    backward result rows.
  - Behavioral red established invalid configuration acceptance before green;
    scaffold failures were not counted as behavioral evidence. Frozen tests
    and existing component references remain unchanged during implementation.
  - Verified: 76 benchmark/configuration/CLI/loader tests, 153 existing CPU model
    regressions, four selected native MPS regressions, Ruff lint/format and ty.
    Two bounded MPS baseline reports each contain 700 finite timing samples;
    summary statistics, throughput, operator counts, allocation-only execution
    and controlled dispatch counts were checked. Memory observations are
    snapshots, not peaks; no full pipeline, datasets or optimizer updates ran.
  - See the [baseline evidence](../OBSERVATIONS.md#2026-10-16--implementation--isolated-component-benchmark-baselines).
- [x] **S11.2** Investigate shared routing statistics and metric aggregation.
  - Measure duplicated assignment fractions/mean probabilities in balancing
    loss and diagnostics, per-expert reductions and per-scalar logging calls.
    Epoch-only logging still computes and accumulates diagnostics every batch;
    increasing log_every_n_steps does not remove that work.
  - Candidate: reuse statistics from the same routing execution and consolidate
    accumulation without changing differentiable auxiliary loss, detached
    diagnostics, token-weighted means, rejection sums, metric names or stage/
    epoch resets. Preserve diagnostics at zero auxiliary weight.
  - Reuse component loss/metric references and aggregation integration tests;
    verify numerical and gradient equivalence plus component-level benefit.
    Measure Lightning aggregation/logging only in a separately scoped, isolated
    real-component harness if pursued; FFN timings cannot establish its cost.
  - Approved: `load_balancing_stats` returns `(loss, expert_fraction,
    mean_router_prob)` from one reduction pass, shared with `load_balancing_loss`
    and `MoEFFN.forward_with_metrics`. `ClassificationModule` accumulates
    per-stage, per-layer routing diagnostics across steps and calls `self.log`
    once per metric at epoch end, keeping the S11.1 benchmark schema fixed and
    deferring `accepted[positions]` dispatch changes to S11.4.
  - Verified: 237 CPU tests and 30 native MPS tests passed alongside Ruff
    lint/format and ty. In the MPS component benchmark, `top1-ffn-metrics` and
    `top2-ffn-metrics` forward operator counts dropped (`aten::mean` 8→3,
    `aten::eq` 8→4, `aten::stack` 1→0). In an isolated six-layer MPS logging
    probe, per-batch accumulation dropped from 11.06 ms to 0.59 ms (discrete)
    and from 5.70 ms to 0.28 ms (soft). See the
    [S11.2 evidence](../OBSERVATIONS.md#2026-10-17--implementation--shared-routing-statistics-and-deferred-epoch-logging).
- [x] **S11.3** Investigate soft-routing scalar synchronization.
  - Attribute device-to-Python reads in budget/operator/gate validation and
    detached cap/capacity calculations. The initial six-layer soft forward
    counted 74 scalar reads versus six for fixed top-k; remeasure rather than
    treating these counts as permanent contracts.
  - Candidates: combine validity reductions, reuse detached budget values for
    discrete decisions and avoid redundant internal checks. Keep tensor budgets
    in the differentiable path and preserve public invalid-input behavior.
    Retain the MPS invalid-index protection unless an equally safe replacement
    is separately verified.
  - Reuse uninstrumented boundary tests, soft numerical/gradient references and
    learned-budget checks; compare synchronization counts and actual runtime.
- [x] **S11.4** Investigate assignment dispatch and output accumulation.
  - Measure per-expert assignment scans/nonzero extraction, capacity sorting,
    gathers, expert execution and repeated full-output allocations from
    out-of-place index_add. Dynamic shapes and smaller matrix operations can
    outweigh sparse arithmetic savings, especially as expert count grows.
  - Candidates: group assignments once and reduce repeated output accumulation.
    Consider batched/grouped expert execution only if simpler changes leave a
    measured bottleneck; no custom kernels or new dependencies are authorized.
  - Reuse independent dispatch references for raw weights, stable ties,
    capacity overflow, token order, noncontiguous inputs, empty/rejected
    assignments and selective router/expert/input gradients. Rejected
    assignments must still avoid expert execution.
  - Implemented forward-local in-place output accumulation and accepted-token
    marking with `index_fill_`; assignment scans, stable capacity ranking and
    expert execution order remain unchanged. Grouping/batched experts were
    unnecessary for the measured benefit and were not pursued.
  - Verified independent dispatch/gradient references, cross-forward ownership,
    CPU model/benchmark/training integration checks, selected native MPS
    capacity/dropout/gradient checks, Ruff lint/format and ty. Independent
    read-only review found no implementation defect; Review approved.
  - Two paired MPS runs improved overloaded dispatch forward by 7.1% and 5.3%
    and metrics-enabled FFN forward by 44-59%, with no FFN/dispatch mode
    regressing above 5% in both pairs. Some backward timings varied and some
    FFN post-backward snapshots retained 384 KiB more; no peak-memory or
    whole-training claim. See the
    [S11.4 evidence](../OBSERVATIONS.md#2026-10-19--implementation--forward-local-dispatch-accumulation-and-token-marking).
- [x] **S11.5** Investigate data-loader concurrency.
  - Benchmark transforms and loader throughput in isolation using fixed local
    inputs before changing the current zero-worker recipes; compare zero, two
    and four workers on the target machine, without downloads or training.
    AutoAugment is a candidate CPU bottleneck, not a measured finding of the
    preliminary FFN review. Loader throughput alone does not establish
    accelerator idle time or whole-training benefit.
  - Check startup/process-memory costs and seeded loader/augmentation replay
    across runs and epochs. Apply approved shared settings consistently across
    comparison variants and record that worker changes can change RNG streams.
    Do not assume pinned memory benefits MPS. Persistent workers remain disabled
    unless their lifecycle/seeding change receives separate approval.
  - Investigated the unchanged real DataModule using local training inputs:
    zero/two/four workers, AutoAugment off/on, seed 67, batch 128, two
    fresh-process trials and three 2,048-image epochs per trial. Native spawn,
    pinning off and persistent workers off were preserved. No downloads,
    training, official-test image loading or accelerator measurements ran.
  - Separate probes verified exact batch replay within each fixed setting and
    advancing epochs; changing worker count changed augmentation RNG streams.
    AutoAugment increased isolated transform time about 2.74 times. Its bounded
    complete-epoch medians were 0.309/12.932/25.538 seconds for zero/two/four
    workers; startup/shutdown dominated the faster post-first-batch delivery.
  - Retained all zero-worker, unpinned recipes. The short prefetched window
    does not establish sustained throughput, a full-training worker optimum
    or accelerator idle time. RSS sums are not unique/peak memory; shutdown
    delays and a wall-clock/monotonic timing discrepancy remain unexplained.
  - Existing data/transform regressions, report checks, session harness
    lint/format and documentation hooks passed. Independent read-only review
    supported the bounded conclusions; Review approved. See the
    [S11.5 evidence](../OBSERVATIONS.md#2026-10-19--data--isolated-loader-concurrency-trade-offs).
- [x] **S11.6** Review component performance and retained experiment behavior.
  - Reviewed accepted candidates separately using archived per-step evidence
    and together using two fresh native-MPS runs of the unchanged 18-case
    component recipe. Recorded latency/throughput, live-allocation trade-offs,
    variability and realized expert work with explicit diagnostic/auxiliary
    settings. Production code, tests, recipes and contracts remain unchanged.
  - Investigated the two historical top-1 backward increases using three
    source-isolated versions, a common harness, three counterbalanced focused
    rounds and a baseline/current full-case-order pair. No-diagnostics execution
    was 4.35-4.53% faster in all focused rounds; auxiliary execution was faster
    twice and 10.54% slower once. The full-case-order pair was faster in both
    cases. The earlier slowdown was not consistently reproduced; its physical/
    driver cause remains unmeasured, and CLI startup context was not isolated.
  - Verified identical inputs, initial parameters and actual expert assignments.
    CPU outputs and input/router/expert gradients matched historical versions
    exactly. Reused component, benchmark, loss and module regressions, plus
    selected native-MPS references; analysis and session-script checks passed.
  - Retained the accepted optimizations without inferring whole-training gains,
    model-quality equivalence, peak memory or CUDA results. Memory trade-offs,
    the auxiliary timing outlier and backend limitations remain explicit.
    Independent read-only reviews supported the bounded conclusions; the owner
    approved the renewed Review. See the [initial review](../OBSERVATIONS.md#2026-10-19--implementation--retained-component-performance-review)
    and [fresh top-1 comparisons](../OBSERVATIONS.md#2026-10-19--implementation--fresh-top-1-backward-comparisons).

## Phase 12: Experiment storage and recovery

The [MLflow-owned storage contract](experiment_spec.md#mlflow-owned-storage-and-recovery)
is implemented for training, evaluation and Task freshness. It does not
implement resume or migrate existing runs. Failed/incomplete staging remains
until the owner explicitly decides to discard it.

The separate [future resume contract](experiment_spec.md#future-interrupted-training-resume)
continues an interrupted attempt toward its original budget in a linked MLflow
attempt. It does not extend successfully completed runs. Resume depends on the
storage contract and is not currently implemented.

Resume work follows storage and requires its own planned steps. Each step below
raises its listed open decisions at its own Plan gate; this roadmap does not
approve their code, interfaces, tests or execution.

- [x] **S12.1** Storage contracts (documentation only).
  - Number these steps; specify the fingerprint inventory, canonical form and
    attempt selection, the staging layout, recovery records and provisional
    command names in the specification.
- [x] **S12.2** Fingerprint computation from explicit config, split, data root
  and repository inputs, following the S12.1 payload.
  - Open: module and function interface; error behavior for unreadable inputs.
- [x] **S12.3** Staging and epoch-boundary checkpoints (depends on S12.2).
  - Crash-safe best/latest commits with recovery records, bound best-selection
    state and committed validation history, and full latest state including
    model, optimizer, scheduler, callbacks, soft temperature and
    random/loader/augmentation state.
  - Open: how generator state is captured; whether Lightning's
    `ModelCheckpoint` is kept for best selection; flushing mechanics.
- [x] **S12.4** Verified publication and recovery (depends on S12.3).
  - Implemented the standalone deferred logger, post-fit completion marker,
    staged evidence and metric-history validation, artifact manifest and
    readback verification, recovery for unfinished publication, and
    verification-only cleanup for finished runs. The recovery command requires
    `--confirm-not-running`; training CLI and Task integration remain S12.5.
  - The artifact layout, status/tag vocabulary, recovery options and completion
    proof are specified in the experiment contract.
  - Verified: all 210 training tests pass on CPU; Ruff, formatting, `ty`, diff
    checks and commit hooks pass. Independent review found no remaining issue.
- [x] **S12.5** Training integration and Task freshness (depends on S12.2,
  S12.4).
  - Training validates and fingerprints material inputs before creating an
    MLflow run, verifies staged-v1 publication before skipping, and permits
    `--new-attempt` only for verified matches without unresolved attempts. New
    runs stage Best/Latest and finish only after verified publication. Task
    always invokes `train` with `TRACKING_DIR`; MLflow matching owns freshness
    while data verification/split dependencies remain. At this step, staged-v1
    runs could not yet be evaluated; S12.6 added that support.
  - Verified: focused train/Task/CLI checks and the broader training/pipeline/
    CLI suite pass on CPU; selected dense, top-2 and soft MPS CLI checks pass.
    Ruff lint/format, `ty`, and diff checks pass. Independent review found no
    implementation defect after bounded MPS replay evidence was supplied. No
    downloads, official-test evaluation or full training runs.
- [x] **S12.6** Evaluation storage and recovery (depends on S12.4).
  - Source download from MLflow, reservation and linked per-attempt records,
    staged results payload, publication recovery and explicit full-test retry;
    Task evaluation freshness replaced.
  - Decided: attempt records are MLflow child-run tags, with the source's
    `evaluation_run_id` reservation naming the first attempt; artifacts are
    `config/resolved.json` and the exact staged `evaluation/results.json` with
    a `results_sha256` tag; no local JSON; `recover evaluation --run-id
    <latest attempt> --confirm-not-running [--retry-inference]`.
  - Purges the legacy evaluator, its Task target and `build_mlflow_logger`;
    tests that used that logger as a fixture move to the staged-v1 store.
- [x] **S12.7** Convert the storage contract and README from future to
  implemented behavior and remove the obsolete local-output rules (documentation
  only; depends on S12.1-S12.6).
- **Maintenance: remove legacy training tracking helpers.** Shared `tracking`
  now owns durable file operations, canonical JSON encoding, file measurement,
  SQLite URI construction and run-failure recording. Production and tests no
  longer import the deleted training-private artifact, durability or run-status
  shims, and training retains its domain-specific fingerprint, staging and
  publication rules. Focused tests pass (91), the remaining heavy tail passes
  (81), and Ruff, format, type and commit hooks pass. The monolithic suite has
  resource-limited timeout evidence but no assertion failure before termination.
- **Maintenance: avoid redundant downstream publication verification.**
  Evaluation, routing capture and `train --new-attempt` authenticate the full
  manifest but download and deserialize only the resolved configuration,
  fingerprint, Best record and Best checkpoint. Inference reuses the validated
  state dictionary, while publication, recovery and ordinary fingerprint skips
  retain full artifact and metric-history auditing. Focused publication,
  evaluation, routing and entrypoint tests pass (79), as do Ruff, formatting,
  type, diff and commit-hook checks. Independent review findings were resolved;
  the review was approved. No downloads, full training or official evaluation ran.
- **Maintenance: extract post-training workflows from `training`.** Final test
  evaluation and its eligibility rules live in `evaluation`, discrete routing
  capture and trace encoding live in `routing`, and shared checkpoint/data
  inference preparation lives in `evaluation.inference`. `training.build`
  retains only training assembly and preflight concerns; package CLI wiring and
  mirrored tests use the new packages with no stale training imports. The full
  suite passes (907), `task check` passes, and independent read-only review found
  no defect, contract ambiguity or evidence gap. No workflow behavior changed.
- **Maintenance: consolidate training checkpoint and publication modules.**
  Checkpoint schemas, naming, Best selection and evidence verification live in
  `training.checkpoints`; manifest schema and read-only published-run verification
  live in `training.published`. Full and downstream verification share one
  fingerprint/config/Git-provenance implementation while preserving full-bundle
  auditing versus Best-only downstream reads. `local_training_run` is public,
  downstream consumers avoid write-side publication imports, and structural
  tests enforce the consolidated boundaries. Focused tests pass (54), the full
  suite passes (908), and `task check` passes. Review approved; no workflow
  behavior or experiment contract changed.

## Phase 13: Class-conditioned expert routing

These steps schedule future work; they do not change the current test protocol.
Approve the capture contract before implementing or running it.

- [x] **S13.1** Define the [routing analysis contract](experiment_spec.md#future-class-conditioned-routing-analysis) (documentation only).
  - **Primary question — class specialization:** On the official CIFAR-100
    test set, do images of the same true class favor certain experts more
    than expected from overall usage in the same model and layer?
  - **CLS vs. patches:** Is that pattern visible in the CLS token, across
    image patches, or both? Do the two views favor the same experts?
  - **Patch usage within an image:** Do images of a class tend to share a
    dominant patch expert? How clear is the winner, and do classes with the
    same winner differ in their runner-up experts or full usage distributions?
  - **Changes across layers:** Do images of a class show recurring sequences
    of dominant patch experts across layers? Follow the same images, not
    individual patch routes.
  - **What top-k adds:** Do secondary choices reveal class patterns missed by
    first-choice routing? For top-2, are some expert pairs selected together
    for the same patch more often in particular classes?
  - **Effect of capacity filtering:** Do those patterns persist when counting
    only assignments that actually ran, rather than all router requests?
  - Specify a separately launched routing-only pass over the full official
    test set using the frozen, verified Best checkpoint of a successful
    training run. Match official evaluation's preprocessing, sample order,
    batch size, and final partial batch. Preserve batch composition because
    tokens in the same batch compete for expert capacity.
  - Capture neither requires nor creates an official evaluation, including
    for checkpoints that have not been evaluated yet. Keep official evaluation
    once-only and leave its results, reservation, and recovery unchanged.
    If both stages run, report two test-set passes with different purposes.
    Do not tune or select checkpoints using test routing results.
  - Approved: every valid discrete top-k, with pair analysis specific to top-2;
    SoftMoE remains deferred. Reuse verified matching traces across offline
    selections. A new inference pass after an incomplete attempt requires an
    explicit owner request and confirmation that the attempt is inactive, and
    is allowed only if no verifiable complete trace survives.
  - Verified: contract and cross-link checks, whitespace checks and applicable
    documentation hooks passed. Review approved.
- [x] **S13.2** Capture routing traces (depends on S13.1).
  - Add a standalone `capture-routing` CLI and `capture:routing` Task that
    take a training run ID and report the MLflow capture run ID for offline
    analysis. Reuse Best-checkpoint verification and test-data setup, not
    the official evaluation reservation or recovery workflow.
  - Capture pre-capacity requests and the dispatcher's actual retained
    assignments from the same forward pass, without rerunning the router.
    Do not collect traces during ordinary training or official evaluation.
  - Store the true label once per image. For each image, layer, and token
    position (CLS or patch), store expert choices in router order and a
    retained flag per choice. Keep those per-token choices together so
    analysis can recover top-2 pairs and distinguish a dropped first choice
    from a retained second choice. Derive class summaries and ranks offline.
  - Publish the trace in a separate MLflow capture run linked to the source
    training run. Record the exact checkpoint digest, dataset split, and
    inference settings. Mark the capture complete only after the full trace
    is published and verified; offline analysis must reject incomplete
    captures. Detect and reuse a verified matching capture under S13.1.
  - Implemented the [versioned tensor bundle](experiment_spec.md#routing-capture)
    with raw gate weights for every requested choice, including drops.
    Confirmed recovery publishes a surviving complete trace; explicit retry
    is available only before verified publication and without a surviving
    verifiable trace.
  - Keep SoftMoE deferred, but do not require a fixed number of choices per
    token in the trace contract. A later SoftMoE capture can reuse the shared
    dispatcher with the Best checkpoint's saved temperature and, if enabled,
    learned per-layer budgets. The usage and rank views can reuse variable
    assignment counts with explicit token or assignment denominators. Keep
    pair analysis discrete top-2 until SoftMoE pair counting is defined.
  - Verified on synthetic CPU and selected MPS tests, with additional local
    MLflow recovery checks. Independent review resolved; Review approved.
- [x] **S13.3** Summarize routing traces offline (depends on S13.2).
  - Use one full expert-count vector per image and layer for the selected
    view: CLS or patches, first or all choices, requested or executed
    assignments. Derive winners, runners-up, and optional lower ranks with
    their shares from patch counts. Patch-usage rank orders experts across
    an image; router choice order ranks the choices for one token.
  - Report when no assignment ran in an executed view. For executed first
    choice, count the router's original first choice only if it survived;
    do not promote a surviving second choice. Recommend showing exact ties
    explicitly rather than breaking them by expert ID.
  - Label denominators: share of assignments is not share of patches that
    included the expert. For top-2, 48 selections across 64 patches are 75%
    of patches but 37.5% of the 128 requested assignments. State which
    denominator is used for executed shares so capacity drops remain visible.
  - Compare true-class usage against overall usage in the same model, layer,
    and counting view. For ranked flows, match the same image across layers
    and give it one vote at the selected rank; do not infer transitions from
    layer totals.
  - Count unordered top-2 pairs for the same token separately from expert
    totals. Compare class pair frequencies with overall frequencies in the
    same model, layer, and counting view. In the executed view count a pair
    only if both assignments ran; a surviving single is not a pair.
  - Open decisions were resolved: competition ties use explicit `TIE`/`NONE`
    states rather than expert-ID tie breaking; usage defaults to requested
    assignments and pairs default to tokens with explicit denominator options;
    gate weighting is optional for usage only, while ranks and pairs remain
    count-based.
  - Implemented validated CPU trace decoding and verified read-only MLflow
    capture loading, per-image/class expert usage and comparisons, patch-usage
    rank flows that follow the same images, and unordered top-2 pair summaries.
    Executed first-choice views never promote a retained secondary choice;
    executed pairs require both choices to run, and invalid denominator scopes
    fail explicitly. Incomplete/unverified/deleted captures and tampered bytes
    are rejected without inference or MLflow mutation.
  - Verified 19 routing tests, 12 staged-evaluation tests, 215 model and
    training-entrypoint tests, Ruff lint/format and ty. Independent read-only
    review found and resolved active/local-run validation and denominator-scope
    gaps; final re-review found no remaining defect. No training, downloads,
    official-test evaluation or plotting CLI ran.
- [x] **S13.4** Visualize and document routing (depends on S13.3).
  - Add an offline `analyze-routing` CLI and `analyze:routing` Task that take
    a capture run ID and an explicit output directory. Depend on neither
    capture nor evaluation. Explain missing or incomplete traces without
    triggering inference, and allow plots to be regenerated from the same trace.
  - Use class-by-expert heatmaps and winner/runner-up Sankeys as the main
    views. Show one layer at a time in the heatmap, comparing class usage
    with overall usage in that layer. Keep CLS and patch views separate and
    label first versus all choices and requested versus executed assignments.
  - Put true classes on the left of the Sankey, followed by one column per
    MoE layer and one node per expert in each column. Show one or a few
    classes at a time and use a rank selector or separate rank panels.
    Ribbons count images, not patch trajectories. Rank means patch usage
    within an image, not the router's choice order for a token.
  - For top-2, show a per-layer class-by-pair heatmap against overall pair
    usage, labeling requested pairs versus pairs where both assignments ran.
  - Include a secondary rank-by-expert heatmap for selected classes and
    layers, showing rank frequency with mean patch-share hover values.
  - Document the workflow from training run ID to capture run ID to offline
    plots, including how to interpret each view.
  - Implemented with self-contained interactive Plotly HTML: layer-selectable
    class usage and top-2 pair heatmaps, rank-selectable image Sankeys, and
    rank-by-expert heatmaps. The read-only CLI and Task support explicit view
    selectors, verified-capture rejection and deterministic regeneration.
    Verified by 32 routing/pipeline tests and all quality hooks; review
    approved. No real capture, browser inspection or training ran.
