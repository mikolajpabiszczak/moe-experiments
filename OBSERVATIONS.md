# Observations

What we learn while building and running the experiments: results and their
likely causes, effects of architecture choices and data protocols, non-obvious
implementation decisions, library limitations and errors that took effort to
solve. [AGENTS.md](AGENTS.md) ("Observations log") defines when to add an entry.

## Maintenance rules

- **Append-only:** new entries go at the end. Don't rewrite old entries. If one
  turns out wrong, add a new entry that corrects it and add only a
  "Superseded by …" line to the old one.
- **Evidence:** separate facts from hypotheses. Results reference the MLflow
  run IDs and the git commit; results from a single seed are marked
  *preliminary*.
- **Don't duplicate MLflow:** summarise and link to runs instead of copying
  metric tables.

Entry format:

```markdown
### YYYY-MM-DD · <Category> · <short title>
- **Context:** step, commit, MLflow run IDs (where relevant)
- **Observation:** what happened or was decided, with numbers where relevant
- **Evidence / reasoning:** how it was established (test, runs, docs link)
- **Consequence:** what we did, or what to keep in mind
```

Categories: Experiment, Architecture, Data, Implementation, Library, Error.

## Entries

### 2026-12-13 · Implementation · Lightweight downstream publication verification
- **Context:** Issue 07; FINISHED staged-v1 training runs consumed by evaluation,
  routing capture and `train --new-attempt`.
- **Observation:** publication recovery needs the full Best/Latest checkpoint
  and metric-history audit, while downstream consumers only need an authenticated
  manifest plus configuration, fingerprint and Best evidence. Reusing the loaded
  Best checkpoint avoids a second `torch.load` during inference preparation.
- **Evidence / reasoning:** the focused regression failed before the change
  because downstream verification downloaded `checkpoints/latest-000002.ckpt`;
  the green path downloads only manifest-selected downstream files and performs
  zero per-metric history queries. Existing recovery remains on the full path.
- **Consequence:** keep full auditing at publication/recovery boundaries, and use
  Best-only verification for read-only consumers without weakening tamper checks.

### 2026-09-30 · Library · Python 3.14, but torchvision excludes 3.14.1
- **Context:** S0.1 planning.
- **Observation:** The project targets Python 3.14. torch 2.14.1 and
  torchvision 0.29.1 ship cp314 wheels; torchvision declares
  `requires-python` as `!=3.14.1,>=3.10`.
- **Evidence / reasoning:** PyPI metadata checked on 2026-09-30. uv offers
  CPython 3.14.6.
- **Consequence:** Don't pin the interpreter to 3.14.1. Lightning and MLflow
  are pure Python and don't list 3.14 yet; confirm when they are installed.

### 2026-09-30 · Library · `lightning`, not `pytorch-lightning`
- **Context:** S0.1 planning.
- **Observation:** `lightning` is the current unified package (imported as
  `lightning` / `lightning.pytorch`); `pytorch-lightning` is the older
  standalone package.
- **Evidence / reasoning:** Owner's choice, consistent with Lightning's
  packaging.
- **Consequence:** Depend on and import only `lightning`.

### 2026-09-30 · Implementation · Tensor shapes: jaxtyping, checked only in tests
- **Superseded by:** [Risk-based testing policy](#2026-10-13--implementation--risk-based-testing-policy)
  for separate shape-test requirements; test-only instrumentation remains.
- **Context:** S0.1 planning.
- **Observation:** Tensor arguments and return values are annotated with
  jaxtyping; beartype checks them only when tests run, via jaxtyping's pytest
  hook. Explicit shape tests are still written.
- **Evidence / reasoning:** Checked annotations document shapes and catch
  mismatches without slowing training runs. Chosen over plain shape comments.
- **Consequence:** ruff's F722 has to be disabled (it misreads shape strings
  such as `"B L D"`). Whether ty understands jaxtyping annotations is checked
  in S0.9.

### 2026-09-30 · Implementation · Pipeline tool open; DVC rejected
- **Context:** S0.1 planning; decision deferred to S3.1.
- **Observation:** An experiment should be a DAG of stages with explicit
  inputs and outputs, no magic file names, and outputs that can be tracked
  and retrieved. Candidates: Snakemake + MLflow, Taskfile + MLflow (owner
  leans towards this), DataLad (+ Snakemake), Kedro + kedro-mlflow.
- **Evidence / reasoning:** DVC moved to lakeFS in Nov 2025; its last release
  (3.67.1) was in Mar 2026, while the alternatives released in Aug–Sep 2026
  (PyPI / GitHub, checked 2026-09-30). DataLad's `run` makes git commits,
  which conflicts with the rule that only the owner commits. CIFAR-100
  downloads are checksum-verified by torchvision and splits are seeded, so
  data can be rebuilt from code + config; checkpoints and results are the
  outputs that need versioning, which MLflow covers.
- **Consequence:** No pipeline or file-layout conventions until S3.1. Run
  artifacts go in gitignored top-level directories (owner preference).

### 2026-09-30 · Implementation · Tests first, with approved tests fixed
- **Superseded by:** [Risk-based testing policy](#2026-10-13--implementation--risk-based-testing-policy)
  for test design and approved consolidation; approval gates remain.
- **Context:** S0.1 planning.
- **Observation:** Tests are listed at the Plan gate, written first and shown
  failing; approved tests may not be changed without asking. Tests favour
  behaviour over helpers: properties on random inputs, comparison with simple
  reference implementations, small end-to-end checks.
- **Evidence / reasoning:** Guards against agents making tests pass by
  shortcut (hard-coded outputs, weakened assertions, mocks).
- **Consequence:** The MoE sanity checks (identical experts, selective
  gradients, token order) are the tests-first of S5.3 rather than separate
  later steps.

### 2026-10-01 · Library · uv resolves torchvision under `>=3.14` despite the 3.14.1 exclusion
- **Context:** S0.2.
- **Observation:** With `requires-python = ">=3.14"`, `uv lock` still resolves
  torchvision 0.29.1, even though torchvision excludes Python 3.14.1.
- **Evidence / reasoning:** Scratch project on 2026-10-01 (outside the repo):
  `uv lock` with `requires-python` `>=3.14` and `>=3.14.2` both gave
  torchvision 0.29.1.
- **Consequence:** `requires-python` needs no special exclusion; `>=3.14` is
  enough. Interpreter pinned with `uv python pin 3.14` (3.14.3 used locally).

### 2026-10-01 · Library · torch from plain PyPI gives a working MPS build
- **Context:** S0.4; Apple M4 Pro, macOS 26.6.
- **Observation:** torch 2.14.1 and torchvision 0.29.1 from PyPI (cp314
  arm64 wheels) import on Python 3.14.3. MPS is built and available; CUDA is
  not. A 256×256 matmul on MPS matched CPU (max abs diff 0.0).
- **Evidence / reasoning:** Inline check with `uv run python`; no custom
  PyTorch index needed on macOS.
- **Consequence:** Full runs are planned on this Mac with MPS. If a CUDA
  machine is used later, PyPI's default Linux wheels include CUDA; revisit
  `[tool.uv.sources]` only if a specific CUDA version is needed.

### 2026-10-01 · Library · Full `mlflow` package chosen over `mlflow-skinny`
- **Context:** S0.5.
- **Observation:** `mlflow` 3.16.1 brings 107 packages in total (with
  lightning, pydantic, typer, loguru, torch); `mlflow-skinny` would bring 73.
  All resolve on Python 3.14 arm64 from wheels only. On import, MLflow logs an
  `INFO mlflow.agent.hint` line aimed at coding agents; it is silenced with
  `MLFLOW_DISABLE_AGENT_HINT=1`.
- **Evidence / reasoning:** `uv pip compile --only-binary :all:` in a scratch
  directory; skinny lacks the UI server and SQLAlchemy/Alembic, so it cannot
  use an SQLite tracking store.
- **Consequence:** `mlflow ui` works from the project environment, and both
  file and SQLite stores remain options for S3.1. The agent hint is log
  noise, not a project instruction.

### 2026-10-01 · Implementation · pydantic-settings not used
- **Context:** S0.5.
- **Observation:** pydantic-settings was considered and rejected.
- **Evidence / reasoning:** By default it also reads environment variables
  and `.env` files, which can silently override YAML values and break the rule
  that a run is fully defined by its config.
- **Consequence:** Configs are plain Pydantic models loaded from YAML.

### 2026-10-01 · Implementation · ruff rule set and line length
- **Context:** S0.6.
- **Observation:** Rules E, W, F, I, B, UP, SIM, C4, RUF, ANN, D (Google
  style) and PT; line length 79. Ignored: F722, D100, D104, D105, D107; tests
  are exempt from D only. The pre-commit hook runs `ruff-check --fix` without
  `--unsafe-fixes`.
- **Evidence / reasoning:** F722 misreads jaxtyping shape strings (confirmed
  on a stdin snippet). `N` (pep8-naming) is not selected because it flags
  shape variables such as `B, L, D` (N806) and `import torch.nn.functional as
  F` (N812). Unsafe fixes could change reviewed code at commit time.
- **Consequence:** Imports are sorted by `ruff check --fix`, not by
  `ruff format`. The placeholder `main()` and the `moe-experiments` script
  entry were removed; the real CLI comes in S4.6.

### 2026-10-04 · Implementation · ty: stricter rules, rule-specific ignores only
- **Context:** S0.7; ty 0.0.84.
- **Observation:** ty's defaults already fit (Python version from
  `requires-python`, `src/` layout, `.venv`; warnings fail the check). Enabled
  as errors: possibly-unresolved-reference, possibly-missing-attribute,
  possibly-missing-import, division-by-zero, missing-type-argument,
  blanket-ignore-comment, missing-override-decorator,
  missing-direct-dependency (see the entry below).
  `respect-type-ignore-comments = false`.
- **Evidence / reasoning:** Each rule fired on a scratch example using the
  repo's `pyproject.toml` and stayed silent at ty's default level.
  `@override` makes ty report misspelled framework hooks (e.g. a Lightning
  `training_steps`) that Lightning would otherwise silently never call.
- **Consequence:** Methods overriding framework methods (`forward`, Lightning
  hooks) need `@override` from `typing`. `# type: ignore` has no effect; only
  `# ty: ignore[rule]` does, and only with the owner's approval.

### 2026-10-04 · Library · ty false positive on torchmetrics `Metric.compute()`
- **Context:** S0.7, scratch probe outside the repo; ty 0.0.84,
  torchmetrics 1.9.0.
- **Observation:** For `acc = torchmetrics.Accuracy(task="multiclass", ...)`,
  ty reports `acc.compute()` as `missing-argument` ("No argument provided for
  required parameter `self`").
- **Evidence / reasoning:** Likely because `Accuracy.__new__` returns an
  instance of a task-specific class, which ty does not follow; the code is
  valid at runtime.
- **Consequence:** Revisit in S4.3. Using the task-specific class directly
  (e.g. `MulticlassAccuracy`) may avoid it; check before adding any ignore.

### 2026-10-04 · Library · ty's undeclared-import rule needs uv ≥ 0.12.3 and `TY_UV=1`
- **Context:** S0.7; uv upgraded from 0.11.32 to 0.12.23 during the step.
- **Observation:** ty's `missing-direct-dependency` rule (preview) reports
  imports of packages installed only as transitive dependencies. In a scratch
  copy it flagged `import torchmetrics` (installed only via lightning) and
  accepted `import yaml` (pyyaml is declared). It is silently inactive unless
  `TY_UV=1` is set.
- **Evidence / reasoning:** `ty explain rule missing-direct-dependency`;
  probes with and without `TY_UV=1`. `uv check` would enable the integration
  automatically, but it chooses its own ty version (`--ty-version`) instead of
  the one locked in `uv.lock`.
- **Consequence:** Rule enabled as an error. The pre-commit hook and the
  documented command run `TY_UV=1 uv run ty check`. torchmetrics must be
  declared explicitly before it is imported (S4.3).

### 2026-10-04 · Library · uv 0.12 needs a matching `uv_build` range
- **Context:** S0.7.
- **Observation:** After upgrading to uv 0.12.23, uv warned that
  `build-system.requires = ["uv_build>=0.11.32,<0.12.0"]` does not contain the
  current uv version.
- **Evidence / reasoning:** Warning printed by `uv run` / `uv sync`.
- **Consequence:** Range changed to `uv_build>=0.12.23,<0.13.0`. Upgrading uv
  across a minor version needs the same update.

### 2026-10-04 · Implementation · pytest setup and the `--device` fixture
- **Context:** S0.8; pytest 9.1.1.
- **Observation:** Config lives in the native `[tool.pytest]` table:
  `testpaths`, `--import-mode=importlib` (same test file name allowed in
  several folders; the default mode raised a collection error on duplicates),
  `strict = true` and `filterwarnings = ["error"]` (all current dependencies
  import without warnings). `--device=cpu|mps|cuda` (default `cpu`) feeds a
  `device` fixture that fails, rather than skips or falls back, when the
  device is unavailable.
- **Evidence / reasoning:** The first version of the test passed even when a
  deliberately broken fixture ignored `--device` (always CPU). Adding an
  assertion that `device.type` equals the requested option made the broken
  fixture fail.
- **Consequence:** Tests of test infrastructure need a mutation check: break
  the code on purpose and confirm that the test fails.

### 2026-10-04 · Library · jaxtyping + beartype: shape checks only in tests, stricter than ty
- **Context:** S0.9; jaxtyping 0.3.11, beartype 0.22.9 (neither lists
  Python 3.14, both work on 3.14.3).
- **Observation:** The pytest option
  `--jaxtyping-packages=moe_experiments,beartype.beartype` (in `addopts`)
  makes beartype check every annotated function in the package during tests.
  A wrong return shape fails with the axis values (`B=2, L=3, D=4`); without
  the option the same call passes silently. ty reads `Float[Tensor, "B L D"]`
  as plain `Tensor`, so it catches wrong types but not shapes. beartype is
  stricter than ty: `int` is rejected where `float` is annotated, and list
  items are checked one by one. ruff needs no extra ignore beyond F722.
- **Evidence / reasoning:** Probes in scratch copies of the repo: hook on vs.
  off, `reveal_type` under ty, `int` passed to a `float` parameter.
- **Consequence:** Tests pass `2.0`, not `2`. If this strictness causes
  friction, a custom beartype configuration (numeric tower) is an option.
  Removing the pytest option would switch the shape checks off silently, so
  the S2.1 attention tests include a wrong-shape input that must raise.

### 2026-10-04 · Library · commitizen and pre-commit as uv tools; `cz bump` needs a tag
- **Context:** S0.10.
- **Observation:** pre-commit (4.6.2) and commitizen (4.16.5) are installed as
  uv tools (`uv tool install`); `uvx` picks up the installed tools. The
  commitizen hook in `.pre-commit-config.yaml` is pinned to v4.19.0 and
  pre-commit manages its own environment for it, so the two versions can differ
  without effect on commit checks. `cz bump --dry-run` currently stops with
  "No tag matching configuration could be found" (no `v0.1.0` tag; the
  `tag_format` is `v$version`) and then waits for an interactive answer, which
  needs a terminal.
- **Evidence / reasoning:** `uv tool list`; `cz bump --dry-run` run with and
  without a terminal; traceback paths pointing into `~/.local/share/uv/tools/`.
- **Consequence:** README documents `uv tool install` for both. Before the
  first `cz bump`, the owner creates a tag matching the current version
  (e.g. `v0.1.0`) or answers cz's prompt; agents never run `cz bump`.

### 2026-10-04 · Architecture · Separate the specification from historical proposals
- **Context:** Documentation review before Phase 1; no experiment runs.
- **Observation:** The conversation's raw top-1 softmax gate scales identical
  experts by the selected probability, contradicting its exact-dense sanity
  test. Its matched-MoE table also overstates active FFN compute, and its early
  dataset table conflicts with the official 10,000-example test set.
- **Evidence / reasoning:** For identical experts, `p_e * E_e(x)` is
  `p_e * DenseFFN(x)`. Normalizing the selected gate to 1 restores equality
  but removes task-loss gradients through that gate. A 256-wide selected
  expert uses one-quarter of the weights of the 1024-wide dense FFN.
- **Consequence:** [experiment_spec.md](docs/experiment_spec.md) is the source
  of truth; the conversation remains historical background. The owner chose
  to defer gate weighting, identical-expert expectations and router gradient
  source to S5.1, before routing implementation or test approval.

### 2026-10-04 · Implementation · Explicit, described and validated model settings
- **Expert widths superseded by:** [Start with the native-size tiny ViT baseline](#2026-10-05--architecture--start-with-the-native-size-tiny-vit-baseline);
  the validation and explicit-width decisions remain unchanged.
- **Context:** S1.1; no experiment runs.
- **Observation:** The owner approved explicit expert widths and optional
  nested MoE settings, and requested descriptions and value validation for
  every configuration field. `moe=None` selects dense; `moe4_matched` uses
  four 256-wide experts independently of the 1024-wide dense reference.
- **Evidence / reasoning:** Explicit widths avoid variant-name inference and
  contradictory selection flags. Pydantic field constraints enforce numeric
  ranges; model validators enforce patch/head divisibility and
  `top_k <= num_experts`. Descriptions are included in generated JSON Schema.
- **Consequence:** Defaults follow the specification, while valid small
  configurations remain available for tests. Unknown fields, invalid numeric
  types and nonfinite floats are rejected. Strict Pydantic float fields
  accept integer numbers as floats, but not strings or booleans; this was
  confirmed with the installed Pydantic 2.13.5.

### 2026-10-04 · Library · Explicit validator return types under the test hook
- **Context:** S1.1 verification with jaxtyping and beartype.
- **Observation:** Using `typing.Self` as the return annotation of a Pydantic
  model validator fails at import under the test hook. Beartype reports that
  `Self` requires class-level decoration; the hook decorates these methods
  individually.
- **Evidence / reasoning:** The targeted pytest run failed during collection
  with `BeartypeDecorHintPep673Exception` on the validator return annotation.
- **Consequence:** Validators use explicit class-name return annotations
  instead of `Self`; no runtime checking is disabled.
- **Additional evidence:** With unquoted class names and Python 3.14's default
  deferred annotations, the hook's `inspect.signature` evaluates the return
  type before the class exists and raises `NameError`. Using
  `from __future__ import annotations` keeps the class-name annotations
  unevaluated at that point and complies with Ruff's UP037 rule.

### 2026-10-04 · Implementation · Typed optimizer recipes separate from training controls
- **Context:** S1.2; owner asked about extending configuration to Muon.
- **Observation:** The owner approved a nested `AdamWConfig` inside
  `OptimConfig`, instead of flat AdamW-specific fields. The recipe has a
  literal `name="adamw"`; only AdamW is supported in this step.
- **Evidence / reasoning:** Separate typed recipes retain field descriptions,
  range validation and rejection of irrelevant parameters. Additional
  implemented recipes can form a name-discriminated union without weakening
  parsing to an arbitrary parameter dictionary. Installed PyTorch 2.14.1
  includes Muon, whose documentation calls for a standard optimizer for
  biases, embeddings and other parameters outside its 2D hidden-layer scope.
- **Consequence:** Optimizer parameters and training controls are separate.
  AdamW beta lists are normalized to fixed two-element tuples with strict
  element validation. Future Muon support needs an approved recipe,
  parameter partitioning and training integration; it is not just a name
  change. Data split sizes must sum to 50000, and single-device effective
  batch size is per-step batch size times gradient accumulation.

### 2026-10-04 · Implementation · Group optimization configuration schemas
- **Context:** S1.2 review refinement approved by the owner.
- **Observation:** AdamW settings and shared optimization controls now live
  in `config/optimization/`, with tests mirroring that subpackage.
- **Evidence / reasoning:** The two modules form one configuration concern;
  grouping them leaves a clear location for additional typed optimizer
  recipes without mixing them with data or backbone settings.
- **Consequence:** Imports use the optimization namespace. No compatibility
  aliases are added for the uncommitted flat layout; fields, validation and
  test cases are unchanged.

### 2026-10-04 · Implementation · Explicit experiment identity and standalone YAML
- **Context:** S1.3; no experiment runs.
- **Observation:** The owner approved required experiment names and run seeds,
  defaulted nested schemas, top-level `configs/` recipes and duplicate-key
  rejection. Names are descriptive labels, not behavior selectors. Seeds
  are integers in Lightning's supported range, 0 through 4294967295.
- **Evidence / reasoning:** Independent defaults allow partial configuration;
  the dense recipe explicitly lists every currently approved setting.
  A small SafeLoader extension rejects duplicate keys and merge inheritance
  before Pydantic validates the composed settings. Parsing never constructs
  arbitrary Python objects or falls back after an error.
- **Consequence:** Configuration loading is separate from execution. Recipes
  contain no pipeline conventions. Resolved settings can be dumped in JSON
  mode, serialized with safe YAML and reloaded, including MoE and beta tuples.

### 2026-10-04 · Library · PyYAML numeric notation and duplicate keys
- **Context:** S1.3 runtime inspection with PyYAML 6.0.3.
- **Observation:** `yaml.safe_load` reads `3e-4` as a string, but `3.0e-4`
  and `0.0003` as floats. Repeated mapping keys silently keep their last
  value in the standard loader.
- **Evidence / reasoning:** Focused snippets checked the parsed values using
  the project's interpreter; the duplicate-seed example resolved to seed 2
  rather than raising.
- **Consequence:** The dense YAML uses decimal float notation. Strict numeric
  validation remains enabled, and the project loader explicitly rejects
  duplicate keys with YAML source-location errors.

### 2026-10-04 · Implementation · Keep YAML tests independent of experiment recipes
- **Context:** S1.3 review correction requested and approved by the owner.
- **Observation:** Loader tests initially read `configs/dense.yaml`, making
  their expected results depend on a recipe the owner may edit during
  experiments.
- **Evidence / reasoning:** Three test call sites used the repository recipe
  path. The complete-load and dense round-trip inputs now come from a
  hand-written test fixture created under pytest's `tmp_path`; expected
  values remain independently specified.
- **Consequence:** Tests are self-contained and never read user-editable
  experiment recipes. Existing cases and assertions are retained; runtime
  loading and the supplied recipe are unchanged. The rule is recorded in
  `AGENTS.md` and the experiment specification.

### 2026-10-05 · Architecture · Explicit attention projections with PyTorch SDPA
- **Constructor superseded by:** "Explicit model-component constructor
  settings" below; the projection and dropout decisions remain unchanged.
- **Context:** S2.1 planning; no experiment runs.
- **Observation:** The owner chose explicit combined Q/K/V and output
  projections with PyTorch scaled-dot-product attention, rather than an
  `nn.MultiheadAttention` wrapper. Both support the planned FFN-only MoE;
  explicit projections make a possible later projection-routing experiment
  easier to express. No projection routing or extension hooks are added now.
- **Evidence / reasoning:** `nn.MultiheadAttention` owns its projections and
  does not expose a forward option to bypass them with preprojected Q/K/V.
  Explicit projections separate that responsibility from the attention
  kernel and make the head layout visible. This choice does not establish a
  performance advantage; all compared backbones must share the same attention.
- **Consequence:** Keep the public token-to-token interface stable. SDPA
  applies dropout according to its argument even during evaluation, so the
  component explicitly passes zero when not training. Use PyTorch's default
  linear initialization and test evaluation/dropout behavior independently.

### 2026-10-05 · Implementation · Explicit keyword arguments at call sites
- **Context:** S2.1 review revision.
- **Observation:** The owner requested explicit parameter names in function
  and method calls wherever supported by the API. Positional-only and
  variadic APIs that require positional arguments remain exceptions.
- **Evidence / reasoning:** Named arguments make call-site intent visible.
  Focused runtime checks confirmed keyword support for the PyTorch tensor
  operations used by attention, including tuple-valued shape arguments.
- **Consequence:** Updated S2.1 code and tests and recorded the rule in
  `AGENTS.md`. Test behavior and assertions are unchanged. Older unrelated
  code is deferred to a separately approved maintenance step.

### 2026-10-05 · Architecture · Dense FFN widths and dropout ownership
- **Context:** S2.2 planning; no experiment runs.
- **Observation:** The owner approved required keyword-only dimensions and
  dropout for `DenseFFN`, exact GELU, biased linear layers and dropout after
  both GELU and the second linear map.
- **Evidence / reasoning:** Explicit dimensions let later experts reuse the
  component with their configured hidden width without modifying a backbone
  configuration. Dropout placement has no effect on the approved zero-dropout
  recipe, but defines distinct behavior for nonzero probabilities.
- **Consequence:** Callers supply validated configuration values; the FFN
  does not duplicate configuration validation. Both dropout operations belong
  to the FFN and turn off during evaluation. The Transformer block must not
  add duplicate FFN-output dropout.

### 2026-10-05 · Implementation · Document public parameters and return values
- **Context:** S2.2 review revision, including S2.1 attention documentation.
- **Observation:** The owner requested parameter and return descriptions in
  public docstrings. Google-style `Args`, `Returns` and applicable `Raises`
  sections were approved; constructor arguments belong in class docstrings.
- **Evidence / reasoning:** The repository already uses Google's docstring
  convention. Shape annotations alone do not explain parameter meaning,
  configuration expectations or what processing the returned tensor includes.
- **Consequence:** Expanded attention and FFN docstrings and recorded the
  requirement in `AGENTS.md`. Signatures, computations and tests are unchanged.

### 2026-10-05 · Architecture · Pre-norm block with an explicitly injected FFN
- **Context:** S2.3 planning; no experiment runs.
- **Observation:** The owner approved an explicitly supplied FFN module and
  two independent LayerNorms using PyTorch defaults. Both residual branches
  normalize their inputs before processing; the second uses the result of
  the first residual update.
- **Evidence / reasoning:** Injecting a tensor-to-tensor FFN keeps attention
  and residual structure independent of the dense versus MoE choice. The
  approved attention and FFN components already own dropout, so adding it
  again in the block would change the recipe.
- **Consequence:** The FFN must accept `x=` and preserve (B, L, D). No registry,
  auxiliary-loss plumbing or extra dropout is introduced here. LayerNorm
  uses epsilon 1e-5 with learnable scale and bias; future setting changes
  require an approved specification revision.

### 2026-10-05 · Architecture · Explicit model-component constructor settings
- **Context:** S2.3 review revision, including the S2.1 attention constructor.
- **Observation:** The owner requested explicit constructor settings instead
  of complete model configuration objects. Attention and TransformerBlock
  now require keyword-only embedding width, head count and dropout settings;
  the block additionally requires its injected FFN.
- **Evidence / reasoning:** Components need only their own settings, not the
  entire backbone schema. DenseFFN already follows this approach. Higher-level
  construction code can extract the settings from validated configuration.
- **Consequence:** Removed component configuration imports and updated all
  affected callers without changing test values or assertions. No duplicate
  configuration validation or compatibility wrappers are added. Block dropout
  controls attention output; the injected FFN retains its own dropout settings.

### 2026-10-05 · Architecture · Patch projection and learnable image tokens
- **Context:** S2.4 planning; no experiment runs.
- **Observation:** The owner approved a biased stride-equals-kernel Conv2d
  patch projection, row-major patch order, CLS-first assembly and dropout
  after positional addition. CLS uses mean-zero normal initialization with
  configurable standard deviation 0.02; positions start at zero and remain
  learnable.
- **Evidence / reasoning:** The convolution applies the same linear map to
  each non-overlapping patch without manual extraction in production code.
  Explicit CLS initialization scale keeps the setting in resolved
  configuration. Zero positional initialization introduces no additional
  random-initialization setting; distinct patch contents can produce
  distinct positional gradients.
- **Consequence:** Fixed channels and image dimensions are checked without
  resizing or interpolation. `cls_init_std` is finite and positive and is
  listed in the dense recipe. Dense and MoE models will share this embedding
  component and its initialization policy.

### 2026-10-05 · Architecture · Start with the native-size tiny ViT baseline
- **Context:** S2.5 planning; no experiment runs.
- **Observation:** The owner chose the historical conversation's early small
  custom backbone for the initial comparison: 32x32 input, 4x4 patches,
  65 tokens including CLS, six blocks, width 192, three heads and FFN width
  768. This supersedes the previous 128x128, width-256 initial recipe.
- **Evidence / reasoning:** The initial experiment should start smaller.
  Native input removes upscaling and reduces the token sequence from 257
  to 65. No throughput or accuracy advantage has been measured.
- **Consequence:** Defaults, the dense recipe and future data-transform plans
  use the tiny backbone. Ordinary experts become 768-wide; four matched
  experts become 192-wide, retaining the 0.25x active-expert-weight ratio.
  Optimization and split settings remain unchanged. Larger explicit model
  dimensions remain supported; parameter accounting is verified in S2.6.

### 2026-10-05 · Architecture · Exact dense tiny ViT parameter breakdown
- **Context:** S2.6; CPU count tests, no experiment runs.
- **Observation:** The baseline has 2,710,948 trainable parameters. FFNs
  contribute 1,769,472 linear weights plus 5,760 biases, totaling 1,775,232.
  Attention contributes 889,344; the remaining 46,372 belong to embeddings,
  normalization and classification.
- **Evidence / reasoning:** Tests compare individual weight/bias counts,
  disjoint component groups and the registered-model total with independent
  architecture formulas for a small model and the baseline. An in-memory
  missing-QKV-bias probe failed the total assertion as intended: 2,710,372
  observed, a deficit of 576. All 105 model cases passed afterward.
- **Consequence:** Distinguish FFN weights, all FFN parameters and the full
  model when reporting comparisons. Counts do not establish FLOPs, memory
  during training, or throughput. No production counting API is added yet.

### 2026-10-05 · Library · ModuleList iteration exposes generic module types
- **Context:** S2.6 type checking.
- **Observation:** ty sees ModuleList elements as generic nn.Module objects,
  so it cannot infer concrete attention/FFN attributes from iteration alone.
- **Evidence / reasoning:** The initial count tests passed at runtime but
  failed type checking. Approved isinstance assertions establish real
  TransformerBlock and DenseFFN types before collecting typed local lists.
- **Consequence:** The tests strengthen the dense-architecture contract
  without casts, ignores or production changes; ty passes.

### 2026-10-05 · Implementation · Maintenance alignment and Ruff enforcement limits
- **Context:** Standalone code-quality maintenance after S2.6; no numbered
  implementation-plan changes or experiment runs.
- **Observation:** Existing code and tests are being aligned with keyword-call
  and Google-style documentation standards without changing public signatures
  or behavior. Pydantic field descriptions and generated JSON Schema remain
  the single source for field documentation, rather than duplicated class Args.
- **Evidence / reasoning:** All 481 CPU tests passed before migration.
  Ruff 0.16.9 with DOC201/DOC501 found 13 missing return/exception sections
  in configuration code. D417 checks parameters only when an Args section
  exists; FBT003 catches positional boolean literals, not all positional calls.
  DOC502 flags useful propagated-error documentation, so it is not enabled.
- **Consequence:** Explicitly enable only DOC201/DOC501 preview rules and
  stable FBT003; preserve test-docstring exemptions. Manually review parameter
  coverage, constructor documentation, propagated errors and API keyword
  support. Behavior-preserving maintenance uses existing tests before/after
  and failing quality checks, not an artificial failing runtime test.

### 2026-10-05 · Implementation · Default pytest source coverage
- **Superseded by:** [Risk-based testing policy](#2026-10-13--implementation--risk-based-testing-policy)
  for routine verification commands; pytest coverage defaults remain unchanged.
- **Context:** Approved amendment to standalone code-quality maintenance.
- **Observation:** The owner requested pytest-cov and a terminal report with
  uncovered lines on every pytest run. Measure statement coverage of the
  `moe_experiments` package without a minimum threshold or branch requirement.
- **Evidence / reasoning:** Pytest addopts apply to full and targeted runs.
  Package-wide measurement includes source modules not exercised by the
  selected tests; targeted reports therefore do not represent full-suite
  coverage. The full CPU suite passed all 481 tests with 100% statement
  coverage (240 statements, none missed); the 28 data-config tests alone
  reported 5% package coverage and listed missing lines in other modules.
  Existing gitignore rules already exclude coverage artifacts. Statement
  coverage does not prove complete branch coverage or behavioral correctness.
- **Consequence:** Add pytest-cov as a dev dependency and configure
  `--cov=moe_experiments` plus `--cov-report=term-missing`. Keep test assertions,
  device selection and jaxtyping checks unchanged; use the full suite to
  assess overall coverage.

### 2026-10-05 · Implementation · Align matched-expert documentation
- **Context:** Review feedback on #3; documentation-only correction.
- **Observation:** The S1.1 plan note still listed 256-wide matched experts
  after the approved S2.5 revision to four 192-wide experts.
- **Evidence / reasoning:** The specification and S2.5 observation use a
  dense FFN width of 768 and matched expert width of 192; four experts have
  the same total linear weight count because `4 * 192 = 768`.
- **Consequence:** Correct the plan note without changing step statuses and
  link the historical S1.1 observation to its existing S2.5 supersession.

### 2026-10-05 · Implementation · Taskfile and SQLite-backed MLflow
- **Context:** S3.1; download-free session-workspace prototype, no experiment
  runs or training.
- **Observation:** The owner selected Taskfile directly rather than comparing
  other pipeline tools, then approved SQLite metadata with separate local
  MLflow artifacts. Local artifacts use gitignored `data/`, `models/` and
  `mlflow/` directories; concrete stage paths remain explicit inputs.
- **Evidence / reasoning:** Task 3.52.0 was already installed. A real
  copy-to-digest pipeline passed dependency-ordering, unchanged-rerun,
  changed-input, missing-output and upstream-failure checks. MLflow 3.16.1
  retrieved exact artifact bytes through a reopened SQLite client after the
  original output file was deleted. Seven prototype cases passed.
  [MLflow backend documentation](https://mlflow.org/docs/latest/self-hosting/architecture/backend-store/)
  recommends database metadata and describes the file backend as legacy.
- **Consequence:** Declare Taskfile dependencies, `sources` and `generates`
  explicitly; checksum freshness is not output versioning. Add production
  tasks alongside their actual stage implementations. Keep official-test
  evaluation separate from ordinary training. Local MLflow is not a remote
  backup; preserve the database and artifact files together.

### 2026-10-05 · Library · MLflow SQLite prototype and strict checks
- **Context:** S3.1 prototype verification; MLflow 3.16.1, SQLAlchemy 2.1.1.
- **Observation:** SQLite initialization triggered SQLAlchemy's
  `SADeprecationWarning` about MLflow's deprecated `noload` loader strategy.
  The project treats warnings as errors. ty also flagged `MlflowClient`
  imported from `mlflow.tracking` as potentially missing.
- **Evidence / reasoning:** The initial SQLite test failed on the warning.
  The owner approved a warning filter matching that specific message and
  category in the scratch test only. Runtime inspection confirmed the client
  is conditionally re-exported by `mlflow.tracking`; importing its definition
  from `mlflow.tracking.client` passed ty without casts or type ignores.
- **Consequence:** Production warning policy and dependency versions remain
  unchanged. Revisit this compatibility warning when production tracking is
  implemented; the scratch allowance is not approval for a production
  suppression. Six pipeline checks failed before the stage implementation;
  the SQLite check exercises existing library behavior rather than new
  production tracking code.

### 2026-10-05 · Implementation · Ship the production Taskfile in S3.1
- **Context:** S3.1 review feedback and approved scope revision.
- **Observation:** The owner expected a production Taskfile in the worktree,
  not only documentation and a session-only prototype. The approved revised
  scope adds a root Taskfile with default listing, non-mutating quality
  checks, pytest argument forwarding and a real local MLflow UI target.
- **Evidence / reasoning:** All five new Taskfile tests failed before the
  root file existed, then passed; the combined targeted run passed 33 cases.
  `task check` passed lint, format verification and type checks. The actual
  `tracking:ui` target used disposable SQLite storage and an explicitly
  selected port; its health endpoint returned OK and the UI returned HTTP
  200. A real run logged and retrieved identical artifact bytes through that
  server using its configured local artifact root. The process was stopped
  and its port no longer accepted connections.
- **Consequence:** Root tasks are committed, not placeholders or session-only
  deliverables. Download, split, train and evaluation targets still arrive
  with their implementations. The default target lists tasks without
  starting training. Tracking runs on localhost with one worker, direct local
  artifact access, an absolute storage-directory override and an explicit
  port override. No warning filter was added to repository tests; the
  previously approved allowance remains confined to the scratch prototype.

### 2026-10-05 · Data · Persist a run-independent training partition
- **Context:** S3.2; index-only tests and a dense-recipe smoke invocation,
  no dataset downloads, model training or official-test evaluation.
- **Observation:** The owner approved split seed 42, stored separately from
  the run seed, with a private standard-library `random.Random` shuffle of
  all 50000 training indices. The default partition has 45000 training and
  5000 validation entries. Readable JSON persists the seed and ordered index
  lists; loading validates strict types, bounds and a complete disjoint pool.
- **Evidence / reasoning:** Tests check coverage, uniqueness and disjointness
  over three split seeds, independence from run seed and global random state,
  alternate valid sizes, exact JSON round-trip order and invalid artifacts.
  Real CLI and Task tests verify explicit paths, recipe changes, unchanged
  reruns, missing-output rebuilding and error propagation. All 148 targeted
  cases passed, as did lint, format verification and type checking. A smoke
  run using the dense recipe verified the complete default partition.
- **Consequence:** Preserve the split artifact and record the Python/toolchain
  for regeneration; do not recompute splits from the run seed. The split is
  random, not class-stratified. Generating indices needs no images. Official
  dataset downloading, including the untouched 10000-example test set, is
  wired in S3.4; final evaluation remains a separate S7.3 action.

### 2026-10-05 · Implementation · Root-only data ignores and Task freshness
- **Context:** S3.2; approved ignore-rule amendment.
- **Observation:** The existing unanchored `data/` ignore matched not only
  downloaded datasets but also the new source and test data packages.
  It hid them from Git status and default Ruff discovery. Checksum-based
  Task execution also creates a root `.task/` cache.
- **Evidence / reasoning:** `git check-ignore --no-index -v` showed all three
  data directories matched the old rule. After changing it to `/data/`,
  top-level dataset output remains ignored while source/tests are visible.
  The approved `/.task/` rule excludes the pipeline cache. Default quality
  checks now include the data code; all checks pass.
- **Consequence:** In a root `.gitignore`, a leading slash anchors to the
  repository root, not the filesystem root. The split task declares its
  recipe, implementation and toolchain sources and explicit output. Its
  Task cache is disposable; the JSON split is the persisted data contract.

### 2026-10-05 · Data · Dataset-keyed normalization and native-size augmentation
- **Context:** S3.3 planning and implementation; no dataset downloads or
  experiment runs.
- **Observation:** The owner approved CIFAR-100 RGB mean
  `(0.5071, 0.4867, 0.4408)` and standard deviation
  `(0.2675, 0.2565, 0.2761)`, but requested dataset-specific hardcoded values
  rather than editable recipe fields. `data.dataset` initially supports only
  `cifar100`; both transform factories select from one shared dataset table.
  Crop padding and horizontal flip probability remain configurable, with
  defaults 4 and 0.5.
- **Evidence / reasoning:** Torchvision v2 composes image conversion, padded
  crop, flip, scaled float32 conversion and normalization. Tests compare
  normalization with hand-computed pixel values, forced flipping with manual
  reversal, and seeded training outputs with enumerated manually padded crops
  and flips. They also check shape, dtype/device, deterministic evaluation
  without RNG consumption, disabled-augmentation equivalence, reseeding and
  real in-memory PIL images. No resize or per-image seed reset is introduced.
  The pre-implementation run had 12 failures and a missing-transform-module
  collection error. The final targeted run passed 186 cases, including all
  split regressions; lint, formatting, type and syntax checks passed.
- **Consequence:** Add another dataset's normalization, loader and
  configuration constraints together; unsupported names must fail rather than
  borrow CIFAR-100 statistics. Preserve code version alongside configuration
  because normalization constants belong to the dataset implementation.
  Augmentation settings stay identical across compared variants. Validation
  and final test evaluation share normalization-only transforms; loader and
  worker-seeding integration remain for S3.4/S7.1.

### 2026-10-05 · Data · Official preparation before Lightning integration
- **Context:** S3.4a, the approved first half of S3.4; no official dataset
  download, training or evaluation.
- **Observation:** The owner approved separate dataset-preparation and
  LightningDataModule steps. Preparation uses explicit recipe/root paths and
  torchvision's official CIFAR-100 archive metadata. Verification includes
  training, test and metadata files, without loading images or downloading.
  The Task target checks integrity before treating existing data as complete.
- **Evidence / reasoning:** Tiny real CIFAR-format archives served over
  localhost exercise torchvision downloading, extraction and checksum checks.
  Approved test-only URL/checksum overrides let real CIFAR100 instances load
  four synthetic training and two test images. Checks cover reuse without
  fetch/rewrite, repair from cache, corrupted-cache refetch, missing/corrupt
  archives, filesystem failures, post-extraction verification and CLI/Task
  path/error behavior. No fake downloader or dataset implementation is used.
  The pre-implementation run had four failures and a missing-module
  collection error; final verification passed 203 targeted cases, plus lint,
  formatting, type and syntax checks.
- **Consequence:** The owner can download both official datasets explicitly;
  downloading is not test evaluation. Training/validation loader integration
  follows in S3.4b, and official-test evaluation stays separate in S7.3.
  No network override is added to production configuration.

### 2026-10-05 · Library · Metadata repair and expected HTTP-error cleanup
- **Context:** S3.4a implementation and offline tests.
- **Observation:** CIFAR100.download's early return checks training/test
  files but not metadata. Metadata-only corruption can therefore survive its
  shortcut. An expected urllib HTTPError in an offline failure test also
  retained an open response and triggered delayed ResourceWarnings under the
  project's warnings-as-errors policy.
- **Evidence / reasoning:** Installed torchvision source showed the shortcut;
  real fixture tests corrupt each extracted file independently and require
  repair. Preparation checks all three files before reuse, uses the public
  download/extraction utility to repair, then verifies the results. The owner
  approved explicitly closing the caught 404 response after checking its
  status code. All assertions remain intact; no warning filter is added.
- **Consequence:** Integrity includes metadata, not just image batches.
  Close expected HTTP-error responses in tests instead of suppressing resource
  warnings. Test servers shut down and join their threads during teardown.

### 2026-10-05 · Data · Isolated Lightning stages and explicit loader policy
- **Context:** S3.4b implementation; owner's downloaded CIFAR-100 used only
  for the approved train/validation smoke check.
- **Observation:** The DataModule verifies preparation without downloading,
  consumes an explicit persisted split, and isolates fit/validate/test setup.
  Separate training-pool instances keep augmentation and evaluation transforms
  independent at a cost of roughly 150 MB duplicated image storage. Default
  training drops 72 shuffled examples per epoch at batch size 128; validation
  and test retain all examples in order.
- **Evidence / reasoning:** Tests check exact subset indices, stage isolation,
  split/config compatibility, source cardinalities, output shapes/dtypes,
  sampling, tails, loader lifecycle and real worker reproducibility. The owner
  approved replacing only the imported dataset constructor with real lazy
  FakeData, leaving transforms, subsets and loaders real. Tests first produced
  11 failures and a missing-module collection error. All 248 related regression
  cases now pass; the DataModule has 100% statement coverage in that run.
  Lint, formatting, type and source syntax checks pass. Six real batches verify
  shape/dtype/labels, the 45000/5000 subsets and exact repeated validation.
  The temporary smoke split was removed; no test images were loaded and no
  download, training or evaluation metrics ran.
- **Consequence:** Keep loader policies identical across compared variants.
  Loader generators are independent and retain state across epochs; workers
  use Lightning's seeding helper with rank 0. Main-process augmentation still
  needs caller seeding when workers are zero; whole-run seeding belongs to S7.1.
  Final official-test evaluation remains S7.3, not part of fit setup.

### 2026-10-05 · Library · Generator seeding and dataset length typing
- **Context:** S3.4b verification.
- **Observation:** `torch.Generator.manual_seed` rejects a keyword seed at
  runtime even though `torch.manual_seed` accepts one. PyTorch's generic
  `Dataset` annotation also does not promise a length, although these concrete
  datasets have one.
- **Evidence / reasoning:** The first implementation run raised TypeError at
  generator construction; using the required positional argument resolved
  all affected tests. Type checking flagged the test's `len(loader.dataset)`.
  The owner approved a `Sized` assertion before that length check and a
  specific split-error match instead of accepting any ValueError. Existing
  assertions remain intact; no cast, ignore or warning suppression was added.
- **Consequence:** Use positional seed arguments for this Generator method,
  as a required API exception to keyword-call style. Narrow generic dataset
  types before operations that require a sized interface.

### 2026-10-06 · Implementation · Configuration stays at orchestration boundaries
- **Context:** Unnumbered maintenance after S3.4b, outside the implementation plan.
- **Observation:** Transform factories, split generation and the DataModule
  accepted config objects, unlike the existing model components. The owner
  approved explicit, required keyword-only inputs for all implementations.
- **Evidence / reasoning:** Config-taking APIs couple reusable implementation
  code to recipe structure and hide which settings each component actually
  needs. CLI/pipeline assembly can extract validated fields without an extra
  factory layer or compatibility wrappers. The 72 related baseline tests passed
  before the API migration.
- **Consequence:** Defaults and strict scalar validation stay in config schemas;
  components keep operational checks. The DataModule still constructs transforms
  and checks native dimensions; direct split generation checks positive sizes
  totaling 50000. Structured artifacts such as `DataSplit` remain domain objects,
  not config. Existing recipes, CLI commands and experiment behavior are unchanged.

### 2026-10-06 · Implementation · Classification loss before MoE composition
- **Context:** S4.1, dense training loss.
- **Observation:** Classification loss consumes raw logits and integer labels
  and returns scalar batch-mean cross-entropy. The owner approved implementing
  this alone, without an unused auxiliary-loss parameter or result container.
- **Evidence / reasoning:** Independent log-sum-exp values, hand-calculated
  probabilities and the analytical logits gradient define the loss contract.
  PyTorch provides the numerically stable calculation and autograd.
- **Consequence:** Compose the MoE auxiliary loss at S6.2, after S5.5 approves
  per-layer aggregation. Dense loss does not resolve the routing contract.

### 2026-10-06 · Library · Single-dimension jaxtyping strings confuse Ruff
- **Context:** S4.1 verification, Ruff 0.16.9.
- **Observation:** Ruff interprets `"B"` inside `Int[Tensor, "B"]` as a
  Python forward reference, reporting an undefined name and removable quotes.
  The existing F722 exemption for shape strings does not cover these errors.
- **Evidence / reasoning:** The lint failure reproduced in an isolated stdin
  check using `Int64` as well. The owner approved a typed private shape constant
  rather than line-specific lint exemptions.
- **Consequence:** Keep the target shape string in a `Final[str]` constant.
  The runtime shape contract stays unchanged; no check is disabled.

### 2026-10-06 · Implementation · Schedule the rates used by optimizer updates
- **Context:** S4.2, linear warmup and cosine decay.
- **Observation:** The owner approved an optimizer-update clock, positive
  first warmup rate and a minimum reached on the final update, rather than
  after training. Without warmup, the first update uses the base rate; a
  one-update schedule uses the minimum. Completed schedules hold the minimum.
- **Evidence / reasoning:** Tests use hand-calculated update-rate sequences
  and analytical AdamW parameter changes, including transition boundaries.
  State restoration is compared with an uninterrupted schedule.
- **Consequence:** Call the scheduler after optimizer updates, not after
  individual accumulated minibatches. Reconstruct its settings before restoring
  optimizer/scheduler state. Epoch-to-update conversion remains S4.4.

### 2026-10-06 · Implementation · Classification metrics weight examples
- **Context:** S4.3, classification LightningModule.
- **Observation:** The owner approved epoch-only loss and fractional top-1
  accuracy, with explicit batch sizes for Lightning's mean reduction. A batch
  of three correct predictions followed by two incorrect predictions must
  produce 3/5 accuracy, not the unweighted batch mean 1/2.
- **Evidence / reasoning:** A real ViT with constant classifier logits makes
  independent loss/accuracy expectations simple. Real Trainer validation/test
  loops check unequal batches, repeated aggregate resets and separate stages.
- **Consequence:** Keep returned training loss differentiable; Lightning can
  detach logged values independently. Optimizer integration remains S4.4.

### 2026-10-06 · Library · Explicit warnings in tiny Lightning step tests
- **Context:** S4.3 tests, before optimizer integration.
- **Observation:** Lightning supports direct step calls but warns when logging
  without an attached Trainer. Tiny zero-worker loaders may also trigger a
  performance advisory on machines with spare CPU capacity.
- **Evidence / reasoning:** Installed Lightning implementations show both
  warning paths. The owner approved asserting the missing-Trainer warning and
  narrowly capturing only the optional low-worker-count advisory.
- **Consequence:** No Trainer, optimizer or logging doubles are needed.
  Integration tests retain errors for unrelated warnings; the advisory handling
  does not apply to production code.
  Initial integration checks also encountered Lightning's unused-GPU advisory
  when the default CPU fixture was selected on the MPS-capable machine. The owner
  approved narrowly capturing that advisory only for explicit CPU selection,
  preserving both the chosen device and the warnings-as-errors policy.

### 2026-10-06 · Library · Lightning uses PyTorch's deprecated LeafSpec
- **Context:** S4.3 real Trainer validation/test integration.
- **Observation:** Lightning's CombinedLoader calls its pytree helper, which
  constructs `torch.utils._pytree.LeafSpec`. PyTorch emits a FutureWarning
  recommending `TreeSpec.is_leaf()`; warnings-as-errors block the evaluation
  loop before it reaches the classification step.
- **Evidence / reasoning:** All three real-loop tests failed at that third-party
  call while 58 related cases passed. The owner approved capturing this exact
  deprecation only from the Lightning/PyTorch pytree utilities in test contexts,
  checking its text, category and source, rather than changing dependencies.
- **Consequence:** No production suppression or global warning exemption.
  Revisit the narrow test allowance when Lightning adopts the current API.

### 2026-10-06 · Implementation · Log TorchMetrics objects for accuracy lifecycle
- **Context:** S4.3 review revision, approved after investigating metric resets.
- **Observation:** The original batch-size-weighted tensor accuracy was correct:
  real evaluation tests verified 3/5 accuracy and independent repeated runs.
  The owner approved independent registered TorchMetrics accuracy objects for
  train, validation and test, logging the objects so Lightning computes and
  resets their state. Loss remains a batch-size-weighted tensor mean.
- **Evidence / reasoning:** A hand-calculated example gives 0.6 with micro
  accuracy but 1/3 with TorchMetrics' default macro averaging. Explicit micro
  averaging preserves global top-1 accuracy. New tests first failed six cases
  on missing metric objects, then check accumulation, stage isolation and empty
  state after real evaluation loops.
- **Consequence:** Declare TorchMetrics directly, set micro averaging and top-1,
  and let Lightning manage resets without manual epoch hooks. The owner approved
  inferring classes from logits: explicit num_classes=1 is rejected by
  TorchMetrics, while inference preserves the existing one-class ViT contract.
  Multi-epoch fit lifecycle tests remain S4.4.

### 2026-10-06 · Library · ty misreads dynamically wrapped TorchMetrics methods
- **Context:** S4.3 TorchMetrics revision, type verification.
- **Observation:** TorchMetrics replaces instance update/compute methods with
  wrapped callables during construction. Ty infers a union including unbound
  base methods, reporting false missing-self errors at six call sites.
- **Evidence / reasoning:** Runtime inspection reports update(preds, target)
  and compute() signatures, without self. All 64 related tests pass. The owner
  approved six line-specific missing-argument exceptions rather than changing
  runtime calls, adding typing wrappers or weakening annotations.
- **Consequence:** Keep the normal TorchMetrics API and all other type rules.
  Revisit these explicit exceptions when dependency method typing is corrected.

### 2026-10-06 · Implementation · Native AdamW optimization and norm clipping
- **Context:** S4.4, dense Lightning optimization integration.
- **Observation:** The owner approved one AdamW group covering all model
  parameters, without bias/normalization exclusions. The module receives
  explicit optimizer and warmup settings. Native Trainer settings own global
  norm clipping and gradient accumulation; no custom optimizer or clipping
  hooks are introduced.
- **Evidence / reasoning:** Tests observe real optimizer hooks and Lightning
  callbacks to check actual update rates and gradients before/after clipping,
  fixed-batch learning and accuracy state across training epochs. Tests first
  failed all six cases because the constructor lacked the new settings.
- **Consequence:** Keep production Trainer argument wiring in S4.6. Defaults
  remain in configuration, not component constructors; all variants use the
  same optimizer, schedule and clipping policy.

### 2026-10-06 · Implementation · Accumulation tails count as optimizer updates
- **Context:** S4.4 optimizer-update accounting.
- **Observation:** Lightning flushes an incomplete accumulation group at each
  epoch end. Three full batches accumulated in groups of two yield two updates.
  The owner approved retaining this policy and describing the batch-size
  product as nominal; the final update can have fewer contributing batches.
- **Evidence / reasoning:** Installed estimated_stepping_batches computes
  ceil(actual_batches / accumulation) per epoch. Integration tests compare
  the actual six rates across three epochs with a hand-calculated sequence.
- **Consequence:** Derive warmup counts from actual Trainer batches, including
  limits, not dataset size. Preserve the same tail policy for every variant.

### 2026-10-06 · Library · Trainer teardown moves the module to CPU
- **Superseded by:** [Risk-based testing policy](#2026-10-13--implementation--risk-based-testing-policy)
  for the learning-test criterion only; the teardown device warning remains.
- **Context:** S4.4 post-training learning check on MPS.
- **Observation:** The single-device strategy tears down by moving the
  LightningModule to CPU. Direct post-fit inference with tensors still on MPS
  therefore fails with an input/weight device mismatch.
- **Evidence / reasoning:** Twenty of 21 MPS integration cases passed; the
  learning check failed on its final forward call, not its loss assertion.
  Installed Strategy.teardown explicitly calls lightning_module.cpu().
  The owner approved moving the module back to the selected test device.
- **Consequence:** Direct inference after Trainer teardown must align model
  and input devices explicitly. The 20-update limit and 50% loss-drop criterion
  remain unchanged.

### 2026-10-06 · Implementation · Native MLflow logging with explicit storage
- **Context:** S4.5, dense training tracking; test runs use temporary local
  SQLite databases and artifact directories, not experiment results.
- **Observation:** The owner approved Lightning's native MLflow logger,
  synchronous metric writes, explicit artifact-location checks and a complete
  JSON configuration artifact. Read-only git commands record HEAD and dirty
  state, including untracked non-ignored files. Native LearningRateMonitor
  sampling follows Trainer cadence rather than promising one record per update.
- **Evidence / reasoning:** Nine tracking cases pass on CPU and MPS. A real
  two-epoch fit compares retrieved loss/accuracy with independent per-example
  log-sum-exp and argmax references, including unequal batches and accumulation.
  LR history agrees with rates observed before optimizer updates. Successful
  fits finish their runs; a real model-input error marks its run failed.
  The 63-case training suite passes on CPU. A focused retrieval check preserves
  a 416-character configuration value and verifies relative paths, spaces and
  canonical macOS symlink resolution.
- **Consequence:** Full configuration is retrieved by run ID and
  `config/resolved.json`, not reconstructed from flattened parameter strings.
  Experiments cannot silently reuse another artifact location. CLI wiring and
  checkpoint artifacts remain later steps; no official test data is used.

### 2026-10-06 · Library · Native JSON alias for checked tracking payloads
- **Context:** S4.5 public payload typing and test collection.
- **Observation:** Pydantic's JsonValue is a typing_extensions.TypeAliasType.
  Beartype 0.22.9 fails while decorating this alias on Python 3.14, asserting
  that it is not a native PEP 695 alias. A native recursive alias covering the
  same JSON primitives, lists and dictionaries works with the runtime hook.
  Ty also flags MLflow's conditional MlflowClient re-export as possibly absent.
- **Evidence / reasoning:** The first run failed on the missing tracking
  module. After implementation, collection failed inside beartype before any
  tests ran. A focused runtime probe confirmed the native alias works; tests
  then collected. Importing MlflowClient from its defining public module
  resolves the type diagnostic without ignores.
- **Consequence:** The owner approved the native JsonValue alias in the
  tracking module. Runtime checking remains enabled and no dependency or
  suppression is introduced. Trainer logging cadence is passed through its
  constructor, not assigned as an undeclared attribute.

### 2026-10-06 · Library · MLflow SQLite initialization uses deprecated noload
- **Context:** S4.5 real SQLite integration; MLflow 3.16.1, SQLAlchemy 2.1.1.
- **Observation:** MLflow's SqlMCPAccessEndpoint relationship uses
  `lazy="noload"`. SQLAlchemy emits SADeprecationWarning while MLflow initializes
  its models through `sql_trace_metrics_utils`; warnings-as-errors interrupts
  mapper initialization and causes subsequent initialization errors.
- **Evidence / reasoning:** Six tracking cases failed and three invalid-input
  cases passed. A temporary SQLite probe identified the exact warning text,
  category and MLflow source. The owner approved a tracking-test-only capture
  that asserts all three, after which all nine cases pass on both devices.
- **Consequence:** No production warning suppression, global filter or
  dependency change. Unrelated warnings still fail. Revisit the narrow
  compatibility allowance when MLflow removes the deprecated relationship
  strategy.

### 2026-10-06 · Implementation · YAML execution controls before CLI assembly
- **Context:** S4.6a, the approved configuration half of the S4.6 split.
- **Observation:** The owner approved separate configuration and entry-point
  steps. Runtime settings explicitly select CPU/MPS/CUDA, keep float32 precision,
  define logging cadence and optionally cap training/validation batches per
  epoch. Defaults use CPU, cadence 50 and all batches. Paths stay explicit
  CLI/Task inputs; there is no automatic device choice or hidden smoke override.
- **Evidence / reasoning:** Tests first failed to import the missing runtime
  schema. The 58 new runtime cases check defaults, strict types, boundaries,
  rejected settings and JSON Schema descriptions/constraints. Composition and
  loader tests preserve old model/data/optimizer expectations, add independent
  runtime defaults and round-trip both default and nondefault settings.
  All 505 selected configuration and existing local-tracking regression cases
  pass, with 100% statement coverage of configuration code. Lint, formatting
  and type checks pass. No downloaded data or experiment training is used.
- **Consequence:** A loaded recipe now includes runtime settings in its resolved
  configuration, while old partial recipes still load. Device availability,
  basic seeding and Trainer wiring remain S4.6b. Batch caps do not adjust epochs,
  warmup or the persisted split; compared variants keep the same budget.

### 2026-10-06 · Library · Strict pytest IDs distinguish strings from integers
- **Context:** S4.6a invalid-precision parametrization.
- **Observation:** String `"32"` and integer `32` produce the same default
  pytest parameter ID. The project's strict parametrization-ID checking rejects
  that collision at collection.
- **Evidence / reasoning:** After the runtime schema was added, collection
  stopped on the two IDs. The owner approved explicit descriptive IDs, leaving
  the values and validation assertions unchanged; the selected suite then passed.
- **Consequence:** Give distinct IDs to differently typed inputs that stringify
  identically, rather than dropping a case or relaxing strict pytest settings.

### 2026-10-06 · Implementation · Dense CLI with protected final checkpoints
- **Context:** S4.6b, training orchestration and Task wiring.
- **Observation:** The owner approved explicit CLI stage paths, YAML-only
  numerical settings, seeding before device-local model initialization and
  native final-epoch checkpoint saving within fit. Existing outputs and
  symlinks are rejected before tracking starts. Task training verifies data
  without downloading and depends on explicit split generation.
- **Evidence / reasoning:** Tests first failed on the missing entry-point
  module. Offline CLI integration uses the approved real tiny CIFAR-format
  verification files and lazy FakeData constructor boundary, leaving the
  DataModule, model, optimizer, Trainer, tracking and checkpoint code real.
  Two epochs with three training batches and accumulation two produce four
  updates; observed post-update gradient norms stay below 0.010001 for the
  configured 0.01 threshold. Initial weights match the seeded reference,
  parameters change, and the final checkpoint reloads with matching logits.
  Retrieved config and train/validation/LR metrics match the run contract;
  no official-test dataset is constructed. All 81 training/pipeline regression
  cases pass on CPU; all five entry-point cases pass on MPS. Quality checks,
  module help and focused output/device preflight probes also pass.
- **Consequence:** A final checkpoint is not a best-validation checkpoint.
  Failed runs may retain a completed epoch's output, so retries require a new
  path. Task checksums never bypass overwrite protection. Checkpoint uploads,
  successful real-data Task freshness and final evaluation remain later work.

### 2026-10-06 · Library · Warning collectors need one owner per integration scope
- **Context:** S4.6b CLI integration test harness.
- **Observation:** Nested warnings.catch_warnings collectors route all recorded
  warnings to the innermost collector, even when an outer scope configured
  the filter. The existing loader advisory collector therefore captured the
  separately approved SQLAlchemy warning and rejected its category.
- **Evidence / reasoning:** Training and checkpoint saving completed, but the
  test failed while leaving its warning context. The owner approved combining
  the existing exact warning permissions and assertions in the CLI handler;
  no additional warning category or global filter was allowed.
- **Consequence:** Compose integration warning handling in a single collector.
  The owner also approved the directly related Task-listing expectation update,
  an unambiguous checkpoint test variable, and earlier post-teardown device
  alignment for MPS comparisons. Inputs and learning/reload assertions remain
  unchanged.

### 2026-10-06 · Implementation · Bounded real-data dense smoke verification
- **Context:** S4.7, recipe [dense_smoke.yaml](configs/dense_smoke.yaml),
  commit `6f9ae74fde99ac8f158a74304e489eea6e99cc75` with uncommitted recipe
  and documentation changes (`git_dirty=true`), MLflow run
  `d3012f1d371d44318acea1b1890c2d06` in experiment `dense-smoke`.
- **Observation:** The production `task train` path completed on MPS with the
  full dense backbone and existing checksum-verified CIFAR-100 files. Two
  epochs, batch size two, three training batches and two validation batches
  per epoch, and accumulation one produced exactly six optimizer updates:
  12 training-image and eight validation-image presentations. The final
  checkpoint records epoch one and global step six; 80 parameter tensors
  differ from the independently reconstructed seeded initialization.
- **Evidence / reasoning:** Reloading the checkpoint produced finite logits
  of shape `(2, 100)`. MLflow reports `FINISHED`, exactly matching resolved
  config and git provenance, two finite records for each train/validation
  loss and accuracy metric, and six LR records matching the approved
  warmup/cosine formula. The initial verification probe incorrectly assumed
  an extra peak-rate decay update; correcting it against the specification
  required no scheduler or test changes. Repeating the unchanged Task skipped
  training. A temporary recipe with seed two was explicitly rejected at the
  existing checkpoint. Both checks preserved its SHA-256 and modification
  time and left exactly one MLflow run. The temporary recipe was removed.
- **Consequence:** This single-seed smoke run verifies integration, not model
  quality; any accuracy interpretation would be preliminary and uninformative
  at this budget. No dataset download, official-test evaluation, second
  training run or checkpoint upload was needed. The explicit split,
  checkpoint and tracking store remain local and gitignored; full experiments
  and final evaluation are still owner-launched work.

### 2026-10-06 · Implementation · Current contracts instead of documentation history
- **Context:** Unnumbered documentation maintenance after S4.7.
- **Observation:** The specification describes the current approved contracts;
  the README provides setup and Task-based usage. Completed-step approval
  chronology and repeated verification narratives are not current requirements.
  Future requirements, open decisions and narrow testing permissions remain
  explicit in the specification.
- **Evidence / reasoning:** Completed S4.6b wiring was still described as future
  work in the README, and its design choices remained labelled open in the plan.
  Existing entries here already preserve decision rationale and library gotchas.
- **Consequence:** Keep implemented contracts in present tense and record history
  here without duplicating it in onboarding or the specification. Documentation
  cleanup does not change behavior, resolve future choices or advance plan steps.

### 2026-10-06 · Error · Finalize runs when tracking initialization fails
- **Context:** Unnumbered maintenance addressing PR #6 tracking feedback.
- **Observation:** Configuration upload and native logger construction occur
  after MLflow creates a run but before Lightning owns its finalization.
  Exceptions in that interval left the persisted run marked `RUNNING`.
- **Evidence / reasoning:** Four regression cases using real temporary SQLite
  storage first failed: upload/constructor failures retained `RUNNING`, and
  injected termination failures produced no cleanup error report. The owner
  approved failure injection only at these three dependency boundaries.
  After the fix, all 18 tracking and entry-point cases pass on CPU, with
  100% statement coverage of the tracking module.
- **Consequence:** Protect post-creation initialization, terminate failed runs
  as `FAILED` and re-raise the original exception. If termination itself fails,
  log that failure with the run ID without masking the initialization error.
  Successful initialization and Lightning fit finalization remain unchanged.

### 2026-10-06 · Architecture · Raw top-1 gates, initially without router noise
- **Context:** S5.1 Plan gate.
- **Observation:** The owner approved raw selected softmax probabilities as
  top-1 gates, no router noise initially, and future noisy-routing work.
- **Evidence / reasoning:** Weighting the selected expert output by its
  probability gives task loss a differentiable path to the router without
  differentiating discrete selection. Normalizing the sole selected gate to
  one would remove that path and require another router-training source.
  Starting without noise keeps the initial routing contract deterministic.
- **Consequence:** Identical experts produce `p_selected * DenseFFN(x)`, not
  exact dense equivalence. Task-loss and auxiliary-loss gradients need separate
  tests. Noisy routing requires a later approved distribution, magnitude and
  train/evaluation policy; it is not implemented in S5.1.

### 2026-10-06 · Architecture · Expert bank reuses registered FFN modules
- **Context:** S5.2 Plan gate.
- **Observation:** The owner approved an `ExpertBank` subclass of
  `nn.ModuleList`, containing independently constructed `DenseFFN` experts.
- **Evidence / reasoning:** Standard indexing already provides expert access,
  while PyTorch handles parameter registration, device movement, train/eval
  propagation and state dictionaries. A separate forwarding wrapper would
  only delegate to the selected FFN.
- **Consequence:** Call experts as `bank[expert_index](x=...)`. Expert width
  comes from `expert_hidden_dim`; parameters are neither copied nor reseeded
  internally. Token dispatch and combination remain S5.3.

### 2026-10-06 · Implementation · Gather and scatter uncapped top-1 tokens
- **Context:** S5.3 Plan gate.
- **Observation:** The owner approved grouping flattened batch tokens by
  selected expert, executing only nonempty expert groups, applying raw gates
  and restoring original token positions.
- **Evidence / reasoning:** An expert-level loop avoids per-token execution
  while preserving the existing FFN interface by adding a singleton batch
  dimension to each group. A per-token reference and analytical router
  derivatives independently specify the output and backward contracts.
- **Consequence:** Every token is processed once, with no capacity limit.
  Unused experts receive no task-loss gradients; router gradients flow
  through the selected gate. Capacity handling remains S5.4.

### 2026-10-06 · Library · Analytical derivatives need numeric indicators
- **Context:** S5.3 analytical task-loss router-gradient test.
- **Observation:** PyTorch rejects subtraction involving a boolean tensor,
  even when the other operand is floating-point.
- **Evidence / reasoning:** The first model test run passed 159 cases but
  failed on the boolean selection mask in `delta_ej - p_j`. The owner approved
  converting the mask to the probabilities' dtype and requested an explanatory
  test comment. Expected values and assertions remained unchanged.
- **Consequence:** Use floating-point 0/1 indicators in the derivative formula.
  All 160 model cases pass on CPU, and all 25 MoE cases pass on MPS.

### 2026-10-06 · Architecture · Confidence-ranked capacity with zero overflow
- **Context:** S5.4 Plan gate.
- **Observation:** The owner approved highest-gate retention per expert,
  earliest flattened-position tie breaking and zero FFN output for overflow.
  Capacity applies in training and evaluation. Future rerouting is desired.
- **Evidence / reasoning:** Confidence ranking prioritizes stronger router
  assignments rather than earlier tokens except on exact ties. Zero output
  skips only the expert transformation, not the surrounding residual or token.
  Rerouting would change preferred-expert selection and require new allocation
  and gate-weighting decisions.
- **Consequence:** Retain at most `ceil(T / E * capacity_factor)` tokens per
  expert without gate renormalization. Existing no-dropping tests explicitly
  use factor E, giving capacity T. Rerouting remains separately approved
  future work; auxiliary-loss treatment of overflow remains S5.5.

### 2026-10-06 · Architecture · Balance requested load and average layer losses
- **Context:** S5.5 Plan gate.
- **Observation:** The owner approved balancing statistics over all
  pre-capacity assignments, including overflow, and mean aggregation across
  MoE layers before applying the auxiliary weight once.
- **Evidence / reasoning:** Capacity clipping can conceal requested-load
  imbalance if statistics only describe retained tokens. Including overflow
  also gives those tokens an auxiliary router-gradient path. Averaging layer
  losses avoids scaling the regularization coefficient with model depth.
- **Consequence:** The stateless per-layer function computes
  `E * sum_i(f_i * P_i)` without differentiating assignment counts. S6.2
  averages layer losses and composes them with classification loss; no router
  state storage or training wiring is added in S5.5.

### 2026-10-06 · Library · one_hot runtime and stub keyword mismatch
- **Context:** S5.5 load-balancing implementation.
- **Observation:** `torch.nn.functional.one_hot` accepts `input` at runtime,
  but the installed PyTorch type stub names the first parameter `tensor`.
  The runtime rejects `tensor=...`; ty rejects `input=...`.
- **Evidence / reasoning:** All 199 CPU model cases passed with `input=...`,
  while ty reported two keyword diagnostics. A focused runtime probe with
  `tensor=...` raised `TypeError`. The owner approved a positional exception
  for this argument only, retaining explicit `num_classes`.
- **Consequence:** Use a positional first argument with an explanatory
  comment, without casts, ignores or changes to the approved tests.

### 2026-10-06 · Library · Validate indices before MPS one-hot scatter
- **Context:** S5.5 invalid-index tests on MPS.
- **Observation:** The 19 valid/error-shape cases passed, but one-hot encoding
  of indices -1 and E did not raise inside the two invalid-index tests. The
  process then aborted during MPS cleanup with an out-of-bounds scatter error.
- **Evidence / reasoning:** The same invalid-index tests passed on CPU.
  MPS reported its asynchronous kernel error at shutdown rather than as a
  catchable exception at the one-hot call. The owner approved an explicit
  range check before launching that operation, with unchanged tests.
- **Consequence:** Invalid indices raise `RuntimeError` consistently.
  Checking the boolean reduction with `.item()` adds one device
  synchronization per loss call, an approved correctness trade-off.

### 2026-10-07 · Architecture · ViT owns dense and MoE FFN construction
- **Context:** S6.1 Plan gate and implementation.
- **Observation:** The owner chose explicit primitive MoE settings in ViT
  rather than injecting a sequence of preconstructed FFNs. All three settings
  (`num_experts`, `expert_hidden_dim`, `capacity_factor`) supplied select fresh
  top-1 MoE FFNs in every block; all None preserve dense construction.
  Partial combinations raise an explicit error.
- **Evidence / reasoning:** Keeping complete model construction in ViT is
  easier to follow for this small project and limits construction to uniform
  dense or MoE architectures. The entry point interprets validated config and
  passes primitive settings, not a config object. Dense initialization order
  remains unchanged; expert width is explicit, not the dense-reference width.
- **Consequence:** Unsupported top-k values fail before execution/tracking.
  S6.1 training remains classification-only; auxiliary-loss composition is
  S6.2, and routing metrics are S6.3/S6.4. This intermediate support is not
  permission to launch the planned comparison experiments.

### 2026-10-07 · Library · Compare resolved tensor devices in tests
- **Context:** S6.1 MPS verification.
- **Observation:** The device fixture returns `torch.device("mps")`, while
  tensors and parameters created on it report `torch.device("mps:0")`.
  These device objects compare unequal despite selecting the same backend.
- **Evidence / reasoning:** The first MPS run passed reference-gradient and
  CLI training tests but failed four cases at the new direct fixture-device
  comparisons. The owner approved comparing against the input tensor's
  resolved device instead.
- **Consequence:** Check exact device/index equality against a real tensor
  allocated on the fixture, not just the device type. No production behavior,
  numerical expectations or tolerances changed.

### 2026-10-07 · Architecture · Explicit auxiliary returns and training-only loss
- **Context:** S6.2 Plan gate and implementation.
- **Observation:** The owner selected explicit `forward_with_aux_loss` methods
  through MoEFFN, TransformerBlock and ViT instead of scoped router hooks or
  cached losses. ViT averages layer losses; training applies the configured
  weight once. Validation/test remain cross-entropy only.
- **Evidence / reasoning:** Explicit returns make the differentiable data
  flow visible and avoid retained computation graphs, stale-batch state and
  hook lifecycle management. Shared execution uses the same routing decisions,
  includes overflow in the loss and does not execute routers/experts twice.
  Separate evaluation cross-entropy preserves dense/MoE comparability.
- **Consequence:** Ordinary forwards remain tensor-only. Zero weight skips
  auxiliary computation. Enabled MoE training logs classification loss and
  unweighted mean auxiliary loss beside the total objective; per-layer routing
  metrics remain S6.3/S6.4. Reference tests use a tensor-zero start for Python
  sum, as approved by the owner, to avoid ty inferring a Tensor/integer union.

### 2026-10-07 · Library · Lightning fit teardown moves callback metrics to CPU
- **Context:** S6.2 sample-weighted training-metric test on MPS.
- **Observation:** After fit, the retrieved callback-metric tensors were on
  CPU even though training ran on MPS. Comparing them directly with expected
  tensors allocated on the MPS fixture failed the device check.
- **Evidence / reasoning:** The first affected-suite MPS run passed 129 cases
  and failed only that comparison. The owner approved moving retrieved metric
  tensors to the device fixture before comparison.
- **Consequence:** Keep expected tensors on the fixture and normalize the
  returned metric device explicitly. Do not disable device checks, change
  numerical tolerances or change production logging.

### 2026-10-07 · Architecture · Explicit routing metrics from actual dispatch
- **Context:** S6.3 Plan gate and implementation.
- **Observation:** The owner approved explicit metrics-forward methods returning
  detached per-layer metrics beside the differentiable auxiliary loss. Load
  fractions and mean probabilities include pre-capacity assignments; entropy
  is the mean per-token natural-log entropy. Dropped tokens are a scalar count,
  and capacity overflow is a rejected-assignment count per expert.
- **Evidence / reasoning:** Pre-capacity fractions agree with the balancing
  objective; exact rejection counts are collected inside dispatch rather than
  inferred from zero-valued expert outputs. Token count and capacity metadata
  preserve denominators for subsequent logging decisions. Explicit returns
  avoid stale-batch state, cached computation graphs and repeated routing.
- **Consequence:** Ordinary and auxiliary-only forwards remain unchanged.
  Metrics include CLS and overflow and are available in train/eval modes.
  S6.4 retains approval of stage coverage, logging names and epoch aggregation;
  top-2 semantics remain S6.5 work.

### 2026-10-07 · Architecture · Token-weighted routing diagnostics in MLflow
- **Context:** S6.4 Plan gate and implementation.
- **Observation:** The owner approved epoch-only per-layer routing metrics for
  train, validation and explicitly invoked test, using zero-based layer/expert
  names. Fractions, probabilities, entropy and auxiliary loss use token-weighted
  means; dropped-token and per-expert overflow counts use sums.
- **Evidence / reasoning:** Unequal final batches need their actual routed-token
  denominator, including CLS and overflow. Summing rejection counts preserves
  S6.3 definitions. Averaging forward-level auxiliary losses is not equivalent
  to recomputing balancing loss from pooled epoch distributions.
- **Consequence:** All MoE classification steps use the metrics-forward path
  once. Zero auxiliary weight still computes diagnostics, superseding S6.2's
  computation bypass; only positive-weight training adds auxiliary loss to the
  objective. Dense steps keep ordinary forward and no routing metric names.
  Lightning owns epoch aggregation/reset; no additional routing cache or
  tracking backend is introduced. Official-test orchestration remains S7.3.

### 2026-10-07 · Library · Lightning reductions require floating-point counts
- **Context:** S6.4 targeted logging tests.
- **Observation:** Logging int64 dispatch counts through `self.log` with epoch
  reduction emits a UserWarning before Lightning converts them to float32.
  The strict warning policy therefore rejected the initial implementation.
- **Evidence / reasoning:** Real Trainer/SQLite tests failed on
  `tokens_dropped` and `capacity_overflow`; direct floating-point conversion
  before logging uses Lightning's expected reduction input without filtering
  the warning or changing count-versus-rate semantics.
- **Consequence:** RoutingMetrics keeps int64 counts. Only the scalar logging
  boundary converts them to the entropy tensor's floating-point dtype.
  Epoch sums remain counts; no warning suppression is added.

### 2026-10-07 · Architecture · Parameterized raw-gated top-k routing
- **Context:** S6.5 Plan gate; the owner expanded top-2 to every configured
  `1 <= top_k <= num_experts`.
- **Observation:** The approved output sums raw-gated retained assignments,
  without renormalization or rerouting. Capacity scales with requested work:
  `ceil(top_k * T / E * capacity_factor)`. All selection ranks compete by raw
  probability; exact ties favor original token order. Requested fractions
  divide counts by `top_k * T`, preserving balanced auxiliary loss of one.
- **Evidence / reasoning:** Raw gates preserve the top-1 interpretation.
  Scaling capacity avoids imposing a different capacity-to-work ratio on
  top-2. Independent per-token output/backward references and hand-calculated
  distributions check intermediate K and K=E as well as top-2 overflow.
- **Consequence:** Top1Router keeps its public shapes and projection keys
  while sharing routing with TopKRouter. A token can retain some assignments;
  `tokens_dropped` counts only tokens with none, whereas `capacity_overflow`
  counts rejected assignments. At K=E, auxiliary loss is identically one and
  gives no router gradient; task-loss gradients remain a separate concern.

### 2026-10-07 · Library · ExpertBank slicing invokes its constructor
- **Context:** S6.5 tests for identical and selectively trained experts.
- **Observation:** ModuleList slicing constructs `self.__class__(modules)`.
  ExpertBank's explicit keyword-only constructor cannot accept that list,
  so slicing raises TypeError even though ordinary integer indexing works.
- **Evidence / reasoning:** Four new cases failed at bank slices before
  reaching their assertions. The owner approved replacing the slices with
  explicit integer indexing, without changing expectations.
- **Consequence:** Tests use the bank's supported integer-index interface.
  Production slicing behavior was not changed as part of routing integration.

### 2026-10-07 · Error · Annotation hooks can mask production rank-validation gaps
- **Context:** PR #8 review-comment maintenance.
- **Observation:** The balancing loss checked only the first two dimensions,
  accepting rank-4 indices and rank-2/rank-4 probabilities outside pytest's
  annotation hook. Malformed inputs could return plausible scalar losses.
- **Evidence / reasoning:** A direct production call returned 1.0 for rank-4
  indices and for rank-2 probabilities. Six subprocess regression cases
  failed before the fix; subprocesses exercise the real public function
  without pytest's test-only annotation hook and use the selected test device.
- **Consequence:** Validate probability rank 3 and index rank 2 or 3 before
  shape checks and flattening. Valid top-1/top-k formulas remain unchanged;
  annotation checks alone do not verify production input validation.

### 2026-10-07 · Library · Warning-only determinism preserves MPS MoE training
- **Context:** S7.1 planning, seed-67 replay tests and MPS investigation.
- **Observation:** Strict deterministic execution passed the tiny CPU replay
  checks and dense MPS replay, but MPS MoE failed at
  `index_put_with_accumulate_mps`. Isolated backward probes also exposed
  unsupported deterministic `index_select`/advanced indexing and top-k gather's
  `scatter_reduce_mps`. The owner approved warning-only determinism instead of
  routing changes or CPU indexing transfers.
- **Evidence / reasoning:** Lightning's installed implementation maps
  `deterministic="warn"` to
  `torch.use_deterministic_algorithms(True, warn_only=True)`. Real MPS MoE
  forward/backward probes completed in that mode and emitted the named
  UserWarnings. Revised warning-only policy tests first failed in all three
  CPU model cases. Verification then passed 41 related CPU cases and 37 MPS
  cases, with only the two approved MPS MoE replay cases expected failures.
  Native row-selection/scatter alternatives and complete CPU
  indexing round-trips worked in isolated probes, but moving only accumulation
  to CPU still failed during MPS indexing backward; neither alternative was
  implemented or benchmarked end-to-end.
- **Consequence:** Training requests deterministic implementations with cuDNN
  benchmarking disabled, without suppressing unsupported-operation warnings.
  Exact MPS MoE replay is not guaranteed; only its exact-replay tests are
  expected failures without execution. Ordinary MPS MoE integration tests
  remain active with narrowly asserted warning text/category/source. Replay
  checks use seed 67; final comparison seeds remain 1, 2, 3. No routing or
  checkpoint-selection contract changed.

### 2026-10-07 · Library · Best-validation checkpoint selection without stale last
- **Context:** S7.2; owner reported stale `save_last=True` checkpoints in an
  earlier project and requested checks of native Lightning behavior.
- **Observation:** The installed Lightning 2.6.6 callback updates `last` at
  epoch/validation end only if a checkpoint was saved at that global step
  (or `save_last="link"` has a previous checkpoint). It is not an independent
  final-epoch guarantee. S7.2 instead uses `val_accuracy`, maximization,
  top-1 retention and explicit validation-end saving, with `save_last=False`.
  Strict improvement replaces the same explicit output; ties retain the
  earliest best epoch. Native `log_model=True` uploads that retained file
  during finalization, with score/settings metadata, before run completion.
- **Evidence / reasoning:** Read the installed callback/logger implementation.
  Twelve bounded dense/top-1/top-2 CLI cases independently count validation
  accuracy for worsening, improving-then-worsening and tied histories; real
  classifier logits deliberately disagree with loss-based selection.
  Before implementation all twelve saved epoch 2 rather than expected epoch
  0 or 1; the thirteenth tracking case could not retrieve an artifact.
  After implementation all thirteen passed. Related verification passed
  122 CPU cases and 43 MPS cases; only the two existing S7.1 MoE exact-replay
  cases were expected failures. Saved model, optimizer and scheduler state
  match independently captured selected-epoch state exactly, and retrieved
  artifact bytes match the local output.
- **Consequence:** Select by checkpoint contents and validation history, not
  filename or native aliases such as `latest`. Training still completes its
  budget; the saved epoch/global step can be earlier. Existing final-epoch
  smoke artifacts remain unchanged. For exact checkpoint-state comparisons,
  preserve original tensor placement: blanket MPS remapping incorrectly
  moves AdamW's normally CPU-resident scalar step counter. Separate reload
  checks still verify inference on the requested device.

### 2026-10-07 · Implementation · Final evaluation reserves the source run
- **Context:** S7.3; approved separate evaluation stage and linked MLflow run.
- **Observation:** Evaluation uses the successful source run's resolved config
  and verified best-validation checkpoint, not a new recipe or final in-memory
  weights. Before inference, the source receives an `evaluation_run_id`
  reservation. Later failures keep that reservation and mark the child failed;
  automatic retries could expose the test set repeatedly and are not allowed.
- **Evidence / reasoning:** Twenty-three initial evaluation/Task cases failed
  because their interfaces were absent; three additional test-only split cases
  failed at the constructor annotation. The final affected suite passed 107
  CPU cases and six selected MPS cases. Twenty-seven new cases cover independent
  classification/routing expectations, exact selected weights, all 10000
  synthetic examples in batches 4096/4096/1808, linked results/provenance,
  invalid preflight, failed result writes, repeat prevention and forced Task
  no-overwrite protection. Approved test-harness repairs preserve values and
  assertions; model-state comparisons normalize placement only, not values.
- **Consequence:** Test-only data setup accepts an explicit None split path;
  fit/validate reject it. Tracking finalization happens after metric, artifact
  and local JSON writes, not at Lightning test-loop completion. Inspect run
  status as well as files. The reservation assumes sequential single-owner
  execution, not atomic concurrent launches. No official-test evaluation,
  dataset download, dependency change or full training ran in this step.

### 2026-10-07 · Library · Native selection metadata omits epoch cadence
- **Context:** S7.3 checkpoint-artifact verification with Lightning 2.6.6.
- **Observation:** Native MLflow metadata contains monitor, mode, save_last,
  save_top_k, save_weights_only and `_every_n_train_steps`, but omits the
  logger's requested `_every_n_val_epochs` attribute in this version.
- **Evidence / reasoning:** Read the installed logger and actual metadata
  from a real temporary training run. Requiring the absent field rejected all
  valid evaluation fixtures. Selection checks instead use the available
  metadata, checkpoint callback state and complete epoch validation history,
  retaining the earliest maximum and matching its epoch/global step.
- **Consequence:** Do not invent missing native metadata or rely on aliases
  such as latest. Model weights load strictly from the verified artifact;
  optimizer/scheduler states are retained in the source but not restored for
  inference. Ordinary MPS MoE evaluation still visibly warns about unsupported
  deterministic indexing; tests assert the existing warning, not exact replay.

### 2026-10-07 · Library · Task freshness must exclude its mutable database
- **Context:** S7.3 evaluate task, with an approved freshness correction.
- **Observation:** Task stores source checksums from before command execution.
  A stage that changes a checksum source reruns on the next unchanged call.
  Evaluation necessarily changes its tracking database.
- **Evidence / reasoning:** A real Task probe changed its own source: first
  and second calls executed, while the third skipped. Removing the mutable
  input and using identity labels made the second identical call skip and a
  different identity execute. Native `sha256sum` templates support bounded
  labels; plain path labels become checksum filenames and can be too long.
- **Consequence:** The database remains an explicit evaluation CLI input but
  is not a Task checksum source. Immutable dataset/code/toolchain files are.
  A hash of quoted run ID, checkpoint artifact, output and tracking directory
  separates stage freshness keys without delimiter ambiguity or long filenames.
  Freshness never replaces reservation/no-overwrite checks on forced execution.

### 2026-10-07 · Implementation · Explicit recipes for the comparison seeds
- **Context:** S7.4; approved documentation-only experiment launch guide.
- **Observation:** The six complete comparison recipes contain seed 1.
  The owner approved manually preparing standalone copies for seeds 2 and 3,
  changing only the run seed and optionally the descriptive name, rather than
  adding twelve tracked recipes or introducing generation/override machinery.
- **Evidence / reasoning:** The existing training interface reads numerical
  settings from one YAML recipe and receives stage paths explicitly.
  Evaluation uses the source run's resolved config and verified native artifact.
  A seed in an output directory name cannot change the configured seed.
- **Consequence:** Document explicit per-variant inputs, shared split seed 42,
  consistent devices/settings and distinct per-seed outputs. Preserve recipes
  and run IDs with experiment records. The final comparison requires 18
  successful train/evaluate pairs; launch documentation neither executes that
  comparison nor automates aggregation or additional compute measurements.

### 2026-10-07 · Error · Evaluation source preflight must verify source identity
- **Context:** Approved maintenance addressing both review comments on PR #9.
- **Observation:** Two validation records at the same MLflow step satisfied
  the epoch-count check and authorized evaluation with a missing epoch.
  The public tracking helper also accepted a finished evaluation child as
  a training source, allowing nested evaluation reservations.
- **Evidence / reasoning:** Regressions used real temporary MLflow storage,
  a two-record duplicate-step history and a finished linked evaluation child.
  Both initially failed with `DID NOT RAISE ValueError`. After the guards were
  added, all 42 evaluation/tracking CPU cases passed.
- **Consequence:** Sorted validation steps must be strictly increasing.
  Both the CLI and tracking helper reject sources carrying `source_run_id`.
  Rejection precedes inference, child-run creation and source reservation;
  valid training sources and the sequential single-owner policy are unchanged.

### 2026-10-07 · Library · Native Lightning terminal feedback uses Rich
- **Context:** Approved maintenance enabling training progress and model summaries.
- **Observation:** With Rich available, the installed Lightning version chooses
  `RichProgressBar` and `RichModelSummary` for its native callbacks.
  Captured non-interactive CLI output retains the final progress snapshot,
  rather than every intermediate training and validation bar.
- **Evidence / reasoning:** The native callback connector selects Rich when
  available. Tiny dense and MoE CLI runs emit `Epoch 1/1` with `3/3` completed
  batches; the Rich summary prints to the console rather than the logger.
- **Consequence:** Enable both Trainer flags without custom callbacks or new
  dependencies. CLI tests check the final completed epoch and printed summary,
  not tqdm-specific percentages or transient validation bars. MLflow metrics
  retain their epoch-only logging contract.

### 2026-10-07 · Library · Ctrl+C needs explicit MLflow interruption status
- **Context:** Approved maintenance distinguishing intentional training stops.
- **Observation:** Lightning catches `KeyboardInterrupt`, calls exception
  callbacks, finalizes loggers with `"failed"` and exits with code 1.
  Native MLflow logging therefore records Ctrl+C as `FAILED`, despite graceful
  teardown. MLflow's intentional-stop status is `KILLED`.
- **Evidence / reasoning:** Installed Lightning interruption/finalization code
  and two tiny real-training regressions, before and after the first validation
  checkpoint. Both initially recorded `FAILED`; both now record `KILLED`.
  The completed checkpoint remains byte-identical when retrieved from MLflow.
- **Consequence:** A callback identifies `KeyboardInterrupt` before logger
  finalization; a small native-logger subclass translates only interrupted
  failures to `KILLED`. Native checkpoint uploads and nonzero exit remain.
  Successful runs and ordinary errors retain their original statuses.

### 2026-10-11 · Implementation · Current contracts, not decision chronology
- **Context:** Approved documentation maintenance outside the numbered plan.
- **Observation:** The specification and README repeated implemented contracts,
  while implemented routing still appeared under future/open decisions.
- **Evidence / reasoning:** All numbered steps are complete. The owner approved
  consolidating current behavior in the authoritative specification and keeping
  the README as a concise setup/launch guide, without changing requirements.
- **Consequence:** Completed-stage sections describe current contracts; future
  comparison work and unresolved noisy-routing/rerouting choices stay separate.
  Signatures live in source documentation, chronology in this log and the plan.
  Future edits preserve this boundary instead of appending superseded proposals.

### 2026-10-11 · Implementation · Original checkpoint paths and Task freshness
- **Context:** Approved shared-defaults and evaluation-output maintenance.
- **Observation:** Native checkpoint metadata records the original filename,
  not its directory. The saved validation callback's best_model_path retains
  the original directory even when the local checkpoint no longer exists.
- **Evidence / reasoning:** Real local MLflow artifacts and regression tests
  establish output precedence, missing-original inference, symlink containment,
  and stable path-dependent Task labels. Task-local defaults must explicitly
  preserve incoming values; otherwise they shadow explicit Task CLI variables.
- **Consequence:** Resolve inferred output read-only from the validated saved
  callback before Task checksum freshness. Keep the resolved output in both
  the label and generated-file tracking, and permit resolution after reservation.
  Reject inferred paths escaping current repository/models; explicit overrides
  retain their existing behavior. No run-ID or recipe-name directory fallback.

### 2026-10-11 · Error · Evaluation scratch and inferred symlink correction
- **Context:** Approved PR #12 review fixes to evaluation-output maintenance.
- **Observation:** Placing downloaded-artifact scratch inside the repository
  introduced untracked files while evaluation recorded git provenance.
  Returning the canonical inferred output also hid a dangling test.json
  symlink whose target remained inside models.
- **Evidence / reasoning:** Real synthetic training/evaluation regressions
  failed before the fixes: git status changed during inference, and the
  dangling symlink bypassed the FileExistsError preflight check. Read-only
  git status comparisons work even when the repository is already dirty.
- **Consequence:** Use the system temporary-directory location outside the
  repository. Canonicalize only for containment checks, then retain the
  inferred destination so existing symlinks are rejected before reservation.
  Output precedence, containment, once-only evaluation and no-overwrite
  behavior remain unchanged.

### 2026-10-11 · Architecture · Approximate CIFAR-oriented alignment boundary
- **Context:** S8.1, approved scope for Phase 8 before feature implementation.
- **Observation:** The owner approved approximate alignment, retaining native
  inputs/patches, held-out validation, standard attention scaling, the one-GELU
  FFN, current initialization, configured clipping, float32, the update-indexed
  schedule and existing MoE contracts. Candidate settings remain separate
  decisions; existing defaults, recipes and historical runs stay intact.
- **Evidence / reasoning:** Inspection of
  [ViT-CIFAR at ab9043e](https://github.com/omihub777/ViT-CIFAR/tree/ab9043ea44cfe8311d30295fc0e0467d676187f1)
  shows a related pre-norm ViT, but embedding-width attention scaling, a second
  FFN GELU and standard-normal CLS/positions. Its reported 66.54% CIFAR-100
  accuracy uses all 50000 training images and official test data for validation,
  unlike our fixed 45k/5k split and separate final evaluation.
- **Consequence:** Record the approved boundary in the specification's future
  section without changing current behavior. Separate training-recipe changes
  from resizing; shared settings stay identical within each dense/MoE family.
  Defer nonstandard architecture details to approved one-factor ablations.
  Reference accuracy is not an equivalent target or evidence that any single
  implementation detail caused an improvement.

### 2026-10-11 · Training · Uniform-mixture label smoothing
- **Context:** S8.3, approved configurable training-only smoothing.
- **Observation:** PyTorch mixes one-hot targets with a uniform distribution
  over all classes, including the correct class. Validation/test remain
  ordinary cross-entropy even when training uses nonzero smoothing.
- **Evidence / reasoning:** Independent target-distribution loss and
  `(softmax - q) / B` gradient checks cover epsilon 0, 0.1 and 1, including
  a one-class model; zero matches ordinary cross-entropy exactly.
- **Consequence:** Store the setting in resolved configuration, not model
  state. A zero default permits old saved configurations and unchanged
  checkpoint keys; accuracy and auxiliary weighting are independent.

### 2026-10-11 · Data · Fixed training-only torchvision AutoAugment
- **Context:** S8.2, approved optional AutoAugment for CIFAR-100 training.
- **Observation:** Use torchvision v2's CIFAR10 policy on uint8 images after
  crop/flip, with explicit NEAREST interpolation and fill 0, before scaling
  and normalization. This is the installed library policy, not the pinned
  reference's custom implementation; no reference policy code is copied.
- **Evidence / reasoning:** torchvision 0.29.1 forward samples torch RNG;
  its `get_params` is not the forward sampling oracle. A bounded seed search
  found seed 185 (after the flip draw) produces inversion-only pixels,
  independently checked as `255 - image`. A separately assembled pipeline
  checks composition; the disabled pipeline matches legacy output and RNG.
- **Consequence:** A strict false default keeps old saved configs compatible,
  with no model/checkpoint state changes. Validation and final evaluation
  remain normalization-only, including saved configurations enabling training
  AutoAugment. Seeded replay covers main-process and one-worker loaders.

### 2026-10-12 · Experiment · User-specified dense-aa comparison baseline
- **Context:** Documentation-only revision of Phase 8 and deferred Phase 9.
- **Observation:** The owner chose not to implement S8.4/S8.5 and specified
  the current [dense-aa recipe](configs/dense-aa.yaml) as the full S8.6 base,
  including its current backbone size and AdamW settings. Longer training,
  dropout/smoothing ablations, MixUp, CutMix, EMA and optional flip-based
  test-time augmentation are recorded as deferred ideas, not planned work.
- **Evidence / reasoning:** Explicit owner request and Plan-gate confirmation
  to keep all dense-aa settings, including the model size. The recipe uses
  width 192, six blocks, three heads, FFN width 768, AdamW lr 0.0003/decay 0.05,
  200 epochs, AutoAugment and training smoothing 0.1. No optimality claim is
  made; the decision does not implement new recipes or evaluate models.
- **Consequence:** S8.6 retains the current backbone and shared recipe
  settings across variants; expert matching remains a later decision.
  Skipped/deferred steps remain unchecked. Preserve existing configs and
  artifacts, and require fresh approval before any Phase 9 work.

### 2026-10-12 · Architecture · AA MoE family and FFN accounting
Superseded by "2026-10-12 · Implementation · AA recipe provenance clarification"
for recipe provenance and baseline-count wording only.
- **Context:** Approved S8.6 implementation on baseline commit `0ff629c`;
  review approval is pending. No training or MLflow runs.
- **Observation:** The existing dense-aa is the sixth family member; five new
  standalone AA/smoothing recipes change only name and model.moe. Expert
  count/top-k/width choices are 2/1/768, 4/1/768, 8/1/768, 4/1/192 and 4/2/768,
  all with capacity 1.25 and auxiliary weight 0.01. Model totals, dense first,
  are 2,710,948; 4,488,496; 8,041,276; 15,146,836; 2,719,036; 8,041,276.
- **Evidence / reasoning:** Read-only loading of all six actual YAML files
  checked explicit settings, raw/resolved shared-setting equality and JSON
  roundtrips. Constructed models confirmed totals and FFN linear weights:
  1,769,472; 3,538,944; 7,077,888; 14,155,776; 1,769,472; 7,077,888.
  Existing configuration/parameter-count tests passed (530 tests); Ruff,
  formatting, ty and whitespace checks passed. SHA-256 and byte comparisons
  confirmed all eight pre-existing configs and all source/tests unchanged.
  Exact contracts are in the
  [specification](docs/experiment_spec.md#approved-s86-autoaugment-comparison-family).
- **Consequence:** The backbone and all shared baseline settings stay fixed;
  stored expert banks intentionally grow. Total/nominal active FFN
  linear-weight ratios are 1/1, 2/1, 4/1, 8/1, 1/0.25 and 4/2, excluding
  biases/routers and before capacity dropping. Matched experts exactly match
  dense FFN linear weights, not active compute; their whole-model total is
  8,088 larger. No whole-model FLOP, throughput or wall-clock equality follows.

### 2026-10-12 · Implementation · Optional Phase 8 follow-up steps skipped
- **Context:** Documentation-only owner decision after S8.6 review approval.
- **Observation:** The owner skipped S8.7's additional smoke verification and
  S8.8's separate launch/reporting documentation update. Both remain unchecked,
  explicitly labelled skipped, rather than recorded as completed.
- **Evidence / reasoning:** S8.6 adds recipes using existing functionality.
  Its checks cover configuration and parameter counts, not combined
  MoE/AutoAugment/smoothing training. Existing launch instructions accept
  the new recipe paths; no new command-line behavior needs documenting.
- **Consequence:** No additional smoke run or launch-guide update is planned.
  Preserve shared-setting fairness, validation-based selection, final
  comparison seeds 1, 2, 3 and once-only test evaluation. Phase 9 stays deferred.

### 2026-10-12 · Implementation · AA recipe provenance clarification
- **Context:** Relevant provenance comments on PR #14; documentation-only fix.
- **Observation:** Seven original recipes exist at `d624cdc`: dense,
  dense_smoke and the five original MoE recipes. The PR adds six AA recipes.
  The user-supplied dense-aa was committed earlier in the branch at `0ff629c`,
  so S8.6 started with eight recipes and added only five MoE-AA recipes.
  "Existing" in the earlier entry meant the S8.6 step baseline, not PR base.
- **Evidence / reasoning:** Read-only git tree/history checks confirmed the
  additions. Byte comparisons found no changes to the seven original recipes
  from `d624cdc`, or to dense-aa, source and tests from `0ff629c`.
- **Consequence:** Distinguish PR provenance from step provenance in the
  specification and plan. The earlier eight-file comparison is scoped to
  S8.6; it does not imply eight recipes predated this PR. No recipe changed.

### 2026-10-13 · Implementation · Risk-based testing policy
- **Context:** Owner-approved documentation-only maintenance following a
  read-only review of the testing strategy.
- **Observation:** Tests should justify a distinct plausible repository bug,
  not a coverage percentage or test count. Component correctness, learning
  capability and integration behavior need different evidence. Boundary
  doubles and separate shipped-recipe conformance checks are permitted under
  the planning rules; separate shape tests and repeated validation matrices
  are not mandatory.
- **Evidence / reasoning:** Review found repeated framework checks, training
  fixtures used for preflight path failures, and a learning test with only
  class-zero targets. That loss can decrease by adjusting a classifier bias
  without learning an input-dependent relationship. Strong MoE references,
  gradients, data isolation and artifact checks remain valuable. This was
  static evidence, not a runtime benchmark or a new test result.
- **Consequence:** [AGENTS.md](AGENTS.md#testing) owns test mechanics;
  [the specification](docs/experiment_spec.md#verification-requirements) owns
  required experiment behaviors. Learning tests must establish input-dependent
  multi-class fitting with loss and accuracy criteria approved in their own
  step. Routine targeted commands use `--no-cov`; existing pytest defaults,
  backend exceptions and type-check allowances remain unchanged. Historical
  records are preserved. No tests have been pruned or replaced, and no source
  or tool configuration changed; suite cleanup needs separate approval.

### 2026-10-13 · Implementation · Consolidate configuration tests
- **Context:** Approved configuration-and-recipe maintenance, the first part
  of test-suite cleanup under the revised risk-based policy.
- **Observation:** Configuration checks decreased from 528 to 262 collected
  cases and from 1,636 to 1,258 lines, including 25 new recipe-conformance
  cases. Removed schema-description/layout checks, arithmetic-only effective
  batch-size checks and repeated validation permutations. Retained defaults,
  per-field boundaries, representative strictness, cross-field constraints,
  nested validation and YAML-specific errors.
- **Evidence / reasoning:** The original 528 cases passed before editing.
  All 262 consolidated cases pass without coverage. Nondefault YAML inputs
  independently specify expected resolved values; dense/MoE round-trips and
  omitted AutoAugment/smoothing defaults remain checked. Shipped-recipe tests
  compare shared settings within the original and AA families and verify
  declared expert layouts and specification-derived FFN weight budgets.
  Four temporary recipe perturbations were rejected: a mismatched seed, an
  AA optimizer mismatch, a changed expert width and a shared dense FFN budget
  change. Real recipes were not edited. Repository Ruff lint/format and ty
  checks pass; all 891 remaining tests collect without executing training.
- **Consequence:** Recipe conformance now checks actual shipped YAML, not
  variants reconstructed inside tests. CPU configuration tests need no
  accelerator, model construction or dependency substitutes. No production
  code, dependencies or pytest defaults changed. Numerical/component and
  training/integration cleanup, including balanced learning checks, remain
  separate steps; this is not evidence that those changes are complete.

### 2026-10-13 · Implementation · Consolidate model component tests
- **Context:** Approved model/component maintenance after committing the
  configuration cleanup. Production code and training/integration cleanup
  are outside this step.
- **Observation:** Model tests decreased from 287 to 134 collected cases and
  from 4,314 to 3,593 lines, including the unchanged parameter-count tests.
  Shape assertions now accompany behavioral checks; repeated seeds and
  higher-level repetitions of component matrices were reduced. ExpertBank
  tests cover container registration, configuration, independence and mode
  propagation rather than another DenseFFN conformance suite.
- **Evidence / reasoning:** All 287 original component cases passed on CPU
  before editing. All 134 consolidated component cases and 262 configuration
  cases pass on CPU without coverage. A selected 24-case MPS run passes
  attention/patch references, CLS scale, FFN dropout, routing gradients,
  capped/uncapped dispatch, capacity ties, separate task/auxiliary gradients,
  pre-normalization and ViT wiring. The top-1 reference delegates to the
  independent Python top-k dispatch reference; neither calls MoEFFN dispatch.
  Hand-calculated edge cases remain separate. All 738 tests collect.
- **Consequence:** One FFN annotation-hook smoke check remains. The six
  production rank regressions run in one uninstrumented subprocess, now also
  checking mismatched token shapes through the production ValueError. FFN
  dropout uses the hand-derived output set {0, 1, 1 + 4*GELU(1)} for controlled
  scalar weights and bias, not replayed masks. Embedding dropout checks
  zero-or-scaled assembled tokens; fully dropped Transformer branches must
  preserve the residual. CLS initialization checks 4,096 values for mean
  within 10% of configured scale and standard deviation within 10%, plus
  zero positions and retained seed reproducibility. Repository Ruff
  lint/format and ty checks pass. No mocks, production changes, dependency
  changes, warning-filter changes or downloads were introduced. Full-suite
  execution and CUDA verification were not performed; integration cleanup
  and balanced input-dependent learning checks still need their own step.

### 2026-10-13 · Implementation · Consolidate training contracts
- **Context:** Approved training-core cleanup, split from CLI/tracking/final
  evaluation maintenance to keep the changes reviewable. The synthetic
  learning recipe was recorded in the specification before implementation.
- **Observation:** Changed test modules decreased from 116 to 26 cases:
  loss 50 to 4, module 60 to 16, optimization still 6. Including the shared
  fixture, these Python files decreased from 1,184 to 980 lines. Removed
  repeated scalar/smoothing matrices, internal metric-state assertions and
  duplicate fits. Retained actual metric weighting/isolation/reset,
  optimizer coverage, update scheduling, accumulation tails and clipping.
- **Evidence / reasoning:** The 136-case CPU baseline, including unchanged
  scheduler tests and a real local-tracking smoke, passed before editing.
  The corresponding 46-case selection now passes; 17 selected MPS cases
  pass. Both selections include dense/MoE learning with exactly 40 updates,
  final classification loss at most 25% of initial loss and at least 95%
  accuracy on reordered balanced examples. The six-example accuracy
  threshold requires all six correct. A constant predictor's best accuracy
  was checked as one-third. Capacity equals the token count, isolating
  learnability from overflow already protected by component tests.
- **Consequence:** Parameter movement and single-class loss reduction are
  no longer treated as learning evidence. The first learning-test run
  stopped at Lightning's eval-mode advisory after the initial measurement;
  restoring training mode before fit fixed setup without weakening criteria
  or adding a suppression. Known shared warnings are narrowly allowed
  without requiring their occurrence, full prose or source filenames.
  Probes confirmed unrelated UserWarning, PossibleUserWarning and
  FutureWarning still raise, including an unknown future warning from an
  allowed dependency module. The frozen-objective fixture now uses a valid
  zero minimum LR rather than one above its negligible base LR.
  Ruff lint/format and ty pass; all 648 tests collect. No production code,
  dependencies, mocks, downloads or numbered-plan status changed. Full-suite
  execution and CUDA verification were not performed. CLI/tracking/final
  evaluation fixture and warning cleanup remain separately approved work.

### 2026-10-13 · Implementation · Consolidate CLI and tracking contracts
- **Context:** Approved integration maintenance, with final-evaluation
  fixture redesign deferred to a separate step. Evaluation changes only
  adapt existing warning handling to the shared test helpers.
- **Observation:** CLI cases decreased from 28 to 14 and tracking cases
  from 25 to 20. The four changed Python files decreased from 3,132 to
  2,937 lines. One dense CLI fit uses AutoAugment and smoothing 0.1; one
  MoE fit uses top-2. Progress/model-summary checks reuse the dense fit.
  Four dense checkpoint-selection trajectories and one top-2 later-tie
  case replace twelve fits without removing a distinct trajectory.
- **Evidence / reasoning:** The 58-case CPU baseline, including a full
  top-2 final evaluation and pipeline consumers, passed before editing.
  The corresponding 39-case selection passed afterward, then the full
  CPU suite passed all 629 cases without coverage. Seven selected MPS
  cases passed: dense/MoE CLI training, dense exact replay, top-2 checkpoint
  tie selection, top-1/top-2 SQLite metric aggregation and interruption
  after a completed epoch. SQLite references retain hand-calculated
  token-weighted means and summed counts across unequal batches, layers,
  epochs and stages, with zero and nonzero auxiliary weights.
- **Consequence:** CLI smoothing forwarding is checked through a public
  training step against PyTorch, rather than repeating the loss derivation.
  Dense validation metric-key checks reuse the existing fit; the separate
  test-stage check remains. Upload timing, configuration/provenance,
  initialization cleanup, storage failures and both interrupt timings
  remain protected. Local device/loader/deprecation filters no longer
  require warning occurrence, full prose or source filenames. Probes
  allowed seven known warnings and rejected twelve unrelated/out-of-scope
  warnings, with filters restored. Ruff lint/format and ty pass. No
  production code, dependencies, new test doubles, external downloads or
  numbered-plan status changed. CUDA and MoE MPS exact replay were not
  executed; the existing exact-replay limitation remains explicit.
  Evaluation fixtures and repeated full-cardinality checks still need
  their separately approved cleanup.

### 2026-10-13 · Implementation · Prepare evaluation inputs without fitting
- **Context:** Approved evaluation cleanup after CLI/tracking maintenance
  commit `86792cd`. The prepared checkpoint/MLflow input boundary was
  explicitly approved; production code and data fixtures remain unchanged.
- **Observation:** Evaluation cases decreased from 26 to 21. Source fits
  decreased from 26 to two: dense with omitted legacy configuration fields
  and top-2 MoE with saved AutoAugment/smoothing enabled. The evaluation
  module grew from 904 to 939 lines to construct explicit prepared artifact
  inputs instead of training for validation. Three full test traversals
  remain: two successful evaluations and the post-reservation write race.
- **Evidence / reasoning:** All 30 evaluation/pipeline baseline cases passed
  in 121.19 seconds; the corresponding reduced 25-case selection passed in
  57.70 seconds. These are observed runs, not a performance benchmark.
  The final full CPU suite passed all 624 cases without coverage. Both
  retained native-checkpoint evaluations passed on MPS, genuinely iterating
  10,000 examples in batches of 4,096, 4,096 and 1,808. Exact selected weights,
  independent classification/router references, hashes, artifact contents,
  parent/child lifecycle and once-only rejection remain verified. Pylance
  confirmed both callers accept the explicit source-factory `train` flag;
  Ruff lint/format and ty pass.
- **Consequence:** Non-training cases use real model tensors and temporary
  SQLite/artifact storage, with prepared selection metadata/history and
  inert optimizer/scheduler placeholders. These inputs do not establish
  native training-state authenticity; the two real-fit evaluation cases
  and CLI/tracking tests cover native checkpoint production. No model,
  inference, loss, sample counter or Trainer implementation is replaced.
  The missing-database case needs no source fixture. Repository-scratch
  status and exact dirty-tag checks now run inside both successful
  evaluations. All thirteen distinct preflight failures, duplicate-history
  protection and path/symlink/output-preservation regressions remain.
  The write race still reaches exclusive output creation after full
  inference; an earlier inference failure would not prove that contract.
  No production/dependency changes, external downloads, new suppressions
  or numbered-plan status updates were made. CUDA was not executed;
  data/pipeline pruning remains outside this step.

### 2026-10-13 · Implementation · Consolidate data correctness contracts
- **Context:** Approved data/pipeline maintenance after evaluation cleanup
  commit `9a3a836`. No production code or configuration contracts changed.
- **Observation:** Data cases decreased from 106 to 69: splits 37 to 22,
  transforms 21 to 6, DataModule 34 to 28 and download 14 to 13. The six
  changed Python files decreased from 1,490 to 1,328 lines. Pipeline cases
  remain 21, but pytest forwarding now inspects a real Task dry-run instead
  of launching the configuration suite and accepting the word "passed".
- **Evidence / reasoning:** All 127 existing data/pipeline baseline cases
  passed before editing. The final full CPU suite passed all 587 cases,
  including the 90 remaining data/pipeline cases. Dense and top-2 MoE CLI
  smoke tests passed on MPS with the shared CPU archive fixture. Ruff
  lint/format and ty pass. The first dry-run assertion failed because Task
  quotes an argument containing "="; parsed command tokens preserve the
  actual forwarding check without depending on shell quoting. Its targeted
  rerun, together with all six transform cases, passed.
- **Consequence:** Complete/disjoint partitions, ordered persistence and
  specified indentation/newline formatting remain checked. Hand-defined
  malformed partitions retain bounds, boolean strictness, empty/missing/
  duplicate/overlapping indices and unknown-field protection. Removed
  duplicate scalar/seed matrices and schema-description existence checks.
  Normalization and padded-crop references remain independent; two
  representative torchvision pipelines test AutoAugment wiring, RNG
  consumption/replay and PIL/tensor agreement, not policy mathematics.
  Removed seed-185 inversion assumptions. A runtime probe confirmed the
  configured DataModule reference distinguishes enabled/disabled
  augmentation without assuming a particular policy operation.
  All four worker-count/AutoAugment epoch-replay cases remain; the
  duplicate worker test is gone. Image/label mapping and pre-setup loader
  guards reuse stage tests. Nondefault loader controls cover all stages.
  Data preparation and archive generation stay on CPU, matching actual
  PIL/worker preprocessing; no-download preparation copies existing local
  files. Real localhost download/cache/repair/checksum/error checks remain,
  including train/test/meta corruption and post-extraction metadata.
  Removed only the malformed-tar dependency-behavior case. No new test
  doubles, suppressions, dependencies, external downloads or numbered-plan
  status changes were introduced. CUDA was not executed. Other pipeline
  tests retain useful path, freshness, failure and safe-dependency contracts
  and were left unchanged.

### 2026-10-13 · Implementation · Keep documentation roles distinct
- **Context:** Approved documentation-only maintenance outside the numbered
  implementation plan.
- **Observation:** Completed AutoAugment/recipe contracts appeared under
  future work, and specification/README prose repeated approval history
  and detailed usage. Both also described comparison recipes as CPU-based,
  although all shipped recipes select MPS; the runtime schema still defaults
  to CPU.
- **Evidence / reasoning:** Compared the implementation plan, configuration
  schemas, shipped YAML and Task wiring. Documentation checks cover local
  links/anchors, shortening and preservation of future routing/comparison text.
- **Consequence:** The specification describes current contracts in place;
  future requirements stay separate. README is the starting guide, AGENTS
  owns workflow/standards, the plan owns status and this log owns reasoning.
  No runtime/configuration/test changes or numbered-step status updates.

### 2026-10-13 · Architecture · Continuous LapSum soft top-k
- **Context:** S10.1, approved standalone operator; no router integration.
- **Observation:** The LapSum relaxation conserves a fractional scalar budget
  per token. Hard truncation is a separate operation, scheduled for S10.2.
  Scalar tensor budget/temperature support the planned per-layer budget;
  only first-order differentiation is supported.
- **Evidence / reasoning:** Independent derivation from the
  [paper, sections 3–4](https://arxiv.org/html/2606.17952v1) and
  [reference at a785339](https://github.com/dlcuda/SoftMoE/blob/a7853394d5f1161440c0907856e22f8c27d58277/patches/megatron-softmoe.patch).
  The local implementation uses log-space quadratic solving in saturated gaps
  and immutable saved tensors, rather than the reference's mutating backward.
  CPU double-precision bisection comparisons and gradcheck, mass derivatives,
  retained-graph traversal and native MPS float32 checks pass. Before adding
  analytical backward, gradcheck detected the missing logit Jacobian.
- **Consequence:** Existing routers/configuration remain unchanged. MPS
  cannot run float64 gradcheck; CUDA is unavailable and remains unexecuted.
  Tests compare output devices to actual input devices (`mps:0`, not the
  unindexed fixture selector). Their CPU double-precision reference first
  transfers to CPU, then converts dtype: combined MPS-to-CPU/float64 transfer
  returned zero tensors in the initial backend test on PyTorch 2.14.1.
  No numerical thresholds were weakened and no CPU fallback was enabled.

### 2026-10-13 · Implementation · Strict soft routing caps and explicit temperature endpoints
- **Context:** S10.2, approved router and pure schedule helper; no dispatch,
  configuration, lifecycle or recipe integration.
- **Observation:** Sparse gates retain raw LapSum values, with a stable
  rank mask enforcing the cap even for uniform or cutoff-tied scores.
  The ceil cap saturates at E. Only discrete selection detaches k; retained
  gates preserve derivatives through tokens, projection, k and alpha.
  Temperature is a stateless single cosine segment whose first/last updates
  use start/end; a one-update schedule uses end.
- **Evidence / reasoning:** The
  [paper, sections 4–5](https://arxiv.org/html/2606.17952v1) describes
  threshold truncation, input-dependent counts, an expansion-factor upper
  bound and cosine annealing. Separately, the
  [pinned patch at a785339](https://github.com/dlcuda/SoftMoE/blob/a7853394d5f1161440c0907856e22f8c27d58277/patches/megatron-softmoe.patch)
  uses >=threshold without a rank tie mask, passes an unclamped ceil cap to
  torch.topk, forces float32 before casting output, and owns a stateful
  multi-point current_iter/total_iters scheduler. These executable details
  are not attributed to the paper. Independent inverse-CDF gate cases cover
  clamps, raw mass, fractional caps, saturation and ties. Continuous-only
  router and constant-temperature staging produced seven behavioral
  assertion failures (five router, two schedule) before implementation.
  CPU float64 public-router gradcheck and projection gradients pass;
  masked logits retain root-coupled gradients. Related CPU checks pass
  (102 tests versus 87 before changes); native MPS float32 forward/backward
  passes, alongside the explicitly CPU numerical tests in the MPS selection.
- **Consequence:** Strict stable ties make the advertised upper bound literal;
  E saturation avoids invalid topk sizes. Native float32/float64 preserves
  S10.1 numerical testing rather than matching the patch's forced conversion.
  The helper deliberately does not reproduce multi-point scheduling or own
  a clock; later wiring supplies the optimizer-update index. MPS float64
  gradcheck is unsupported; CUDA is unavailable and unexecuted. Configuration
  will validate finite scalar settings in S10.5, not in these implementations.

### 2026-10-13 · Implementation · Packed variable-expert dispatch
- **Context:** S10.3, approved supplied-gates interface; model/configuration
  integration remains future work.
- **Observation:** A shared flat assignment engine handles variable nonzero
  soft gates and fixed-K requests. Fractional k determines assignment capacity;
  only this discrete calculation detaches k. Retained raw gates preserve
  upstream router, budget and temperature gradients.
- **Evidence / reasoning:** Independent loop comparisons cover outputs and
  gradients, fractional capacity, stable overflow ties, partial/full dropping
  and noncontiguous tokens. Identical experts establish retained-mass weighting.
  Saturated discrete gates remain explicitly selected requests, including
  zero-valued weights; filtering those would alter old metrics/execution.
  Callable fixed-K staging produced two output assertion failures and one
  test-fixture slicing failure; the latter is not behavioral failure evidence.
  CPU model tests, uninstrumented boundary tests and selected native MPS
  dispatch/gradient regressions pass. CUDA is unexecuted.
- **Consequence:** `forward_with_gates` bypasses the existing discrete router
  without registering additional parameters. It returns tokens only; soft
  auxiliary losses, metrics, recipes and ViT integration are not implied.
  Empty reductions preserve zero-request backward without multiplying rejected
  values by zero. No new dependencies, downloads or training are needed.

### 2026-10-13 · Architecture · Conserved layer-wise soft budgets
- **Context:** S10.4, approved explicit programmatic soft-forward composition.
- **Observation:** Zero-initialized scalar eta parameters produce uniform
  initial allocation. Stacking them in ViT preserves gradients through
  `k_l = 1 + M*(k_target-1)*softmax(eta)_l`. This formula can exceed E;
  the owner approved restricting learned targets to
  `1 <= k_target < 1+(E-1)/M`, rather than silently clamping or changing the
  allocation formula. Fixed budgets retain the operator's full (0, E) range.
- **Evidence / reasoning:** With six layers, four experts and target two,
  concentrated allocation approaches seven. Hand-calculated budgets and
  Jacobians, conservation after optimizer updates, and an independent
  multi-layer sparse-dispatch reference protect allocation and task gradients.
  Fixed-budget staging failed both budget and model-logit assertions.
  CPU model regressions, CPU float64 Jacobians, selected native MPS
  forward/backward checks, uninstrumented operational checks and existing
  dense/discrete CLI checkpoint integrations pass. Initial collection/tool
  setup failures are not counted as behavioral regression evidence.
- **Consequence:** The conserved quantity is continuous gate mass, not actual
  retained expert count or FLOPs. Target one and single-layer allocation have
  zero eta gradients. Soft models require explicit alpha and soft-forward
  entry points; auxiliary losses, metrics, configuration, training-clock
  ownership and recipes remain deferred. Existing dense/discrete state and
  initialization remain unchanged. CUDA is unexecuted; no dataset download
  or experiment run was performed.

### 2026-10-14 · Implementation · Explicit soft configuration lifecycle boundary
- **Context:** S10.5, approved flat soft-routing schema and production guards.
- **Observation:** Soft configuration requires explicit budget, temperature
  endpoints and threshold settings, without scientific defaults or schedule
  state. Fixed targets retain (0, E); learned targets additionally satisfy
  `1 <= k_target < 1+(E-1)/num_layers`, with every block participating.
  The unused legacy top_k=1 placeholder avoids changing existing interfaces.
- **Evidence / reasoning:** Before schema implementation, valid soft configs
  failed validation; after schema acceptance, the training guard regression
  reached missing-data validation and the config-only MLflow evaluation
  regression attempted to retrieve its deliberately absent checkpoint.
  Explicit guards now stop both paths with production-lifecycle ValueErrors.
  Config tests protect strict finite scalars, mode compatibility, learned
  bounds, old saved defaults and YAML/JSON round trips. Existing dense/top-k
  checkpoint and evaluation integrations remain real. CPU verification:
  370 targeted tests, Ruff lint/format and ty all pass.
- **Consequence:** Accepting configuration does not enable soft production
  training or evaluation. Soft forwards, clock ownership, losses, metrics and
  recipes remain deferred. No model math or public CLI signatures changed;
  no dependency changes, downloads or full experiments were performed.

### 2026-10-14 · Implementation · Soft diagnostics distinguish budgets and requests
- **Context:** S10.6, approved explicit metrics/logging scope.
- **Observation:** Continuous k, positive thresholded gates/token and retained
  assignments are different quantities. Router entropy normalizes full
  continuous gates across experts before thresholding and capacity.
  Overflow counts rejected assignments; dropped counts tokens with none
  retained. Per-layer k logging is a token-weighted epoch mean, not a final
  allocation snapshot.
- **Evidence / reasoning:** Hand-calculated routing and independent capacity
  references protect metric definitions. The staged model test failed with
  entropy zero versus 0.9652048; the staged logger emitted no required keys.
  Unequal-batch reduction/reset and a real temporary SQLite round-trip
  verify weighted means, summed counts and persisted epoch/stage histories.
- **Consequence:** Soft metrics have a separate detached result without a
  fabricated auxiliary loss. Explicit alpha and the logging adapter permit
  diagnostics without choosing production temperature-clock/loss policies.
  Production soft guards stay intact; no recipes or dependencies change.

### 2026-10-14 · Implementation · Soft temperature belongs to the selected checkpoint
- **Context:** S10.7a, approved production lifecycle prerequisite to comparison
  recipes; temporary synthetic runs only.
- **Observation:** Soft training uses the actual optimizer-update clock,
  including capped batches and accumulation tails. Microbatches in the same
  update share alpha; validation uses the last completed update's alpha.
  A soft-only `soft_alpha` buffer preserves that value with the selected
  weights, so final evaluation does not substitute the terminal temperature.
  Dense/top-k state dictionaries have no new temperature key.
- **Evidence / reasoning:** Staged public-step tests reached the old discrete
  forward and failed. Before clock wiring, a capped four-update fit kept
  alpha at 4 instead of the hand-calculated 4, 3.25, 1.75, 1 sequence; a
  single-update fit used 4 instead of 1. Real CLI reload and earlier-best
  checkpoint tests also failed their temperature assertions. Final checks
  protect classification-only soft loss/gradients, learned allocation updates,
  automatic epoch diagnostics/SQLite histories, strict state restoration,
  and missing/nonfinite/nonpositive temperature rejection before reservation.
  A real best checkpoint uses alpha 4 while the final model uses 1; evaluation
  restores 4 and covers all 10000 synthetic examples exactly once.
  All 252 related CPU checks and seven selected native MPS checks pass,
  together with Ruff lint/format, ty and whitespace checks.
- **Consequence:** Soft production requires explicit `aux_loss_weight=0.0`,
  rejecting positive weights rather than silently ignoring an undefined
  balancing loss. Discrete MoE keeps its existing auxiliary objective; future
  comparisons must disclose the difference. Required alpha endpoints remain
  explicit implementation settings, with None for dense/top-k. No new
  dependencies, downloads, official-test inference, full experiment runs or
  recipes were introduced. CUDA remains unexecuted.

### 2026-10-14 · Experiment · A same-budget soft allocation comparison
- **Context:** S10.7b, approved standalone AA recipe family; no comparison
  runs have been launched.
- **Observation:** The fixed/learned pair uses k_target=1.25 and differs only
  in name/learn_k. Fixed k=1 is a separate lower-budget reference: at target
  one the allocation formula cannot redistribute budgets, and four experts
  across six layers require learned targets below 1.5.
  All recipes preserve the AA backbone/data/optimization/seed/device settings,
  with alpha 1.0→0.1, tau 1.0, hard cap coefficient 1.25, capacity factor 1.25
  and explicit zero auxiliary weight.
- **Evidence / reasoning:** The
  [pinned reference](https://github.com/dlcuda/SoftMoE/blob/a7853394d5f1161440c0907856e22f8c27d58277/patches/megatron-softmoe.patch)
  defaults the hard cap coefficient to 1.25 and threshold coefficient to 2.0.
  With E=4 and k=1, the latter's nominal threshold is k/2, generally reducing
  requests to one except tied scores; the approved local tau=1 instead allows
  variable requests up to the cap. Local positive-temperature endpoints are
  exploratory settings, not a reproduction of the reference's signed alpha
  defaults or multi-point clock. Staging the learned recipe as fixed caused
  two behavioral failures: its allocation flag was false, and real CPU
  registration counted 8,041,276 rather than 8,041,282 parameters.
  After correction, all 34 recipe checks pass, including existing families,
  exact pair isolation and independently derived fixed/learned counts.
  Ruff lint/format, ty and whitespace checks pass; no forward/training run
  or accelerator check was needed for these configuration/counting assertions.
- **Consequence:** Compare allocation learning through the equal-budget pair,
  not k=1 versus learned k=1.25. Stored FFN weights are 4× dense, but continuous
  k does not establish equal retained assignments or whole-model compute.
  Report requested/retained counts and dropping separately, and disclose the
  soft/discrete auxiliary-objective difference. Freeze settings on validation
  before owner-launched final seeds/testing; use each selected checkpoint's
  saved alpha. No source behavior, dependencies or run artifacts change.

### 2026-10-14 · Implementation · Separate ViT construction decisions
- **Context:** Approved behavior-preserving maintenance of ViT construction.
- **Observation:** Private `_make_ffn` and `_make_soft_router` methods replace
  nested conditional expressions with explicit branches. The constructor
  retains validation and block assembly; MoEFFN still owns discrete router
  creation.
- **Evidence / reasoning:** Each helper handles one construction decision and
  receives explicit keyword-only settings. Creating the FFN inside the block
  comprehension retains fresh components per layer and the original
  initialization order. The FFN builder is a class method because it calls
  the router helper through `cls`; the router builder is static because it
  only needs its explicit arguments. Neither needs instance state.
- **Consequence:** Construction is easier to follow without new configuration
  containers, instance settings or public interfaces. Existing tests are
  reused unchanged; seeded before/after snapshots check checkpoint keys and
  initial tensors for dense, top-1, top-2, fixed-soft and learned-soft models.

### 2026-10-14 · Architecture · One fixed-K router and assignment layout
- **Context:** Approved unnumbered maintenance removing the top-1 wrapper.
- **Observation:** Top1Router only fixed K=1 and squeezed indices/gates.
  TopKRouter now owns every fixed-K case, retaining `(B,L,K)` even for K=1.
  Discrete dispatch and load-balancing inputs use the same rank-3 layout;
  the latter explicitly rejects rank-2 indices.
- **Evidence / reasoning:** The router already used max for top-1 and stable
  sorting for larger K. Keeping the max path with keepdim preserves routing
  and gradients without sorting or squeeze/unsqueeze adapters. Dispatch
  already flattened both layouts into the same assignment engine.
  The pre-change targeted baseline passed; the added uninstrumented rank-2
  rejection case failed with `DID NOT RAISE ValueError`.
- **Consequence:** This intentionally removes the old Python class and rank-2
  loss input compatibility, not checkpoint parameters or model outputs.
  SoftTopKRouter remains separate because its variable counts, LapSum gates
  and differentiable budgets are different contracts. The earlier top-k
  decision's top-1 shape compatibility is superseded, not its routing math.

### 2026-10-14 · Implementation · Separate ViT constructor validation
- **Context:** Approved behavior-preserving maintenance prompted by Debtmap's
  high-complexity finding for ViT construction.
- **Observation:** Private static `_validate_moe_settings` and
  `_validate_soft_settings` helpers separate complete-or-absent MoE settings
  and feasible soft budgets from model assembly. They receive explicit
  keyword-only settings and run before component construction.
- **Evidence / reasoning:** The focused ViT and parameter-count baseline
  passes with the added single-setting-present MoE cases and representative
  incomplete soft settings. Presence checks retain the all-or-none contract;
  soft guard clauses retain validation order and existing ValueError messages.
  A Debtmap 0.24.1 rerun via `docker compose run --rm -T debtmap` reduces the
  reported total score from 178.31 to 117.84. The constructor's high-severity
  finding is no longer reported; the soft validator has a low-severity
  finding scored 12.10. The other five finding scores are unchanged.
- **Consequence:** Public interfaces, construction order and parameter
  registration remain unchanged. Operational validation is preserved;
  lowering a complexity score alone does not justify removing checks or
  introducing configuration containers.

### 2026-10-14 · Implementation · Separate soft router and budget validation
- **Context:** Approved behavior-preserving maintenance of layer-wise soft
  expert budgets following the constructor refactor.
- **Observation:** Private `_soft_routers` collects a nonempty, valid router
  list in block order. Budget calculation collects allocation parameters
  once, rejects partial participation and uses flat learned/fixed branches.
- **Evidence / reasoning:** The pre-refactor ViT baseline passes with added
  public-interface cases for a non-soft FFN, no participating layers and
  mixed allocation modes. Stacking the original registered parameters keeps
  their gradient paths; the learned formula and final budget checks are
  unchanged. Fixed budgets still inherit dtype/device from the first router.
  The initial ty check rejects inferred `list[Parameter]` at `torch.stack`,
  whose stubs accept invariant `list[Tensor]`. An explicit `list[Tensor]`
  annotation matches that boundary without converting or detaching parameters.
  Post-refactor CPU ViT checks and the two selected MPS budget/model-gradient
  checks pass. A Debtmap 0.24.1 Compose rerun reduces the total score from
  117.84 to 83.11: neither the budget method nor its new helper is reported,
  and the other five finding scores are unchanged.
- **Consequence:** Model composition and budget calculation have separate
  responsibilities without cached routers, new parameters, detached budgets
  or checkpoint-key changes. Invalid composition and allocation modes retain
  their existing ValueError behavior.

### 2026-10-14 · Implementation · Separate MoE routing mode validation
- **Context:** Approved behavior-preserving configuration maintenance after
  the constructor and soft-budget refactors.
- **Observation:** Private `_validate_soft_mode` and `_validate_top_k_mode`
  helpers separate required soft settings from settings forbidden in discrete
  routing. One typed module-level `_SOFT_FIELDS` tuple preserves the field
  check order without adding a Pydantic field.
- **Evidence / reasoning:** The unchanged MoE, model, loader and recipe tests
  pass before the refactor. The existing after-validator retains its name,
  mode dispatch, shared expert-count check and return value; mode rules retain
  their existing ValueError messages.
  The same 192 checks pass afterward, including nested budget validation,
  YAML/JSON round-trips and shipped recipe invariants. A Debtmap 0.24.1
  Compose rerun reduces the total score from 83.11 to 60.43: neither the
  public validator nor its new helpers is reported, and the other four
  finding scores are unchanged. Ruff lint/format, ty and whitespace checks
  pass.
- **Consequence:** Configuration fields, defaults and schema stay unchanged.
  Layer-dependent learned-budget bounds remain in ModelConfig, while positive
  soft auxiliary weights remain valid for programmatic configuration and
  production's zero-weight requirement stays at the lifecycle boundary.

### 2026-10-14 · Implementation · Separate ViT block dispatch and collection
- **Context:** Approved optional maintenance of the remaining medium-severity
  ViT forward-loop finding after the three core refactors.
- **Observation:** Private static `_forward_block` selects exactly one block
  API and returns tokens, optional auxiliary loss and optional metrics.
  The model loop collects losses and metrics in one place.
- **Evidence / reasoning:** The pre-refactor ViT baseline passes with three
  public-forward cases recording the chosen block API and its execution count.
  Test-only wrappers call the real original block methods, preserving model
  computation rather than replacing it with fabricated outputs. Numerical
  equivalence alone cannot prove that unrequested diagnostics were avoided.
  The same 34 CPU ViT cases pass afterward, along with four selected MPS
  independent-reference and seeded dropout/gradient cases. A Debtmap 0.24.1
  Compose rerun reduces the total score from 60.43 to 38.51: neither the loop
  nor its helper is reported, no medium/high findings remain, and the three
  low-severity finding scores are unchanged. Ruff lint/format, ty and
  whitespace checks pass.
- **Consequence:** Ordinary forwards still compute neither auxiliary loss nor
  metrics. Explicit paths retain type checks, metrics precedence, original
  block indices and mean layer-loss aggregation. No cached state, production
  hooks, routing changes or soft-forward changes are introduced.

### 2026-10-14 · Implementation · Share tensor dtype and device validation
- **Context:** Approved single-purpose maintenance after the Debtmap refactors.
- **Observation:** The metadata-only `share_float_dtype_and_device` predicate
  owns the float32/float64 whitelist and matching dtype/device rule shared by
  supplied-gate dispatch and soft top-k. Callers retain their own exceptions,
  shape checks and value/budget validation.
- **Evidence / reasoning:** The caller baseline passes with added budget and
  temperature dtype mismatches. Isolated predicate checks cover both supported
  dtypes, different ranks, unsupported float16 and a mismatched second tensor.
  Nonfinite values deliberately pass when metadata matches; `Shaped` permits
  the predicate to inspect arbitrary shapes and dtypes without annotation
  checks masking its result.
  Ruff initially interprets the literal `"..."` shape as a quoted Python
  annotation and suggests removing its quotes. The repository's typed-shape
  constant pattern retains the same jaxtyping string without ignoring a rule
  or changing lint configuration.
  Final verification passes the combined CPU selection (75 tests), two selected
  MPS gradient checks, Ruff lint/format, ty and whitespace checks.
  Debtmap's total score falls from 38.51 to 23.32, leaving two low findings:
  `ViT._validate_soft_settings` stays at 12.10 and `MoEFFN._forward_gates` falls
  from 15.03 to 11.22. `soft_top_k` and the new predicate are not flagged.
- **Consequence:** The helper reads metadata only, without casting, transfers,
  tensor-value reads or gradient changes. Finiteness remains caller-specific:
  dispatch checks gates and budget, while soft top-k checks logits, budget and
  temperature. Python settings validation stays separate.

### 2026-10-16 · Implementation · Auditable agent stages on phase branches
- **Context:** Approved documentation-only maintenance of the agent workflow.
- **Observation:** Plan approval authorizes separate stage commits on a
  Conventional Commit-style phase branch. A test-only subagent establishes red;
  a separate implementation subagent establishes green without editing tests.
  The parent owns Git operations and documentation. Review approval still gates
  step completion and now authorizes an ordinary push of the reviewed branch.
  Only the user opens and merges MRs; several approved steps may share one MR.
- **Evidence / reasoning:** Separate test and implementation commits make
  changes to acceptance criteria visible. Approved test corrections remain
  separate commits, with verification evidence and rationale in commit bodies.
  This replaces the former user-only commit policy and one-commit-per-step
  rule without removing Plan or Review gates. The existing type-check hook can
  block tests for nonexistent APIs, so a minimal interface scaffold needs
  separate approval and a separate commit rather than a hook bypass.
- **Consequence:** New phases start from verified, fetched remote `main`;
  continuations keep their phase branch. Agents do not rewrite history, touch
  unrelated work, open MRs or merge them. The user squash-merges, leaving the
  intermediate audit trail in the MR rather than `main`. Role restrictions
  guide subagents but are not filesystem isolation; the parent inspects stage
  diffs. Documentation-only work skips red and does not require subagents.

### 2026-10-16 · Implementation · Explicit workflow checkpoints before edits
- **Context:** Approved instruction correction after the central CLI
  implementation bypassed the branch and subagent workflow.
- **Observation:** The available implementation transcript recorded direct
  parent edits to implementation and tests after requesting the workflow
  section of AGENTS.md. At inspection, the checkout was on `main` with
  uncommitted implementation changes and no stage commits after the policy
  update, `46109e4`.
- **Evidence / reasoning:** The transcript and Git state establish the missed
  steps, not why the agent ignored them. The numbered protocol's generic
  "Implement" step referred elsewhere for prerequisites. Replacing it with
  explicit branch, red and green checkpoints makes those prerequisites and
  their required evidence visible in the execution order.
- **Consequence:** Missing checkpoint evidence blocks progress; bypassed stages
  require an approved recovery plan, not a fabricated test-first history.
  These remain instruction-level safeguards, not tool-enforced restrictions.
  For this documentation correction only, the owner explicitly authorized
  edits on `main`; that exception does not apply to future implementation.

### 2026-10-16 · Implementation · Central package CLI, separate Task orchestration
- **Context:** Approved unnumbered CLI maintenance on `refactor/central-cli`:
  contract `cb21dbf`, test migration `0c0fd58`, implementation `52ab178`.
- **Observation:** One Typer application exposes `data download`, `data verify`,
  `data split`, `train` and `evaluate` through `moe-experiments` and
  `python -m moe_experiments`. It registers existing command functions directly;
  implementation modules no longer own standalone CLIs. Task calls the package
  interface while retaining defaults, dependencies and freshness checks.
- **Evidence / reasoning:** The existing affected CLI/Task baseline passes
  before migration (99 tests). A separate test-only stage migrates existing
  behavioral assertions and adds entry-point, help and parser no-work checks.
  The separate implementation stage passes all 116 affected tests, including
  real synthetic-data training/checkpoint/MLflow integration, read-only
  evaluation output resolution and once-only reservation guards. Implementation
  signatures and bodies are unchanged; Ruff lint/format, ty and whitespace
  checks pass. Red is waived for behavior-preserving maintenance; intermediate
  missing-entry-point failures are not treated as behavioral red evidence.
- **Consequence:** Callers no longer depend on implementation-module paths.
  Direct commands still require explicit paths/settings and do not inherit
  Task's preparation dependencies or defaults. Task tracks CLI composition in
  data-stage freshness inputs. Root invocation without arguments shows help
  with Typer's standard exit status 2, never starting work; `--help` exits 0.
  No dependencies, recipes, numerical behavior or artifact conventions change.

### 2026-10-16 · Implementation · Preliminary MPS performance review
- **Context:** Read-only review at `0a73b6f`, followed by documentation-only
  recording in [Phase 11](docs/implementation_plan.md#phase-11-performance-investigation-and-optimization).
  The worktree had an untracked docker-compose.yaml; tracked code was unchanged.
  No MLflow run, dataset access, checkpoint evaluation or optimizer update.
- **Observation:** Preliminary MPS float32 FFN forward/backward medians were
  5.48 ms for dense; 9.90 ms for four-expert top-1 without auxiliary loss or
  diagnostics; 11.09 ms with auxiliary loss; and 15.50 ms with auxiliary loss
  and diagnostics. Four-expert top-2 with auxiliary loss/diagnostics took
  25.96 ms. Soft four-expert k=1.25 took 17.81 ms without diagnostics and
  25.65 ms with diagnostics. These exclude attention, data loading, optimizer
  updates, Lightning logging and MLflow; they are not full-training throughput
  or measured optimization gains.
- **Evidence / reasoning:** The existing environment reported Python 3.14.3,
  torch 2.14.1 and available MPS, with CUDA unavailable. Synthetic inputs used
  seed 67, shape (128, 65, 192), hidden width 768, dropout 0, capacity factor
  1.25 and warning-only deterministic algorithms. Soft routing used tau=1.0,
  hard_threshold_coeff=1.25, alpha=1.0 and differentiable scalar k=1.25.
  Each path used two warmups and three timed repetitions, synchronizing MPS
  before and after forward/backward and clearing gradients between repetitions.
  The objective was mean squared FFN output, plus 0.01 times the auxiliary
  loss where enabled; no parameters were updated.
  Separate operator counting on six-layer metric forwards with synthetic
  (2, 3, 32, 32) images observed six scalar reads, 24 nonzero extractions and
  24 index_add calls for discrete four-expert routing. Learned soft k=1.25
  observed 74 scalar reads, 30 nonzero extractions and 24 index_add calls.
  Counts describe those forwards, not timing attribution or supported contracts.
  Code inspection found duplicated routing-statistic reductions, repeated
  scalar validation/capacity reads and per-expert out-of-place accumulation.
  At production batch dimensions, each float32 token-output buffer is about
  6.1 MiB. All shipped recipes select zero workers, but data-wait/AutoAugment
  time was not measured. MPS nondeterministic indexing warnings remained visible.
- **Consequence:** Investigate shared diagnostic computation, fewer scalar
  synchronizations, dispatch allocation/scanning and loader concurrency as
  separate measured candidates. Preserve public validation, including the
  existing MPS invalid-index safeguard, and differentiable budget paths.
  Repeat with representative routing states, temperatures and end-to-end
  workloads before prioritizing or claiming gains. Small sequential timing
  samples without a load/thermal study do not establish robust speedup ratios.
  Equal-width top-1 routing has roughly dense expert FFN arithmetic before
  dropping; top-2 roughly doubles it, so sparse parameter selection alone is
  not evidence of faster execution. Phase 11 authorizes no implementation,
  recipe changes or comparison runs.

### 2026-10-17 · Implementation · Main-agent stages with independent review
- **Context:** Approved documentation-only revision of the agent workflow.
- **Observation:** The main agent now writes tests and implementation in
  sequential, separately committed red/green stages. Independent read-only
  reviewers examine suspected test defects, disputed requirements and proposed
  weaker checks. The Plan assesses review needs for high-risk behavior even
  when tests pass; the user retains approval authority.
- **Evidence / reasoning:** Shared authoring context avoids mandatory handoffs,
  but can also carry the same mistaken assumption into tests and implementation.
  Independent expected values and risk-based review address that risk better
  than escalation only on failure. Reduced handoff overhead is an expectation,
  not a measured token saving; main-agent context can grow.
- **Consequence:** This supersedes mandatory test/implementation subagents in
  the earlier workflow entries, not branch checkpoints, test-first evidence,
  separate commits or approval gates. Ordinary implementation failures stay
  with the main agent; test corrections require independent advice and user
  approval, then their own commits. Reviewers are advisory, not enforcement.
  For this documentation update only, the owner requested edits on `main`
  without commits or pushes and will handle Git operations.

### 2026-10-16 · Implementation · Isolated component benchmark baselines
- **Context:** S11.1 on `perf/component-benchmarks`: contract `965aff1`,
  approved minimal interface scaffold `1de7ecd`, test-only red `2b6c463` and
  implementation-only green `0296cbe`. This implements the later approved
  component-only scope; it does not authorize S11.2-S11.6 optimizations.
- **Observation:** The new package benchmark command measures resident-input
  real components without Trainer, data, optimizer updates, checkpoint I/O or
  MLflow runs. Eighteen explicit cases cover FFNs, routers, soft top-k,
  supplied-gate dispatch and fixed/learned layer budgets. Each baseline has
  35 result rows with five warmups and twenty measured iterations per row.
  Timing, CPU-visible operator counting and synchronized MPS memory snapshots
  are separate passes. Forward and forward/backward have distinct result rows;
  fixed allocation has no backward workload.
- **Evidence / reasoning:** The independent test stage produced fifteen
  behavioral schema failures, including `warmup=0` failing to raise
  ValidationError. Twelve scaffold failures were not red evidence. Green
  passed 76 benchmark/configuration/CLI/loader tests, 153 existing CPU model
  regressions, four native MPS gradient/allocation regressions and full
  Ruff lint/format and ty checks, without changing approved tests or models.
  Two production-dimension MPS runs used
  `configs/benchmarks/components.yaml` with seed 67, float32, batch 128,
  65 tokens and width 192. Both record source revision `0296cbe` and
  dirty=true: source/tests were committed, while the README update and
  unrelated untracked compose file remained. The gitignored local reports are
  [baseline](artifacts/benchmarks/s11-1-0296cbe-mps.json) and
  [repeat](artifacts/benchmarks/s11-1-0296cbe-mps-repeat.json).
  Each report's 700 positive finite samples, case identities and summary/
  throughput calculations were checked. Balanced dispatch requested/retained
  16640 assignments; overloaded dispatch retained 10400 and rejected 6240.
  Allocation profiles contained no linear operations. MPS nondeterministic
  indexing warnings remained visible; CUDA was not executed.
- **Consequence:** These reports are reusable component baselines, not
  optimization results. For example, dense FFN forward/backward medians were
  5.49/5.57 ms, top-1 FFN with diagnostics 15.18/16.51 ms, and soft FFN with
  start-temperature diagnostics 28.03/24.76 ms across the two runs. Variability
  and order/backend effects prevent treating a single ratio as a robust gain;
  even top-1 auxiliary forward measured faster than plain forward in both runs.
  Compare identical workloads before/after each approved change, including
  realized expert work: overflow can be faster simply because it executes
  fewer assignments. Profiler dispatch counts differ from the earlier
  TorchDispatchMode counting method and must not be compared as identical
  measurements. Memory is retained-state tensor/driver allocation, not peak
  usage; caches and prepared model weights remain included. CPU memory is
  explicitly unsupported/null. Review approval and S11.1 completion bookkeeping
  remain pending; whole-training benefits and model quality are unmeasured.

### 2026-10-17 · Error · Benchmark runtime accounting and constant gradients
- **Context:** S11.1 MR #20 corrections on `perf/component-benchmarks`,
  contract `439c9d6`, main-agent red `6915c4c` and green `d80341a`.
  The interrupted test-agent handoff was cancelled without edits; red and
  green were authored by the main agent under the updated workflow.
- **Observation:** Controlled dispatch accounting used the recipe's Python
  float while the real model used its float32 budget. For k_target=1.2,
  ten tokens, four experts and capacity_factor=1, the old report retained
  six assignments and rejected fourteen, but real experts executed eight
  and rejected twelve. Unconditional nonzero-gradient checks also rejected
  valid learned allocations at target one or one layer, and single-expert
  discrete routers, including the router path within an MoE FFN.
- **Evidence / reasoning:** Float32 represents 1.2 as 1.2000000476837158,
  crossing the ceiling boundary from capacity three to four. Real expert
  hooks independently establish eight executed assignments. During red
  authoring, independent reviewer `benchmark-gradient-review` confirmed that
  the initial probe incorrectly counted the leading singleton batch axis;
  counting all non-feature dimensions corrected the probe without changing
  expected eight/twelve. The reviewer also recommended normal eta and
  router zero-gradient rejection cases, added before committing red.
  The final red run showed the report mismatch and four legitimate-gradient
  failures, with twenty other cases passing. Allocation's zero excess-budget
  factor or singleton softmax, and a single-expert router's singleton
  softmax, explain the exact zero derivatives. Green passed 95 focused
  benchmark/configuration/loader/CLI/model-reference tests, two MPS
  model-reference checks and full Ruff lint/format and ty checks. A separate
  uninstrumented tiny MPS benchmark produced all five backward rows with
  finite samples, memory observations, backward profiles and dispatch
  counts twenty/eight/twelve. Independent implementation reviewer
  `benchmark-fix-review` found no significant issues. Tests stayed fixed
  during green; all stage commit hooks passed.
- **Consequence:** Controlled gate generation/accounting consumes the same
  float32 budget as execution. The verifier permits zero only for identified
  constant path groups, still requiring present finite gradients. Ordinary
  eta/router paths and single-expert MoE input/expert paths retain nonzero
  checks. Fault-injection regressions protect missing, nonfinite and
  unexpectedly zero gradients without replacing measured model mathematics.
  This corrects benchmark reporting/validation, not production model behavior
  or performance. Integer-budget baseline reports are unaffected and remain
  unchanged. No datasets, full pipeline or long runs were used; temporary
  MPS smoke inputs/reports were removed. Known MPS nondeterministic indexing
  warnings remained visible; CUDA and full-training effects were not tested.

### 2026-10-17 · Error · Singleton soft-routing constant gradient paths
- **Context:** S11.1 MR #20 follow-up review maintenance on
  `perf/component-benchmarks`: contract `1248732`, red `2eae16b` and green
  `56ad096`.
- **Observation:** A valid fixed-soft recipe with `num_experts=1` and
  `0 < k_target < 1` (such as `k_target=0.5`) has a single gate equal to its
  budget `k`. The previous constant-gradient exemptions only covered discrete
  `TopKRouter` paths when `num_experts == 1`, so `forward_backward` workloads
  for `soft_top_k`, `router` and `moe_ffn` failed `_verify` on singleton-soft
  recipes.
- **Evidence / reasoning:** In `SoftTopK.backward`, row softmax `weights` over
  a single expert is identically one, making `mean_gradient == grad_output`,
  `grad_logits == 0` and `grad_alpha == 0` while `grad_k = mean_gradient.sum()`
  is nonzero. Red `2eae16b` reproduced the three expected `RuntimeError`
  failures on `single-soft-operator` (`input`), `single-soft-router` (`input`)
  and `single-soft-moe` (`temperature`), with 27 other cases passing. Green
  `56ad096` exempted `temperature` for soft `num_experts == 1` workloads,
  `input` for `soft_top_k`, `input`/`parameters` for both discrete and soft
  `router`, and `router` for both discrete and soft `moe_ffn`. All 71 focused
  benchmark, config and CLI tests, Ruff lint/format and `ty check` passed with
  committed tests unchanged.
- **Consequence:** Singleton-soft backward benchmarks now pass preflight
  verification while still requiring connected finite gradients on all groups
  and nonzero gradients on the soft `budget` and MoE `input`/`experts` paths.
  Fault-injection checks also verify that zero `budget` or multi-expert
  `temperature` gradients are rejected. Existing four-expert baseline reports
  and production model behavior are unaffected.

### 2026-10-17 · Implementation · Shared routing statistics and deferred epoch logging
- **Context:** S11.2 on `perf/shared-routing-stats`: contract `3078c82`,
  approved minimal interface scaffold `e006907`, test-only red `7227bae` and
  implementation-only green `0938154`.
- **Observation:** `MoEFFN.forward_with_metrics` previously called
  `load_balancing_loss` (which computed one-hot `fractions` and
  `mean_probabilities`) and then recomputed four per-expert
  `(indices == index).to(dtype).mean()` equality scans plus a second
  `probabilities.mean(dim=(0, 1))`. Separately, `ClassificationModule` called
  `self.log(...)` for every routing scalar on every batch (90 calls/batch for
  six four-expert discrete layers and 48 calls/batch for soft layers), even
  though routing diagnostics are logged only at `on_epoch=True`. Meanwhile, the
  ~5 ms FFN forward latency gap between `top1-ffn-aux` and `top1-ffn-metrics`
  in the S11.1 MPS baseline comes from `accepted[positions] = True`
  (`aten::index_put_` on a bool tensor under `deterministic="warn"` after the
  profiler pass enables warning-only determinism), not from routing-statistic
  reductions.
- **Evidence / reasoning:** Red `7227bae` reproduced three behavioral failures
  against the scaffold (`load_balancing_stats` zero-fraction placeholder,
  `aten::eq` count 8 versus 4 in `MoEFFN.forward_with_metrics`, and 48
  `self.log` calls across two validation batches instead of 24 once at epoch
  end). Green `0938154` implemented `load_balancing_stats` and per-stage,
  per-layer `_LayerRoutingAccumulator` state flushed in
  `on_{train,validation,test}_epoch_end`. In the MPS component benchmark
  (`configs/benchmarks/components.yaml`, seed 67, 5 warmups, 20 repetitions),
  `top1-ffn-metrics` and `top2-ffn-metrics` forward operator counts dropped as
  expected (`aten::mean` 8→3, `aten::eq` 8→4, `aten::stack` 1→0, `aten::to`
  15→11, `aten::empty` 69→65 and 72→68), while single-layer FFN latency
  remained dominated by dispatch (`top1-ffn-metrics` forward/backward medians
  11.16/16.70 ms vs S11.1 10.26–10.29/15.18–16.51 ms; `top2-ffn-metrics`
  16.54/27.71 ms vs S11.1 16.90–16.94/25.62–25.63 ms). In an isolated six-layer,
  four-expert MPS logging probe (batch 128, 65 tokens, 5 warmups, 20
  repetitions), per-batch routing diagnostic accumulation dropped from 11.06 ms
  (90 `self.log` calls) to 0.59 ms for discrete routing, and from 5.70 ms (48
  `self.log` calls) to 0.28 ms for soft routing, paying the `self.log`
  registration cost (10.72 ms / 5.78 ms) only once at epoch end. All 237
  focused CPU tests and 30 native MPS tests, plus Ruff lint/format and `ty`
  checks, passed.
- **Consequence:** `load_balancing_stats` and `MoEFFN.forward_with_metrics`
  share a single pre-capacity fraction and mean-probability pass, and
  `ClassificationModule` accumulates per-stage, per-layer routing metrics
  without per-batch `self.log` overhead or new `state_dict` keys while
  preserving exact token-weighted epoch means, rejection sums, callback/MLflow
  keys and stage/epoch resets. These component and logging-probe timings do not
  establish whole-training speedups. Replacing `accepted[positions] = True` in
  `MoEFFN._dispatch_assignments` remains scoped to S11.4.

### 2026-10-19 · Implementation · Soft-routing scalar synchronization reduction
- **Context:** S11.3 on `perf/soft-routing-sync`: test-only red `9dfd31f`,
  implementation green `5be4c2e` and approved uninstrumented-subprocess test
  correction `ce4cd2d`.
- **Observation:** The 74 Python `Tensor.item` reads in a six-layer soft ViT
  forward came from `ViT.layer_expert_budgets` (8 reads: `isfinite`, `<= 0` and
  six per-router `>= num_experts` checks) plus 11 reads per soft MoE layer: 5
  in `soft_top_k` (`isfinite` on `logits`, `k`, `alpha` and range checks on `k`,
  `alpha`), 1 in `SoftTopKRouter.forward` for `cap`, and 5 in
  `MoEFFN._forward_gates` (`isfinite` and `< 0` on `gates`, `isfinite` and
  range on `k`, and a second `k.detach().item()` for `capacity`). On MPS,
  `aten::nonzero` also dispatches 1 internal `aten::item` per call (5 per
  four-expert soft FFN forward), explaining the 16 profiler `aten::item` events
  per soft FFN in the S11.1 baseline.
- **Evidence / reasoning:** Red `9dfd31f` reproduced three expected scalar-read
  assertion failures (`5 == 1` in `soft_top_k`, `(6, 5, 11, 11) == (2, 2, 3, 3)`
  across `SoftTopKRouter` and `MoEFFN`, and `5 == 1` in a three-layer
  `ViT.layer_expert_budgets`). Green `5be4c2e` combined `soft_top_k` and
  `ViT.layer_expert_budgets` validity checks into single boolean reductions,
  reused `budget = k.detach().item()` in `MoEFFN._forward_gates` alongside a
  combined `gates` check, and dispatched router-validated sparse gates in
  `MoEFFN._forward_soft` via `_dispatch_sparse_gates` without repeating
  `_forward_gates` validation. Independent reviewer `s11-3-test-defect-review`
  confirmed that an in-process rank-2 `MoEFFN._forward_soft` check hit
  `BeartypeCallHintParamViolation` under pytest's `jaxtyping` hook; approved
  correction `ce4cd2d` moved that rank-2 check to an uninstrumented subprocess.
  In the MPS component benchmark (`configs/benchmarks/components.yaml`, seed 67,
  5 warmups, 20 repetitions), profiler `aten::item` / `aten::_local_scalar_dense`
  counts and forward / forward_backward median latencies improved against S11.1:
  `soft-operator-start` (`5→1`, 2.24–2.32→1.50 ms / 2.42–2.54→1.78 ms),
  `soft-operator-end` (`5→1`, 2.28–2.43→1.47 ms / 2.70–3.09→1.82 ms),
  `soft-router` (`6→2`, 4.02–5.32→2.54 ms / 7.06–7.27→3.42 ms),
  `soft-ffn-start-none` (`16→8`, 9.70–10.28→8.49 ms / 18.69–18.85→16.39 ms),
  `soft-ffn-start-metrics` (`16→8`, 17.27–17.48→17.05 ms / 24.76–28.03→24.85 ms),
  `soft-ffn-end-metrics` (`16→8`, 15.43–16.20→15.48 ms / 24.36–24.46→22.80 ms),
  `dispatch-balanced` (`10→7`, 7.39–7.53→6.76 ms / 16.60–17.19→15.58 ms),
  `dispatch-overloaded` (`10→7`, 5.47–5.80→4.72 ms / 11.80–14.63→10.89 ms),
  `fixed-allocation` (`8→1`, 1.26–1.27→0.17 ms) and `learned-allocation`
  (`8→1`, 1.29–1.34→0.25 ms / 1.63–1.67→0.44 ms). A six-layer soft ViT
  `forward_with_soft_metrics` probe recorded 19 Python `Tensor.item` reads
  (down from 74). All 226 CPU model/benchmark tests, 39 MPS soft/variable model
  tests, Ruff lint/format and `ty` checks passed.
- **Consequence:** Soft-routing validation and discrete cap/capacity decisions
  no longer issue redundant device-to-host scalar reads, while public
  signatures, invalid-input `ValueError` contracts, differentiable tensor
  budgets and the MPS invalid-index safeguard in `load_balancing_stats` remain
  intact. Remaining MPS `aten::item` calls inside `MoEFFN` come from
  `aten::nonzero` and per-expert dispatch in `_dispatch_assignments`, which
  belong to S11.4. Component timings do not establish whole-training speedups.

### 2026-10-19 · Error · Soft router inputs do not guarantee finite gates
- **Context:** S11.3 review maintenance for PR #23 on `perf/soft-routing-sync`;
  approved test correction `873e7e3`, behavioral red `07e7040` and
  implementation green `24183ed`.
- **Observation:** Finite float32 logits `[0, 1, 2]`, budget `1.25` and
  positive subnormal temperature `1e-45` produced NaN continuous and sparse
  gates. Both soft FFN entry points returned NaN outputs instead of raising
  `ValueError`, while supplied-gate dispatch rejected the same gates.
  Dividing centered logits by the temperature can overflow; multiplying a
  NaN by a false selection mask does not remove it.
- **Evidence / reasoning:** A real-router CPU probe reproduced the issue.
  Both public-entry-point regressions failed with `DID NOT RAISE ValueError`
  before the fix. Independent reviewer `s11-3-gate-check-review` confirmed
  the implementation defect and the need to correct the scalar-read
  expectation. After restoring one combined finite/nonnegative gate check
  before dispatch, the focused CPU selection passed, including the rejection
  regressions, supplied-gate validation, dispatch/gradient references and
  measured scalar counts `(2, 2, 4, 4)` for router, supplied-gate dispatch,
  soft FFN and soft FFN with metrics. Six selected MPS soft-metrics and
  variable-dispatch tests, Ruff lint/format and `ty` also passed.
- **Consequence:** This corrects the preceding entry's claim that bypassing
  all post-router gate validation preserves invalid-input behavior. Input
  checks remain combined and detached budgets remain reused, but the output
  validity check is necessary. Earlier timings and the six-layer scalar
  count describe the pre-guard implementation, not the corrected path;
  whole-model counts and benchmark timings were not remeasured here.
  The solver's numerical limits and public interfaces are unchanged.

### 2026-10-19 · Implementation · Forward-local dispatch accumulation and token marking
- **Context:** S11.4 on `perf/assignment-dispatch`, baseline `df68304`,
  test-only maintenance `b8a86b8` and green `1fcc17e`. The owner approved a
  red-stage waiver for behavior-preserving performance maintenance.
- **Observation:** The smallest candidate met the approved performance criteria:
  replace out-of-place `output.index_add` with `output.index_add_` on the
  fresh forward-owned output, and `accepted[positions] = True` with
  `accepted.index_fill_`. Per-expert assignment scans/nonzero extraction,
  stable capacity sorting, gathers and expert execution remain unchanged.
  Grouping assignments or batching experts was not needed and was not pursued.
- **Evidence / reasoning:** Existing dispatch tests passed before changes.
  The new ownership family also passed against unchanged code, then against the
  candidate: consecutive discrete/supplied-gate forwards preserve retained
  outputs and caller inputs, and their combined backward matches independent
  per-token references. Existing raw-gate, stable-tie, overflow, noncontiguous,
  zero-request, zero-weight discrete selection, rejected/unused-gradient and
  seeded-dropout references remained unchanged and passed on CPU; selected
  ownership, dispatch, capacity, dropout and gradient checks passed on MPS.
  Ruff lint/format and `ty` passed, together with the model/benchmark suites and
  related loss/module/optimization integration checks.

  Four local reports in `artifacts/benchmarks/` contain the unchanged S11.1
  workload (seed 67, 5 warmups, 20 repetitions, float32, MPS):
  `s11-4-df68304-mps-baseline-{1,2}.json` and
  `s11-4-b8a86b8-mps-candidate-{1,2}.json`. The candidate reports identify
  test commit `b8a86b8` with the green source still dirty; that exact source
  was then committed as `1fcc17e` (SHA256
  `42145eef6d9a05de13eecf24a6da6f3ace59eefee5202f3ef5dc485d662cb35b`).
  Baseline dirty state includes the owner's unrelated untracked compose file.
  Environment, recipes, settings and requested/retained work match across
  pairs; all 2,800 timing samples are finite and positive. Balanced dispatch
  still requests/retains 16,640 assignments; overloaded dispatch retains
  10,400 and rejects 6,240.

  Overloaded dispatch forward medians improved 4.842 to 4.499 ms (7.1%) and
  4.678 to 4.430 ms (5.3%), meeting the predefined 5% dispatch improvement
  threshold in both pairs. Balanced dispatch forward improved only 3.4% and
  2.6%. Metrics-enabled FFN forwards improved 44-59%, and their
  forward/backward cases improved 30-40%. Other FFN/dispatch cases had no
  regression above 5% in both pairs, although backward timings were variable:
  top-2 auxiliary backward increased 2.2% and 14.4%, top-1 auxiliary backward
  changed -0.9% and +8.1%, and soft start/no-metrics backward changed -2.3%
  and +5.7%. These are paired component observations, not evidence that every
  workload improves.

  Separate CPU-visible forward profiles show four out-of-place `aten::index_add`
  calls replaced with four `aten::index_add_` calls for four active experts
  (two for overloaded dispatch). Metrics-enabled paths replace four indexed
  mask writes with four `aten::index_fill_` calls. For top-2 metrics,
  `aten::index_put_` falls 8 to 4 and `aten::copy_` falls 12 to 8; scans,
  nonzero extraction, capacity sorting, gathers and expert linear/GELU counts
  are unchanged. These counts are not MPS kernel durations.

  Retained-memory comparisons repeat across both pairs: forward-only live
  allocation is unchanged; top-1 forward/backward retained-forward allocation
  is 65,536 bytes lower, while some top-2/soft cases retain 32,768 more bytes
  after forward and 393,216 more bytes after backward. The latter is about
  1.1% of the top-2 metrics post-backward baseline. Driver-allocation snapshots
  are unchanged in affected cases. These synchronized allocator observations
  establish a small retained-memory trade-off, not peak-memory savings.

  Independent read-only reviewer `s11-4-dispatch-review` was required because
  dispatch mutation and gradients are high risk. The reviewer found no
  implementation defect, verified the source hash, stage separation and
  performance evidence, and requested fuller disclosure of single-pair
  backward regressions. All three affected cases are recorded above.
- **Consequence:** Keep the forward-local allocation/marking changes without
  a dispatch rewrite. Public interfaces, validation, precision, checkpoint
  keys, raw gates, capacity/drop behavior, metrics and execution order remain
  unchanged. No datasets, training runs or dependencies were needed; timings
  establish neither whole-training speedups nor CUDA performance.

### 2026-10-19 · Implementation · Focused agent policy documents
- **Context:** Unnumbered documentation maintenance on `docs/agent-guidance`,
  based on `cd63344`. The owner approved organizational-only extraction,
  a documentation-only red waiver, and omission of the green stage.
- **Observation:** [AGENTS.md](AGENTS.md) is now a compact entry point with
  critical safeguards and explicit mandatory-reading triggers. Detailed
  procedures live in the [agent workflow](docs/agent_workflow.md),
  [coding standards](docs/coding_standards.md), and
  [testing policy](docs/testing_policy.md).
- **Evidence / reasoning:** Plain Markdown keeps the policies accessible
  across agents without relying on skill invocation or harness-specific
  instruction discovery. Reading triggers apply before planning changes
  and proposing tests, not only before editing. Forwarding sections preserve
  historical links without rewriting append-only entries.
- **Consequence:** Existing obligations, exceptions, approval gates, review
  requirements, and experiment contracts remain unchanged. The split reduces
  always-loaded detail, not the policies required for implementation.

### 2026-10-19 · Data · Isolated loader concurrency trade-offs
- **Context:** S11.5 measurement-only investigation on
  `perf/loader-concurrency`, using unchanged source at `0fd0939`. The owner
  approved local training-data reads, a session-only harness, a red-stage
  waiver and independent methodology review. No production, test, recipe,
  dependency or specification changes were required; no green implementation
  stage applies.
- **Observation:** More workers improved delivery within the short
  post-first-batch window, but startup, exhaustion/shutdown and process RSS
  costs outweighed that benefit for this bounded workload. These observations
  do not establish sustained throughput or the best worker count for full
  training.

  Each row below summarizes six epochs across two fresh-process trials, not
  six independent trials. Latency/rate/RSS entries are medians; the rate range
  shows the observed minimum and maximum. RSS sums include parent and loader
  workers, double-count shared pages, and are neither unique nor peak memory.

  | AutoAugment | Workers | First batch (ms) | Complete epoch (ms) | Post-first images/s (range) | RSS sum (MiB) |
  | --- | ---: | ---: | ---: | ---: | ---: |
  | Off | 0 | 7.88 | 124.37 | 16,548 (16,384-16,758) | 887 |
  | Off | 2 | 2,774.79 | 12,841.04 | 30,884 (30,212-31,757) | 2,187 |
  | Off | 4 | 5,497.99 | 25,534.25 | 64,246 (63,183-66,831) | 3,350 |
  | On | 0 | 20.57 | 309.24 | 6,673 (6,250-7,125) | 896 |
  | On | 2 | 2,817.35 | 12,931.97 | 17,557 (16,978-17,753) | 2,196 |
  | On | 4 | 5,477.31 | 25,537.60 | 37,168 (35,165-37,609) | 3,363 |

  Iterator exhaustion/shutdown took approximately 10,003-10,004 ms with two
  workers and 20,006-20,008 ms with four workers (medians), versus less than
  0.1 ms without workers. The approximately five-second increment per worker
  is an observation, not an established root cause. Complete-epoch ranges
  without AutoAugment were 122-127, 12,805-12,914 and 25,453-25,589 ms for
  zero/two/four workers; with AutoAugment they were 289-329, 12,889-12,995 and
  25,505-25,590 ms.

  Transform-only measurements on prepared PIL images took median
  0.04974 ms/image without AutoAugment and 0.13621 ms/image with it, about
  2.74 times as long. This establishes extra CPU transform work in this
  isolated workload, not an accelerator bottleneck.

  Exact image/label batch hashes replayed across fresh runs for each fixed
  worker/augmentation setting and changed across successive epochs. Shuffled
  label order matched across worker counts, but augmented image sequences
  differed: changing worker count changes augmentation RNG streams even when
  each setting is individually replayable.
- **Evidence / reasoning:** The local, gitignored
  [raw report](artifacts/benchmarks/s11-5-0fd0939-loader-concurrency.json)
  records settings, source revision, split/harness hashes, tool versions, raw timings,
  batch hashes and separate RSS probes. Its SHA256 is
  `7cb6a1463bc29cdf3fc3c4a88b8792c8adb1c71182af62ccffb65b7be6a00136`;
  the session-only harness SHA256 is
  `f2ec1b818def3e7b6bd47201fd4c8c0bd3343ea5e897ab9e82b9d4647583e6f9`.
  Source worktree provenance includes only the owner's unrelated untracked
  compose file. The host used macOS 26.6.2 arm64, Python 3.14.3, torch 2.14.1,
  torchvision 0.29.1, Lightning 2.6.6 and Pillow 12.3.0.

  The unchanged real DataModule loaded the existing local CIFAR-100 training
  pools using `data/cifar100`, `data/splits/cifar100.json` and the dense/AA
  recipes. Iteration used only the first 2,048 persisted training indices,
  seed 67, batch 128 and three epochs per trial. Pinning and persistent
  workers stayed off; multiprocessing used native `spawn` and the existing
  Lightning rank-0 worker seeding. The full train/validation pool allocations
  remained resident, and workers received the full training dataset behind
  the subset rather than a specially compacted benchmark dataset.

  Timing and memory/hash passes ran separately, outside pytest instrumentation.
  First-batch latency includes iterator creation. Complete epochs include
  startup and exhaustion/shutdown, but exclude parent imports/dataset setup;
  setup took approximately 0.45-0.54 seconds in the timing processes. The
  post-first rate covers only the remaining 15 batches: default prefetching
  can queue four/eight batches with two/four workers, so these rates must not
  be presented as sustained steady-state throughput. Trial two reversed the
  case order. RSS was sampled after batches one/eight, with no live loader
  workers remaining after exhaustion; the multiprocessing resource tracker
  was not included. Transform measurements excluded PIL construction and used
  256 warmup images followed by three repetitions of the same 256 images.

  One log timestamp gap for the second two-worker AutoAugment timing process
  was approximately 254 seconds, while its `perf_counter`-based
  `child_wall_ms` recorded 43.62 seconds and its epochs totaled 38.82 seconds.
  These wall-clock log and monotonic elapsed observations disagree; the cause
  was not established. Do not interpret the timestamp gap as an observed
  254-second loader epoch or silently discard the discrepancy.

  Existing DataModule/transform regressions passed, including zero/one-worker
  augmentation replay. The separate probes verified batch shapes, dtypes and
  finiteness. Report checks verified the complete approved workload, replay
  hashes, epoch advancement, timing partitions/throughput units and RSS shapes.
  Independent read-only reviewer `s11-5-loader-review` found no production/
  test defect or contract ambiguity and supported bounded trade-off
  documentation. The review classified sustained-throughput, shutdown-cause,
  clock-discrepancy and unique/peak-memory interpretations as insufficiently
  evidenced; those limitations are explicitly recorded above.
- **Consequence:** Retain zero-worker, unpinned recipes consistently across
  comparison variants. No persistent-worker lifecycle/seeding change is
  authorized. Full-epoch worker selection would need a separately approved
  measurement; these short, loader-only observations establish neither
  accelerator idle time nor whole-training benefit. No downloads, model
  execution, training, official-test image loading or accelerator measurements
  were performed.

### 2026-10-19 · Implementation · Retained component performance review
- **Context:** S11.6 on the existing `perf/loader-concurrency` branch, with
  unchanged production source at `cc0e052`. The owner approved reuse of
  reviewed per-step evidence plus two fresh combined-state MPS runs, not
  historical-source reruns or factorial ablations. This is verification and
  documentation only: red was waived and no green implementation stage applies.
- **Observation:** Retained routing/statistics/dispatch changes reduced many
  component latencies, especially metrics-enabled forwards, soft operators
  and budget allocation. They did not improve every measured path. The table
  shows representative median latencies in milliseconds, with the two original
  S11.1 repeats and the two current repeats in their recorded order. Percent
  changes compare repeat one with one and two with two; these are historical
  comparisons, not contemporaneous paired trials or causal estimates.

  | Component / mode | S11.1 medians | Current medians | Latency changes |
  | --- | --- | --- | --- |
  | Dense FFN / forward | 1.710 / 1.765 | 1.654 / 1.787 | -3.2% / +1.2% |
  | Soft operator, start / forward | 2.324 / 2.242 | 1.602 / 1.628 | -31.1% / -27.4% |
  | Soft router / forward | 4.018 / 5.318 | 2.844 / 2.275 | -29.2% / -57.2% |
  | Top-1 FFN, metrics / forward | 10.256 / 10.289 | 4.946 / 5.591 | -51.8% / -45.7% |
  | Top-2 FFN, metrics / forward | 16.904 / 16.942 | 6.946 / 6.995 | -58.9% / -58.7% |
  | Soft FFN, start, metrics / forward | 17.475 / 17.272 | 8.394 / 8.535 | -52.0% / -50.6% |
  | Balanced dispatch / forward | 7.390 / 7.527 | 7.117 / 8.465 | -3.7% / +12.5% |
  | Overloaded dispatch / forward | 5.471 / 5.802 | 4.595 / 4.768 | -16.0% / -17.8% |
  | Fixed allocation / forward | 1.272 / 1.263 | 0.193 / 0.191 | -84.8% / -84.9% |
  | Top-1 FFN, no diagnostics / forward-backward | 10.804 / 10.577 | 12.979 / 13.011 | +20.1% / +23.0% |
  | Top-1 FFN, auxiliary / forward-backward | 10.992 / 10.789 | 12.293 / 12.071 | +11.8% / +11.9% |
  | Top-1 FFN, metrics / forward-backward | 15.183 / 16.512 | 11.581 / 11.960 | -23.7% / -27.6% |
  | Top-2 FFN, metrics / forward-backward | 25.624 / 25.635 | 16.856 / 16.265 | -34.2% / -36.6% |
  | Soft FFN, start, metrics / forward-backward | 28.029 / 24.762 | 15.576 / 15.735 | -44.4% / -36.5% |

  Both top-1 backward increases exceed the predefined 5% reporting trigger in
  both comparisons. Investigation of the archived S11.4 candidate reports
  found no-diagnostics medians 9.892/9.882 ms and auxiliary medians
  9.585/11.794 ms. The entire production package has no source diff between
  reviewed green `1fcc17e` and `cc0e052`; the MoE source SHA256 remains
  `42145eef6d9a05de13eecf24a6da6f3ace59eefee5202f3ef5dc485d662cb35b`.
  These differences therefore do not establish a newly introduced code
  regression or its cause, and they are not grounds for claiming no regression.
  The measured increases remain unresolved observations, not failed
  mathematical assertions or an approved rollback.

  Variability also affects other paths: top-2 auxiliary forward changed
  +7.7%/-11.5%, while balanced dispatch forward changed -3.7%/+12.5%.
  Current no-diagnostics top-1 backward sample standard deviations were
  0.859/1.556 ms, versus 0.496/0.733 ms originally. Unchanged dense/router
  controls show that identical recorded environments do not eliminate timing
  drift. Raw samples, minimum/maximum/standard deviation, and token throughput
  remain available for every row, not only the favorable examples.

  Forward-only live tensor allocation snapshots were unchanged. In backward
  workloads, retained-forward allocations decreased by about 64 KiB for top-1
  FFNs and increased by about 32 KiB for some top-2/soft/dispatch cases.
  Some top-2 and soft FFNs retained 384 KiB more after backward. Driver-memory
  differences ranged from zero to 2 MiB before/after forward and zero to
  16 KiB after backward; caches and case order affect those values. These are
  retained-state snapshots, not peaks or demonstrated memory savings.
- **Evidence / reasoning:** Fresh local, gitignored reports are
  [combined repeat one](artifacts/benchmarks/s11-6-cc0e052-mps-combined-1.json)
  (SHA256 `a61cbf4332a79e55a285deb646525bf3fb488a3a047fecd440350310298c83fd`)
  and [combined repeat two](artifacts/benchmarks/s11-6-cc0e052-mps-combined-2.json)
  (SHA256 `1c5cc6ca11cda50f1893179cece203c89272c31d795a3636b283f1670bb6d898`).
  Both identify `cc0e052` with dirty state from the owner's unrelated untracked
  compose file. They use the unchanged eighteen-case, thirty-five-row
  `configs/benchmarks/components.yaml` workload: native MPS, seed 67, float32,
  batch 128, 65 tokens, five warmups and twenty measured samples per row.
  Timing, operator counting and synchronized memory observations are separate.
  No correctness tests ran concurrently with the timed benchmark commands.

  The session-only typed comparison checker validated all rows in the two
  S11.1 reports, four S11.4 baseline/candidate reports and two fresh reports:
  identical configurations, environments, resolved recipes, settings and
  controlled-dispatch counts; 5,600 positive finite samples; recomputed
  summaries/throughput; and memory observation shapes. Controlled balanced
  dispatch requested/retained 16,640 assignments. Overloaded dispatch requested
  16,640, retained 10,400 and rejected 6,240 in every report. FFN rows do not
  record executed assignment counts, so do not describe their realized work
  as independently measured or infer gains from expert count alone.

  Per-candidate attribution uses distinct evidence levels, not additive
  speedup claims. S11.2's shared-statistic and isolated logging measurements
  are retained as the reviewed historical findings above; their raw reports
  are not in the local benchmark directory. Fresh top-1/top-2 metric profiles
  retain `aten::mean` 8-to-3 and `aten::eq` 8-to-4 reductions against S11.1.
  S11.3's independently benchmarked soft operator/router/allocation components
  retain `aten::item` reductions 5-to-1, 6-to-2 and 8-to-1. Corrected soft FFNs
  record 16-to-9, not the earlier pre-guard 16-to-8: the necessary finite/
  nonnegative computed-gate check remains in place. S11.4's incremental
  baseline/candidate reports isolate its dispatch changes after S11.2/S11.3;
  fresh metric forwards retain four `index_fill_` and four `index_add_` calls
  instead of repeated indexed marking and out-of-place accumulation.
  Operator counts are CPU-visible dispatch events, not MPS kernel durations.

  Existing CPU model/benchmark and loss/metric integration regressions passed,
  covering reference mathematics, raw gates/ties, capacity/dropping, separate
  gradients, output ownership, current diagnostics, token-weighted reductions
  and stage/epoch resets. Selected native-MPS routing, dispatch, budget,
  dropout and gradient references also passed. No tests, expectations or
  numerical tolerances changed. The comparison checker passed Ruff lint,
  formatting and `ty`. MPS nondeterministic scatter/indexing warnings remained
  visible; exact MoE replay is not newly established.

  Independent read-only reviewer `s11-6-performance-review` verified the
  report hashes, arithmetic, memory/dispatch/operator claims and existing
  reference assertions. No implementation defect, test defect, contract
  ambiguity or must-fix misleading claim was found within scope. The reviewer
  classified the cause of the two top-1 backward increases as insufficiently
  evidenced; those increases remain explicitly unresolved above.
- **Consequence:** Keep the reviewed production code and zero-worker recipes
  unchanged, with the reported latency increases and memory trade-offs visible.
  Grouped/batched expert execution remains unimplemented, bypassing computed-
  gate validation remains rejected, and persistent workers remain unauthorized.
  Do not extrapolate these component measurements to whole-training speedups,
  model-quality equivalence, peak memory, sustained loader throughput or CUDA.
  Isolating the cause of the unresolved timing increases would require further
  approved measurements rather than speculative code changes.

### 2026-10-19 · Implementation · Fresh top-1 backward comparisons
- **Context:** S11.6 follow-up after the owner requested investigation of the
  two slower top-1 forward/backward cases. The owner approved source-isolated
  historical comparisons, bounded full-context/phase diagnostics if needed,
  numerical equivalence checks and independent review. Production code,
  tests, recipes and the branch were not changed for measurement.
- **Observation:** The earlier 20-23% no-diagnostics and approximately 12%
  auxiliary-loss increases were not consistently reproduced in fresh,
  counterbalanced comparisons. Current no-diagnostics execution was faster in
  every focused round. Auxiliary execution was faster twice and slower once;
  that slower round must not be discarded. Round medians below are
  milliseconds for the complete forward/objective/backward workload.

  | Case | Fresh S11.1 baseline | Before dispatch optimization | Current |
  | --- | --- | --- | --- |
  | No diagnostics | 9.317 / 9.348 / 9.272 | 9.291 / 9.247 / 9.284 | 8.895 / 8.942 / 8.857 |
  | Auxiliary loss | 9.701 / 9.683 / 9.720 | 9.691 / 9.654 / 9.702 | 9.430 / 9.365 / 10.745 |

  Current no-diagnostics latency was 4.35-4.53% lower than the fresh baseline.
  Auxiliary latency changed -2.79%, -3.28% and +10.54%; its median of round
  medians was 9.430 ms versus 9.701 ms. The unchanged dense forward/backward
  control varied between -0.31% and +0.25%, while its forward-only medians
  varied more. These are three process-level rounds, not sixty independent
  trials obtained by pooling each round's twenty samples.

  A fresh baseline/current pair in the original full-suite context also
  failed to reproduce either increase: no-diagnostics measured 9.449 versus
  8.927 ms (-5.53%), auxiliary measured 9.705 versus 9.271 ms (-4.47%).
  This pair reproduced the original case order, not the CLI's complete import/
  startup context. It cannot isolate case-order or driver-initialization
  effects. Because no persistent slowdown was reproduced, the conditional
  extra-barrier phase diagnostics were not run.

  The original slower measurements remain valid observations from that
  session, but their comparison against historical baselines does not
  establish a consistent code regression. Timings vary across runs/contexts;
  the new driver and session do not isolate the original discrepancy's cause.
  A specific physical cause such as thermal/power state, contention or backend
  scheduling was not measured and must not be asserted.
  This result neither proves universal performance improvement nor justifies
  silently removing the auxiliary outlier.
- **Evidence / reasoning:** The session-only harness exported package sources
  at `0296cbe` (S11.1), `df68304` (before S11.4) and `94cb161` (current).
  Every export used the same benchmark package from `94cb161`. All forty-five
  Python files per resulting snapshot were checked against the declared Git
  blobs; SHA256 manifests and loaded-module paths were recorded, rejecting
  imports from the editable worktree. Source and harness revisions are
  separate provenance fields, not the driver's repository revision.
  Between `df68304` and `94cb161`, the production delta is only the three
  dispatch accumulation/marking line replacements.

  Three fresh-process rounds rotated source order as baseline/pre/current,
  pre/current/baseline and current/baseline/pre. All used the unchanged
  recipe dimensions, native MPS, seed 67, float32, five warmups and twenty
  samples, with no concurrent correctness tests. Focused cases were dense,
  top-1 without diagnostics and top-1 auxiliary, each in forward and
  forward/backward modes. Inputs, objective weights and initial parameters
  had identical hashes across all versions and the full-context pair.

  Untimed hooks on real experts verified identical retained token counts
  `[2251, 1961, 2099, 2009]` in both top-1 cases: all 8,320 requested
  assignments executed, with zero overflow and capacity 2,600. No behavior
  under test was replaced. Before collecting timings, a hook smoke found an
  instrumentation error counting the singleton batch axis instead of token
  positions; counting all non-feature elements corrected that harness error,
  not a production implementation or expected-value change.

  Separate CPU probes used batch two with the same recipe model dimensions
  and seed. Outputs, auxiliary values, input/router/expert gradients and
  gradient connectivity matched the baseline with `rtol=1e-5`, `atol=1e-6`;
  the observed maximum absolute difference was zero. This is CPU numerical
  evidence, not exact deterministic MPS replay. Existing independent top-k,
  output-ownership and analytical balancing-gradient references passed on CPU
  and native MPS without changing tests or tolerances.

  The local, gitignored
  [analysis report](artifacts/benchmarks/s11-6-ab-analysis.json) records
  source/workload validation, numerical results, all rounds and hashes of the
  nine `s11-6-ab-r{1,2,3}-{baseline,pre-dispatch,current}.json` reports and
  the two `s11-6-ab-full-{baseline,current}.json` reports in the same directory.
  The typed analysis checked all 2,480 positive finite timing samples and
  recomputed their summary statistics. Both session scripts passed Ruff
  lint/format and `ty`; source snapshots never became repository changes.

  Independent read-only reviewer `top1-ab-review` verified the source/blob
  manifests, common harness and import isolation, report hashes, timing
  arithmetic, CPU bundles and post-timing hook boundaries. No must-fix defect
  or overclaim was found. The reviewer classified the original physical/
  driver cause and universal absence of regression as insufficient evidence,
  not an implementation defect, test defect or contract ambiguity. The
  conclusion remains bounded accordingly; the auxiliary outlier and CLI
  startup limitation remain explicit.
- **Consequence:** Do not roll back or alter dispatch based on the original
  cross-session increases. Keep the code unchanged and qualify those initial
  findings with the fresh results and remaining auxiliary variability.
  Further explanation of the original session's physical timing cause would
  require new evidence, not a speculative implementation fix.

### 2026-10-19 · Architecture · Group MoE components without splitting model variants
- **Context:** Approved model-package maintenance outside the numbered plan;
  implementation commit `bac3590`.
- **Observation:** MoE-specific modules now live under
  `src/moe_experiments/models/moe/`, with mirrored component tests.
  Discrete and soft routing share the MoE FFN and dispatch engine. The expert
  bank still constructs the shared dense FFN; attention, embedding,
  Transformer block and ViT stay in the parent package.
- **Evidence / reasoning:** Existing CPU model and consumer integration tests
  pass before and after relocation. An AST comparison against the base commit
  confirms unchanged implementation bodies, signatures and test expectations
  after accounting for import-path changes and import ordering, including
  subprocess snippets. Lint, formatting, type checks and commit hooks pass.
- **Consequence:** Import MoE components from their defining modules, such as
  `moe_experiments.models.moe.ffn.MoEFFN`. No compatibility aliases, new model
  abstractions, configuration changes or numerical changes were introduced.
  Historical plan entries retain their original paths; current documentation
  points to the new package. Accelerator behavior was not rerun in this
  structural-only step.

### 2026-10-23 · Architecture · Shared production classification assembly
- **Context:** Approved unnumbered maintenance on
  `refactor/share-production-assembly`; implementation `9164ab2`, focused
  verification `491b8f2`. The owner approved a behavior-preserving red-stage
  waiver, baseline checks and separate implementation/test/documentation stages.
- **Observation:** Training and final test evaluation now use
  [build_classification_module](src/moe_experiments/training/build.py) for
  coupled ViT and classification-module construction from resolved configuration.
  Model construction still occurs inside the configured device context, followed
  by classification-module construction outside it. Early soft auxiliary-loss
  guards remain in both callers so rejection ordering is unchanged.
- **Evidence / reasoning:** Existing CPU training, evaluation, classification,
  tracking and ViT tests pass before and after extraction without changes to
  their expectations. A tiny real fixed-soft check passes on CPU and MPS:
  parameters start on the requested device, fixed budgets introduce no learned
  allocation, and strict state loading preserves a selected temperature distinct
  from the configured endpoints and reproduces finite logits.
- **Consequence:** Keep recipe interpretation for the two cooperating model
  objects in one orchestration module, not a constructor-argument dictionary or
  a generic factory. Configuration loading, seeding, device checks, data,
  tracking, selected-state restoration and once-only evaluation remain caller
  responsibilities. Benchmarks, numerical implementations, state keys and
  dependencies are unchanged. No owner datasets or full training runs were used;
  this verification does not establish CUDA behavior or accelerator training
  reproducibility.

### 2026-11-15 · Architecture · MLflow-owned outputs with recoverable staging
- **Context:** Documentation-only storage contract; no experiment, dataset or
  training run. Resume execution is a separately planned contract.
- **Observation:** The owner chose MLflow as the permanent home for run outputs,
  persistent staging for working files, and indefinite retention of incomplete
  staging until an explicit discard decision. Successful runs retain both the
  selected best and latest full checkpoints. Existing runs need no compatibility
  or migration. A fingerprint of material inputs identifies repeated jobs.
- **Evidence / reasoning:** The current best checkpoint can precede the final
  training epoch, so it is not necessarily a useful latest recovery point.
  Lightning currently uploads retained checkpoints at finalization; failed
  publication or abrupt interruption can leave staging as the only local
  recovery material. A configuration-only fingerprint could mistake changed
  code or a changed split for an unchanged job. Evaluation reserves its source
  before inference, so publishing a safely staged result must not rerun inference.
- **Consequence:** The future storage contract requires integrity-checked
  publication, separate best/latest roles, epoch-boundary recovery state and
  explicit handling of matching failed jobs. Database and artifact backups remain
  necessary. Fingerprint canonicalization, implementation interfaces and the
  complete cross-attempt resume workflow need separate Plan approvals; this
  documentation does not claim that storage or resume has been implemented.

### 2026-11-15 · Architecture · Recover a failed final evaluation
- **Context:** Storage-contract review; no test evaluation was run.
- **Observation:** The owner chose to permit an explicitly requested full-test
  retry when a failed or interrupted evaluation has no complete staged result.
  A complete staged payload is published without repeating inference.
- **Evidence / reasoning:** An infrastructure failure during inference can
  otherwise leave a successfully trained model without a final test result.
  The retry is a deliberate exception to the current once-only inference rule;
  previous partial test exposure is not erased by the retry.
- **Consequence:** Preserve the source reservation and prior attempt records,
  use the same checkpoint and evaluation settings, and disclose retries. Do not
  retry automatically, repeat a successful evaluation or tune on test results.
  The current implemented reservation remains unchanged until the future storage
  contract is implemented.

### 2026-11-15 · Architecture · Resume interrupted training as a linked attempt
- **Context:** Documentation-only resume contract after the MLflow-owned storage
  design; no training or test evaluation. Resume remains unimplemented.
- **Observation:** The owner chose explicit resume of interrupted/failed runs
  toward the original budget, a new linked MLflow attempt, and same-stack replay
  verification on supported deterministic configurations. Extending completed
  runs is outside this contract.
- **Evidence / reasoning:** Best-validation and latest recovery checkpoints can
  represent different epochs. A failed attempt can also contain metrics from
  work after its last valid recovery point; retaining every record as if it were
  part of the resumed trajectory could corrupt best-checkpoint selection.
  Current loader generators advance across epochs and require restoration; a
  fresh seed alone does not recover their previous state.
- **Consequence:** Reconstruct the committed history across attempts, preserve
  prior records and staging, and redo uncommitted work. Verify full state and
  data/augmentation replay where supported; do not promise exact MPS MoE replay.
  Defining concrete interfaces, checkpoint mechanics and numerical criteria
  remains subject to future implementation Plan gates.

### 2026-11-15 · Architecture · Fingerprint inventory and commit-by-record staging
- **Context:** S12.1 (documentation only); no code, training or evaluation.
- **Observation:** The fingerprint covers the resolved configuration without
  `name`, the parsed ordered split, SHA-256 digests of the three dataset
  archives, working-tree bytes of the package sources, `pyproject.toml`,
  `uv.lock`, `.python-version` and `Taskfile.yml`, and installed toolchain
  versions. Staged checkpoints are committed by atomically replacing a small
  recovery record after the uniquely named checkpoint is verified.
- **Evidence / reasoning:** Hashing the parsed split rather than its file bytes
  keeps formatting from changing job identity. Content hashes, not Git commit
  or dirty flag, detect uncommitted edits. Including all package sources and
  `Taskfile.yml` is conservative: an unrelated edit starts a new job instead of
  letting a changed behavior reuse a prior run, as the current Task checksums
  already do. A checkpoint and record are two files, so only an atomic record
  replacement after the checkpoint is durable leaves the previous pair valid.
- **Consequence:** Later steps implement this inventory as schema version 1; any
  inventory change increments the version. Exact CLI options, MLflow artifact
  layout and generator-state capture are decided at their own Plan gates.

### 2026-11-15 · Architecture · Git-tree fingerprint identity
- **Context:** S12.1 documentation maintenance; no code, training or evaluation.
- **Observation:** The approved fingerprint contract now uses the Git tree object
  ID for code identity and requires a clean worktree before computation. This
  supersedes the initial schema-version-1 selected-file content inventory;
  the fingerprint payload is now schema version 2.
- **Evidence / reasoning:** A tree object identifies the complete committed
  repository content without depending on commit metadata. Requiring no staged,
  unstaged or non-ignored untracked changes ensures the executed tracked files
  match that tree. The trade-off is conservative invalidation: tracked changes
  to tests, documentation or recipes also produce a new fingerprint.
- **Consequence:** S12.2 must verify clean Git state and use the explicit
  repository's tree object ID. Dataset, split, resolved configuration and
  environment inputs remain independently represented; ignored files are not
  part of the tree.

### 2026-11-15 · Architecture · Flat fingerprint environment payload
- **Context:** S12.1 documentation maintenance; no code, training or evaluation.
- **Observation:** The schema-version-2 `environment` value is a flat JSON
  object. Platform values and each runtime dependency version use direct keys;
  dependency keys match the lowercase names in the fingerprint inventory.
- **Evidence / reasoning:** Direct keys make every environment value explicit
  without adding a nested wrapper that was not specified in the inventory.
  This completes the payload shape before any schema-version-2 fingerprint is
  implemented or produced.
- **Consequence:** S12.2 must emit this flat environment object. The schema
  remains version 2; canonical JSON sorting applies to all of its direct keys.

### 2026-11-15 · Architecture · Latest binds a recoverable Best selection
- **Context:** S12.3 pre-implementation contract clarification; no code, training
  or evaluation.
- **Observation:** The future Latest record binds a complete Best recovery-record
  snapshot for its epoch boundary. The latest full checkpoint preserves the
  ordered validation-history prefix and corresponding best-selection state.
  Recovery-record schema remains version 1; fingerprint schema remains version 2.
- **Evidence / reasoning:** Independent record replacements alone leave a crash
  window: Best may advance at an improving epoch while Latest still names the
  previous boundary. Deleting the previous Best then destroys the compatible
  selection needed by that boundary. Copilot Fusion High's read-only contract
  review confirmed the ambiguity. An embedded immutable Best snapshot, together
  with retaining the previous Best checkpoint until Latest commits, preserves
  the old recovery pair without introducing a third mutable manifest. History
  also supports checking the earliest maximum rather than trusting a filename.
- **Consequence:** Commit Best first on improvement, but defer removal of its
  superseded checkpoint until Latest is durably committed. Recover from Latest's
  bound Best even if `best.json` is ahead, and require agreement before writing
  completion. S12.3's implementation, generator capture and flushing mechanics
  remain subject to a separate Plan gate.

### 2026-11-15 · Architecture · Inherited Best has attempt-local ownership
- **Context:** Approved extension of the S12.3 documentation clarification;
  no resume implementation, training or evaluation.
- **Observation:** Future resume copies the predecessor's selected Best
  checkpoint bytes unchanged into the new staging workspace and creates a
  Best record owned by the new attempt. Its source run ID and complete source
  recovery record remain immutable lineage metadata.
- **Evidence / reasoning:** The same-run Latest/Best binding would conflict with
  literally copying a predecessor-owned record into a new attempt. Copilot
  Fusion High identified this cross-attempt ambiguity. Separate record ownership
  and checkpoint origin preserve the same-run binding while retaining the
  selected epoch, update, score, fingerprint and byte identity. Attempt-local
  copies also support publication without depending on failed-run staging.
- **Consequence:** New Latest binds the attempt-local Best record. Preserve
  predecessor records and original checkpoint provenance; exact lineage
  serialization remains for the future resume Plan gate. This clarification
  does not enable resume or change either schema version.

### 2026-11-15 · Implementation · Epoch-boundary staging and durability
- **Context:** S12.3, green commit `5277c5a`; synthetic CPU tests and local
  MLflow only. The existing training command is not wired to the new callback.
- **Observation:** The standalone callback records validation at validation-end
  and saves at train-epoch-end. It accepts the project's update-indexed scheduler
  and a single end-of-epoch validation, but rejects unsupported scheduling.
  Best commits before Latest on improvement; old checkpoint removal follows the
  durable Latest record replacement.
- **Evidence / reasoning:** Installed Lightning 2.6.6 runs validation inside its
  training batch loop; validation-end alone can also mean sanity or mid-epoch
  validation. Its local checkpoint writer uses a filesystem transaction but
  does not explicitly sync checkpoint bytes or directory entries. The callback
  syncs both, syncs a temporary record before replacing the target and syncs its
  directory afterwards. On macOS, regular files use `F_FULLFSYNC`; other local
  platforms use `fsync`. Controlled filesystem failures and independent
  checkpoint/hash checks passed; these are not power-loss tests.
- **Consequence:** The staged Latest embeds Best and protects the validation
  history. Publication, a completion marker, CLI integration and actual resume
  remain later work. Filesystem and hardware guarantees remain prerequisites;
  the tests do not establish crash durability on every storage device.

### 2026-11-15 · Implementation · Loader and process RNG snapshots
- **Context:** S12.3, green commit `5277c5a`; no full training or resume run.
- **Observation:** The DataModule now saves all three independent loader
  generator states in Lightning checkpoints. The staging callback additionally
  captures Python, PyTorch CPU and active-accelerator RNG state; soft temperature
  remains a model buffer. NumPy RNG state is not captured under the approved
  scope, although Lightning seeds it when available.
- **Evidence / reasoning:** Lightning's full checkpoint includes DataModule and
  callback state, but does not itself capture process RNG state. Existing
  generators advance between epochs; a new seed is not their saved state. Real
  temporary loader tests restored the next augmented CPU batches with zero and
  one worker, including a capped preceding iterator. The staging tests inspect
  full checkpoints and the independently observed CPU RNG state.
- **Consequence:** Do not infer end-to-end interrupted-training replay from these
  snapshots. Applying global RNG state at the correct continuation point and
  verifying cross-attempt replay remain future resume work. Accelerator RNG
  capture and exact accelerator replay were not exercised in this step.
  Superseded by [the MPS staging RNG snapshot check](#2026-11-15--verification--mps-staging-rng-snapshot).

### 2026-11-15 · Verification · MPS staging RNG snapshot
- **Context:** S12.3, green commit `5277c5a`; selected synthetic dense MPS test.
- **Observation:** The selected staging lifecycle passed on MPS, including the
  active-device RNG snapshot comparison. This corrects the earlier statement
  that accelerator RNG capture was not exercised in this step.
- **Evidence / reasoning:** `uv run pytest --no-cov --device=mps
  'tests/training/test_staging.py::test_epoch_records_bind_best_and_full_latest_state[worsening]'`
  compared staged state and RNG snapshots with independently captured epoch
  state using a short local synthetic fit.
- **Consequence:** This does not verify interrupted-training replay or exact MPS
  MoE behavior. CUDA and the other MPS staging cases remain unexecuted.

### 2026-11-15 · Implementation · Staging preflight and consistency limits
- **Context:** S12.3 follow-up; implementation commit `09205ab` and separately
  approved staging-test corrections; no full training run.
- **Observation:** Staging now rejects unsupported active devices and compares
  the effective Trainer's device, precision, logging cadence, epoch budget,
  batch limits, accumulation and clipping settings with the corresponding
  fingerprint configuration. Integer batch caps remain distinct from float
  fractions. The check is intentionally partial; S12.5 must bind the model,
  optimizer parameters, data, split, dataset, repository and environment.
- **Evidence / reasoning:** Independent review found that an unsupported device
  could otherwise omit accelerator RNG state and that the staging integration
  fixture fingerprinted gradient clipping at 1.0 while Lightning's Trainer had
  clipping disabled. The fixture now sources Trainer settings from the same
  ExperimentConfig; the production entrypoint already passed its configured
  clipping settings. A separate test correction uses `.to(device="meta")` so
  Lightning's module-device metadata reaches the unsupported-device branch.
  The preflight tests, related CPU tests and selected dense MPS staging test
  passed. The meta device is a test sentinel, not unsupported accelerator
  hardware.
- **Consequence:** S12.3 remains standalone; the existing CLI, publication and
  resume flows are unchanged. Lightning saves the checkpoint inside
  `on_train_epoch_end` before its fit-loop completed-epoch counter advances, so
  restore semantics remain a resume requirement. Controlled checkpoint-path
  failures do not exercise record-replacement or cleanup failures, and these
  tests do not establish physical power-loss durability.

### 2026-11-16 · Implementation · Fail closed on incomplete Trainer fingerprints
- **Context:** S12.3 follow-up; specification commit `79691bd`, red commit
  `d6bf0d6`, green commit `f04d0c4`; no full training run.
- **Observation:** Staging now requires each compared Trainer setting to be
  present in the fingerprint configuration and validates the runtime and
  optimization sections with their existing Pydantic schemas. Only explicit
  null train/validation caps are accepted as full-loader settings; missing keys
  are not treated as null. Fingerprint and recovery schema versions are
  unchanged.
- **Evidence / reasoning:** Independent review showed that an omitted epoch,
  clipping or batch-limit key could otherwise match a Trainer's `None` or
  full-loader setting. Eight red regressions reproduced these cases and invalid
  schema values; the final preflight and related CPU tests passed, as did a
  selected dense MPS staging check. Normal `compute_fingerprint` output is
  already complete, but the callback accepts a `FingerprintResult` directly.
- **Consequence:** Malformed direct inputs fail closed without expanding S12.3
  into full model, optimizer, data, split, dataset, repository or environment
  identity validation. Independent review also noted that the Latest checkpoint
  test does not yet assert serialized selection state; that coverage item remains
  a separate follow-up.

### 2026-11-16 · Implementation · Verify fingerprint digest before staging
- **Context:** S12.3 follow-up; specification commit `ded24d4`, red commit
  `4ad0dfc`, green commit `032cf41`; no full training run.
- **Observation:** Fit setup now recomputes the digest from the entire payload
  using the existing canonical encoder and rejects a mismatch before creating
  the staging directory. Public interfaces and schema versions are unchanged.
- **Evidence / reasoning:** Independent review found that a directly supplied
  `FingerprintResult` can contain a stale digest because its payload is mutable.
  The red regression mutated the payload after callback construction and setup
  did not reject it. With the guard, the same test passes and confirms no
  staging directory was created; related CPU tests and a selected dense MPS
  staging check also passed.
- **Consequence:** The check binds the supplied digest to the payload at setup;
  it does not prove that the payload identifies the actual model, data, split,
  dataset, repository or environment. Those identities remain S12.5 work.

### 2026-11-16 · Architecture · Verified publication and recoverable cleanup
- **Context:** S12.4 standalone publication; contract `e20625e`, implementation
  checkpoint `25fc0c2` and green commit `624ba89`. No full experiment run.
- **Observation:** A post-fit completion marker binds the staged Best and Latest
  records and validation history. A manifest and MLflow tag protect the published
  artifact set, and FINISHED is recorded only after artifact readback succeeds.
  A finished run can verify the permanent copy and repeat interrupted cleanup
  without relying on a partially deleted staging workspace.
- **Evidence / reasoning:** Lightning finalizes loggers before fit teardown has
  fully returned, so its native success callback is too early to establish that
  training completed. An opt-in logger defers that status. The marker is written
  only after successful fit return; a crash before its creation cannot be
  automatically promoted, even when the final epoch was staged.
- **Consequence:** Current training and evaluation remain unchanged until S12.5
  and S12.6. Publication checks staged consistency, not full material-input
  identity. Synthetic CPU lifecycles do not establish physical power-loss
  durability, resume replay, or accelerator reproducibility.

### 2026-11-16 · Library · MLflow run artifact downloads may be copies
- **Context:** S12.4 test correction `963bdda`, independently reviewed and
  approved by the owner; local MLflow 3.16.1.
- **Observation:** `MlflowClient.download_artifacts` with a run ID and no
  destination passes through the `runs:/` repository, which creates a temporary
  download directory. Mutating the returned file need not mutate the stored
  artifact, even when the underlying artifact repository is local.
- **Evidence / reasoning:** The original corruption test changed that downloaded
  copy, so fresh recovery read the unchanged stored checkpoint. The corrected
  test safely resolves the run's local artifact URI, corrupts the actual stored
  file, and checks that FINISHED status and retained staging are preserved.
- **Consequence:** Distinguish a downloaded verification copy from the permanent
  local artifact when designing corruption and recovery checks. The corrected
  test exercises an injected cleanup failure, not a physical power failure.

### 2026-11-16 · Implementation · Close S12.4 tracking-isolation gaps
- **Superseded by:** the second S12.4 review evidence entry below.
- **Context:** S12.4 review follow-up; red commit `ee6b4e5`, green commit
  `392ce94`. Real local MLflow and synthetic CPU Trainer fixtures only; no
  owner training run or dataset download.
- **Observation:** Deferred publication now rejects symlinked database/artifact
  entries and artifact URIs that do not resolve to the owning run's directory.
  A fit-time `KeyboardInterrupt` is recorded as `KILLED` even without the
  optional interruption callback. Direct tests also protect unfinished artifact
  repair and metric-step validation, which were already implemented.
- **Evidence / reasoning:** The independent S12.4 review found that resolved
  storage paths could escape the configured directory or alias another run,
  and that interruption status depended on an optional callback. Real MLflow
  3.16.1 uses `<artifact-root>/<run_id>/artifacts`; inspection and local-run
  tests establish that path, rather than a new storage convention. Lightning
  invokes logger finalization inside its active `KeyboardInterrupt` handler;
  the real deferred-logger fit test verifies detection without a callback.
  Before the fix, the new tests showed the path/status gaps; the focused set
  and all training tests passed after implementation, with Ruff and `ty` checks.
- **Consequence:** Keep the tracking database and artifact root contained in the
  resolved tracking directory, preserve MLflow's per-run artifact isolation,
  and do not make standalone S12.4 status correctness depend on CLI callback
  wiring. Training-command integration remains S12.5.

### 2026-11-16 · Error · Second S12.4 review evidence
- **Context:** Checkpoint before the approved S12.4 test correction; current
  commits `ee6b4e5`, `392ce94` and `9f6a446`. No new test or implementation
  edits, dataset downloads or training runs have occurred in this follow-up.
- **Observation:** A second independent review found that a fit failure before
  Lightning initializes its MLflow logger can leave a deferred run `RUNNING`.
  It also found that the new artifact-repair test used the wrong checkpoint
  filename, and that raw SQLite URI interpolation misparses tracking paths with
  `?`, potentially selecting a database outside the configured directory.
- **Evidence / reasoning:** The reviewer traced Lightning's early finalization
  return and `prepare_data` ordering; the existing interruption test fails at
  epoch start, after logger initialization. The repair test uploads
  `mismatched-checkpoint.ckpt`, not the required `latest-<epoch>.ckpt`. A local
  SQLAlchemy/MLflow probe confirmed raw `?` truncates the database path, while a
  percent-encoded path selects the intended temporary database. The preceding
  208-test training suite passed, but these findings show its early-failure and
  artifact-repair assertions were insufficient.
- **Consequence:** Correct the artifact test at the required path, cover failure
  before logger initialization and reserved-character paths, then revise
  deferred finalization and SQLite URI construction. S12.4 remains unapproved;
  CLI integration and full experiment runs stay out of scope.

### 2026-11-16 · Implementation · Close second S12.4 review findings
- **Context:** S12.4 second review follow-up; checkpoint `86f3024`, test
  correction `089ee91`, red commit `75bc0f2`, green commit `af5cc52`. Synthetic
  CPU fixtures only; no dataset download or owner training run.
- **Observation:** Deferred finalization now initializes and rereads its existing
  run before native finalization, so an early fit error is not left `RUNNING`.
  SQLite tracking URIs percent-encode path characters in recovery, deferred and
  ordinary logger construction. The artifact-repair test now writes incorrect
  bytes at the required checkpoint path and verifies them before recovery.
- **Evidence / reasoning:** The independent review found that Lightning can
  finalize before native logger initialization, that the earlier repair test
  used an unrelated filename, and that raw `?` syntax can redirect SQLite.
  The red tests reproduced the early `RUNNING` status and missing run under the
  wrong database URI; the corrected artifact test verifies exact-path
  corruption and restoration. After implementation, focused regressions and all
  `tests/training` passed, with Ruff, format, `ty` and diff checks.
- **Consequence:** Keep the existing MLflow run as the sole status authority,
  encode filesystem paths instead of rejecting valid names, and preserve the
  standalone publication boundary. S12.4 still awaits independent and owner
  review; S12.5 CLI integration remains out of scope.

### 2026-11-16 · Library · Lightning staged checkpoint callback registration
- **Context:** S12.5 training integration; implementation checkpoint `dfa8351`.
- **Observation:** Lightning rejects a supplied `Checkpoint` callback when
  `enable_checkpointing=False`. With it enabled and the custom
  `EpochBoundaryCheckpoint` present, Lightning does not add its default
  `ModelCheckpoint`; the staged callback remains the checkpoint writer.
- **Evidence / reasoning:** The first CLI integration smoke raised Lightning's
  `MisconfigurationException` with checkpointing disabled. Inspection of the
  installed callback connector confirmed it checks for checkpoint callbacks
  before adding the default. With the custom staged callback and
  `enable_checkpointing=True`, the 258 training, pipeline and CLI tests pass;
  dense, top-2 and soft MPS CLI smoke cases also pass.
- **Consequence:** Keep checkpointing enabled alongside the staged callback;
  disabling it rejects the custom callback, while enabling it does not add an
  extra local checkpoint. Best/Latest staging and verified publication remain
  the only training checkpoint path.

### 2026-11-16 · Library · MPS MoE warning originates in the FFN module
- **Context:** S12.5 selected native-MPS training checks and the test-only
  warning-filter correction.
- **Observation:** Warning-mode top-2 MoE execution can emit the known
  `index_put_with_accumulate_mps` determinism warning from
  `moe_experiments.models.moe.ffn`, as well as an autograd warning from
  `torch.autograd.graph`. The existing test filter matched the MoE package
  itself but not its FFN submodule.
- **Evidence / reasoning:** The top-2 CLI smoke initially failed when the
  unfiltered warning was treated as an error. A bounded real-MoEFFN MPS probe
  attributed a warning to the FFN implementation and another to autograd; an
  independent review confirmed the filter's exact-module mismatch. Adding only
  the FFN submodule to the existing test-only message/category filter allowed
  both top-2 and soft MPS CLI smokes to pass.
- **Consequence:** Keep production `deterministic="warn"` without suppression;
  exact MPS MoE replay remains unsupported. The narrow test filter covers the
  known warning sources and does not imply deterministic replay.

### 2026-11-16 · Library · Capture Loguru output with a scoped sink
- **Context:** S12.5 verified-skip integration test correction.
- **Observation:** The CLI result's `output` and pytest's `capfd` capture did
  not expose the Loguru skip message during `CliRunner` invocation, even though
  pytest's outer captured stderr displayed it. Adding an in-memory sink to the
  real Loguru logger captured the message.
- **Evidence / reasoning:** The initial stdout assertion and an approved
  `capfd` attempt both missed the run ID/fingerprint. A scoped `StringIO`
  sink reproduced the actual Loguru message, while the existing tracking tests
  already use this public sink API for cleanup-error verification.
- **Consequence:** Capture application Loguru messages through a narrowly scoped
  real sink in CLI tests. Do not route production logs to stdout or create a
  stdout result contract.

### 2026-11-16 · Library · beartype rejects `typing.Self` in hooked modules
- **Context:** S12.6 green stage, `staged_evaluation._Results`.
- **Observation:** Test collection failed with
  `BeartypeDecorHintPep673Exception` because a pydantic `model_validator`
  returned `typing.Self`. The jaxtyping pytest hook decorates every
  `moe_experiments` function with beartype, and beartype accepts `Self` only
  inside a beartype-decorated class. Annotating with the class name instead
  then failed with `NameError` under eager evaluation.
- **Evidence / reasoning:** The collection error named the method and PEP 673.
  The config models already use `from __future__ import annotations` with the
  class name as the validator return type; following that convention let 80
  CLI, Task, tracking and staging tests collect and pass.
- **Consequence:** In package modules, annotate pydantic validators with the
  class name under `from __future__ import annotations`, not `typing.Self`.
  `ty` and `ruff` do not catch this; only hooked test collection does.

### 2026-11-16 · Implementation · S12.6 evaluation records and recovery
- **Context:** S12.6 staged evaluation, commits `c5119a3` to `a5a58b5`.
- **Observation:** Each evaluation attempt is an MLflow child run whose tags
  form its record. The source's `evaluation_run_id` tag is the permanent
  reservation, naming the first attempt. The only artifact is
  `evaluation/results.json`, with its digest in `results_sha256`; there is no
  manifest and no local result file. Recovery publishes a valid staged payload
  without inference. A new inference attempt requires explicit
  `--retry-inference` on the latest unfinished attempt with no staged payload.
- **Evidence / reasoning:** The owner chose tags over a separate record
  artifact and a single results artifact over a manifest at the Plan gate.
  The tests show:
  - preflight failures leave no reservation;
  - reruns of a verified attempt skip inference;
  - tampered results fail evaluate and both recovery forms;
  - a failed upload is published from staged bytes without inference;
  - a failed inference needs explicit retry, which yields a linked attempt 2.
- **Consequence:** Keep the reservation tag immutable and every attempt
  retained, so any repeated test-set inference stays visible through
  `evaluation_attempt` and `previous_evaluation_run_id`. Legacy evaluation
  artifacts and `build_mlflow_logger` were removed rather than migrated.

### 2026-11-16 · Error · Red test repeated the Loguru capture defect
- **Context:** S12.6 red commit `61ccfb1`, test correction `a5a58b5`.
- **Observation:** The verified-skip rerun again asserted the IDs in
  `CliRunner` output, although the evaluator logs them through Loguru. This is
  the defect already recorded for S12.5.
- **Evidence / reasoning:** Both parametrizations failed only at that
  assertion. The run log showed the skip message with both IDs. After
  independent review and owner approval, a scoped Loguru sink fixed the test,
  and all eight staged-evaluation tests passed.
- **Consequence:** When writing red CLI tests for log messages, use the scoped
  Loguru sink from the start.

### 2026-11-16 · Error · Test maintenance broke an unverified shared fixture
- **Context:** S12.6 maintenance commit `f6aee40`, correction `d79cabc`.
- **Observation:** Moving `make_case` to the staged-v1 store meant its run was
  already attached to a `DeferredPublicationMLFlowLogger`. The publication
  fixture built a second deferred logger on that run, and the lifecycle guard
  correctly rejected it. All 30 publication tests failed. The maintenance
  commit's verification covered only the edited test files, not
  `test_publication.py`, which imports `make_case`.
- **Evidence / reasoning:** The broad suite gave 212 passed and 30 failed,
  all with `Run is not a new running training attempt`. Removing the
  redundant logger passed all 30 in a scratch copy. Independent review
  confirmed the diagnosis, and the owner approved the correction.
- **Consequence:** When changing a shared test helper, verify every module
  that imports it (`grep` the helper name), not only the edited files.

### 2026-11-16 · Implementation · Orphan evaluation attempts stop evaluation
- **Context:** S12.6 independent review finding, commits `b34df88`, `71d4b93`
  and the following fix.
- **Observation:** `_reserve` creates attempt 1 before setting the source's
  `evaluation_run_id` reservation. An error or Ctrl-C between those writes
  leaves a FAILED orphan attempt and an apparently unreserved source.
  Previously, a rerun created a second attempt 1, after which attempt-chain
  validation failed permanently for both evaluate and recover.
- **Evidence / reasoning:** The code-review agent traced the window. A red
  test that builds the orphan state with the real MLflow client showed
  evaluate exiting successfully with a new attempt. After the fix, the test
  passes.
- **Consequence:** An unreserved source with runs tagged with its
  `source_run_id` stops before inference, naming the orphans. The owner
  resolves orphans manually; no automatic adoption or retry exists.

### 2026-11-21 · Implementation · Share sync without changing the commit operation
- **Context:** Durable run staging ticket 01; baseline `8a1226f`.
- **Observation:** Training and evaluation replace JSON records atomically.
  Publication instead links its completion marker without overwriting an
  existing marker and owns rollback if the post-link sync fails.
- **Evidence / reasoning:** Both paths flush and sync the open temporary file
  before publishing its directory entry, but replacement and exclusive linking
  are not interchangeable. The CPU baseline passed the three lifecycle test
  files in 371.48 seconds; the staged-evaluation file alone took 344.30 seconds
  in a separate run with timings. A six-minute limit was too short for the
  combined selection on this machine.
- **Consequence:** Share the file and directory sync operations but leave the
  completion marker's linking and rollback in publication. Allow more than
  six minutes for the combined lifecycle checks on this machine.

### 2026-11-21 · Implementation · Preserve the persisted epoch-boundary key
- **Context:** Durable run staging ticket 02; pre-change baseline `32f85be`.
- **Observation:** Lightning's inherited callback key was the class's qualified
  name, `EpochBoundaryCheckpoint`. Both Best and Latest used this literal.
- **Evidence / reasoning:** The existing completion and publication tests
  produced staged and published checkpoints before the change. The new code
  published the old staged run with identical checkpoint digests and verified
  the already-published run without rewriting its manifest or checkpoints.
  Inspecting newly generated checkpoints also confirmed the same literal key.
- **Consequence:** The key is an explicit format constant. The callback's name
  can change without invalidating existing staged or published checkpoints.

### 2026-11-21 · Architecture · Share evaluation publication after staging
- **Context:** Behavior-preserving evaluation publication refactor; baseline
  `6f1e296`.
- **Observation:** Fresh evaluation and recovery both validated staged results,
  published the file, and cleaned the workspace after confirmed success.
  Recovery from staged results does not need inference or prepared test data.
- **Evidence / reasoning:** The existing staged-evaluation tests verify that
  recovery publishes the original bytes without inference, rejects a mismatched
  payload, and cleans staging after success. Keeping this sequence private to
  staged evaluation avoids a new interface between Python files.
- **Consequence:** Both paths share the publication sequence. Inference and
  the initial write stay in fresh evaluation, while the CLI commands retain
  their distinct reservation and retry rules. A shared failure guard spans
  the initial write and publication in fresh evaluation so Ctrl-C between
  those operations still records an interrupted attempt.

### 2026-11-21 · Architecture · Share the training publication manifest rules
- **Context:** Behavior-preserving training publication refactor; baseline
  `184ba4d`.
- **Observation:** The writer assembled the artifact map while the verifier
  independently listed its required entries and checked the checkpoint names.
- **Evidence / reasoning:** Both paths now use the same manifest membership
  rule. The verifier still checks path safety before downloads and checks
  exact membership after reading the Best and Latest records.
- **Consequence:** A change to manifest membership has one owner. Unfinished
  recovery still reconciles artifacts, while finished-run verification never
  rewrites them.

### 2026-11-21 · Architecture · Share Best and Latest checkpoint evidence rules
- **Context:** Behavior-preserving checkpoint evidence refactor; baseline
  `9e1b9ec`.
- **Observation:** Epoch staging and publication independently declared the
  record fields, named the checkpoint, and encoded earliest-Best selection.
- **Evidence / reasoning:** Both paths now use the same record schema and
  selection rule. Staging compares only the incumbent and the new point;
  publication checks Best against the entire ordered history read from disk.
- **Consequence:** The rule can change in one place without coupling staging's
  durable write order to publication. Staged-v1 records and callback state
  still persist as plain data, and only a successfully returned fit can
  authorize creation of the separate completion marker.

### 2026-11-21 · Library · Runtime iterable checks can advance the Python RNG
- **Context:** Checkpoint evidence refactor; staging verifies that Latest
  captures the Python RNG state at the epoch boundary.
- **Observation:** The first post-change run failed three staging cases with
  an RNG mismatch. The failing selector accepted an iterable of validation
  points during checkpoint staging.
- **Evidence / reasoning:** A focused probe showed that calling the selector
  with the Jaxtyping/Beartype import hook installed advanced Python's RNG.
  Direct model validation and serialization did not reproduce the change.
- **Consequence:** The selector compares two explicit points. Staging compares
  them once; publication applies the same comparison in epoch order. The
  eight staging tests passed with the original assertions unchanged.

### 2026-11-21 · Architecture · Share training run failure recording
- **Context:** Behavior-preserving maintenance of staged training attempts.
- **Observation:** Run initialization and publication now use the same
  best-effort failure recording. The training command keeps one failure guard
  across fit, completion, and publication.
- **Evidence / reasoning:** Lightning 2.6.6 calls exception hooks before logger
  finalization. During normal Ctrl-C handling the logger can detect the
  interrupt itself, but if a later exception hook raises first, the interrupt
  callback can already have saved the original classification. An MLflow
  termination request can also commit before reporting an error to the caller.
- **Consequence:** Keep the interrupt callback and reread run status if a
  termination might already have occurred. Keep verified success and staging
  cleanup separate from failure recording.

### 2026-11-21 · Architecture · Isolate completed checkpoint evidence
- **Context:** Behavior-preserving maintenance on baseline `4adf8e5`,
  implemented in `53ab126`.
- **Observation:** Publication now consumes verified validation history without
  interpreting raw Lightning checkpoint state. The checkpoint evidence module
  owns checks for full state, Best and Latest agreement, ordered history, and
  the earliest maximum. Publication still owns the separate completion marker.
- **Evidence / reasoning:** The existing publication, staging, staging
  preflight, and evaluation suites passed on both versions with synthetic inputs
  and local tracking. Debtmap 0.24.1 reported a headline change from 507.67 to
  386.23. The two original function findings (68.47 combined) were replaced by
  findings of 12.81 and 11.75, and the 34.58 publication file-level finding
  dropped out. The listed scores sum to 454.13 before and 375.64 after; those
  totals differ from the headlines.
- **Consequence:** Staged and published verification share the checkpoint
  checks; neither the verified history nor the checkpoint files replace a
  persisted completion marker when recovering publication. This is not
  validation for interrupted-training resume.

### 2026-11-21 · Library · Wait for MLflow lifecycle writes
- **Context:** Audit finding 1; regression in `fb179b0`.
- **Observation:** Direct `MlflowClient` tag and metric writes inherit
  `MLFLOW_ENABLE_ASYNC_LOGGING` unless they specify `synchronous`.
- **Evidence / reasoning:** With background buffering enabled, the real
  SQLite integration test finished fitting but failed to read back the
  publication tags. A queued reservation can likewise be absent before
  evaluation begins.
- **Consequence:** Wait for lifecycle tag and evaluation metric writes without
  changing the process-wide logging preference.

### 2026-11-21 · Library · Task split checksums are keyed by label
- **Context:** Split freshness fix; regression in `c5122e3`, fix in `97de54d`.
- **Observation:** Task 3.54.0 stores one source checksum per label. The
  `generates` list checks whether the requested output exists; it does not
  associate the stored checksum with that path.
- **Evidence / reasoning:** After writing seed 42 to `one.json` and seed 43
  to `two.json`, requesting seed 43 for `one.json` left it at 42. The same
  regression passes when each output has its own label.
- **Consequence:** Hash the normalized absolute output path into the label.
  Keep the recipe in `sources` so changing it invalidates that output's
  single freshness record, even when switching back to an earlier recipe.

### 2026-11-22 · Architecture · Separate evaluation eligibility from effects
- **Context:** Behavior-preserving follow-up to the retry-parent fix; baseline
  `4598036`, implementation `f54173b`.
- **Observation:** Ordinary evaluation and recovery share attempt-link rules,
  but reach their decisions at different points in the command. Recovery
  checks finished history before looking for staged results.
- **Evidence / reasoning:** The unchanged CPU staged-evaluation suite passed
  before and after. It exercises reserved, orphaned, and deleted attempts;
  staged publication without inference; and explicit retry, including rejection
  of a predecessor with the wrong parent.
- **Consequence:** The eligibility module decides from supplied records and
  staged-result presence. The commands still obtain evidence and perform
  inference, writes, and cleanup; no storage or inference adapter is needed.

### 2026-11-22 · Library · A null MLflow tag is not an absent reservation
- **Context:** Independent review of the evaluation eligibility refactor;
  correction `9b0aa95`.
- **Observation:** Local MLflow can return a tag whose key is present but whose
  value is null. Using only `tags.get(...)` cannot distinguish that record from
  one with no reservation.
- **Evidence / reasoning:** A temporary SQLite MLflow store with a null
  reservation tag returned that value on run lookup; both corrected eligibility
  paths rejected it as inconsistent.
- **Consequence:** Preserve the key-presence check before interpreting the
  reservation value. A malformed reservation does not permit first inference.

### 2026-11-22 · Implementation · Preserve the original fit error
- **Context:** Deferred training failure recording; baseline `f8246a5`,
  corrected regression `1a8c656`.
- **Observation:** Lightning finalizes loggers before reraising a fit error.
  A second error during the MLflow termination write could therefore replace
  the exception that explains why fitting stopped.
- **Evidence / reasoning:** The original test omitted Trainer settings, allowing
  Lightning setup warnings to preempt its failure callback. The reviewed setup
  correction reused the fixture's epoch and logging settings and the existing
  train-loader advisory scope. With the corrected test, the unfixed logger
  surfaced the injected termination error; the fixed logger separately logged
  that error and the caller received the original fit exception object.
- **Consequence:** The deferred logger guards failure recording inside
  finalization, so Lightning and the CLI fallback share it. Preserve the run ID
  for diagnostics even if reading the run fails, and leave successful status to
  verified publication.

### 2026-11-22 · Architecture · Share MLflow run-status operations
- **Context:** Candidate 1, behavior-preserving maintenance; baseline
  `25604ae`, implementation `820fa6f`. No experiment runs.
- **Observation:** The private run-status module owns best-effort failure
  recording and strict FINISHED write/readback. The deferred logger can use
  its validated client and attached run ID before Lightning initializes its
  native logger. The active exception and the callback's saved interrupt flag
  still distinguish Ctrl-C from ordinary failures.
- **Evidence / reasoning:** A termination can commit before returning an error.
  The failure path rereads status when an earlier termination may have
  committed and leaves it alone if the read fails or the run is not RUNNING.
  The unchanged tracking, entrypoint, publication and staged-evaluation suites
  passed before and after, including early fit failure, interrupt status,
  original exception identity, a lost FINISHED reply, async logging and
  recovery. Ruff lint and formatting, type checking and Git whitespace checks
  passed.
- **Consequence:** Each publisher still verifies its own evidence and
  synchronous lifecycle tags before finishing, and cleans staging only after
  confirmed success. Explicit evaluation retry still requires the prior
  RUNNING attempt's FAILED write to succeed before creating its successor.

### 2026-11-22 · Architecture · Share artifact identity and readback
- **Context:** Candidate 2, behavior-preserving maintenance; baseline
  `6bb192b`, implementation `bd67a06`. No experiment runs.
- **Observation:** Checkpoint staging and verification need raw file measurement,
  not the publication model's positive-size check. Training and evaluation
  publication both need measured readback, but they compare different evidence
  depending on whether they are publishing bytes or checking a digest tag.
- **Evidence / reasoning:** The unchanged staging, publication,
  staged-evaluation and entrypoint suites passed before and after. They cover
  exact Best and Latest bytes, corrupt readback, unfinished-run replacement,
  finished-run rejection, and evaluation recovery without repeated inference.
  Ruff lint and formatting, type checking, Git whitespace checks and the
  implementation commit hooks passed.
- **Consequence:** `_artifact_files.py` owns measurement and measured download
  using the existing MLflow client. Callers still own validation order, which
  evidence to compare, and whether to repair or reject a mismatch.

### 2026-11-22 · Implementation · Share the epoch metric inventory
- **Context:** Candidate 1, behavior-preserving maintenance; baseline
  `ace3f0a`, implementation `1d5a430`. No full experiment runs.
- **Observation:** Epoch logging and publication now use the same names.
  The routing name order matches the logger's accumulated values, but
  publication still determines which keys are required from verified config,
  independently of what was logged. Per-layer top-k `aux_loss` remains a
  diagnostic even when the two auxiliary training keys are disabled.
- **Evidence / reasoning:** The unchanged module, publication, entrypoint
  and staged evaluation suites passed before and after. The same whole-`src`
  Debtmap 0.24.1 command scored 352.09 before and 325.63 after (−26.46).
  The 29.48-point `_metric_names` finding disappeared. The adjacent
  `_validate_run_contents` finding rose from 19.79 to 23.13, and the new
  naming module had no finding.
- **Consequence:** Change a naming rule in one place, but keep tests' expected
  persisted names independent so a shared naming mistake cannot hide behind
  agreement between logging and publication.

### 2026-11-22 · Implementation · Share data assembly, not lifecycle
- **Context:** Candidate 2, behavior-preserving maintenance; baseline
  `417c2e2`, implementation `0010c7a`. No full experiment runs.
- **Observation:** Training and staged evaluation now share constructor wiring
  and preflight checks. Training still validates a persisted split before
  fingerprinting and seeds only for a new attempt. Evaluation still uses the
  verified saved config, requires no split, and rejects invalid inputs before
  reserving a test attempt.
- **Evidence / reasoning:** The unchanged entrypoint and staged evaluation tests
  passed before and after, and the full CPU suite passed after the change.
  Whole-`src` Debtmap 0.24.1 fell from 325.63 to 300.77 (−24.86). The `train`
  finding fell from 41.76 to 28.12, the 11.22-point `_prepare_inference`
  finding disappeared, and neither helper had a finding.
- **Consequence:** Change shared settings forwarding or execution checks in
  `training/build.py`; keep path resolution, split policy, seed timing and
  tracking order visible in the callers. Read-only publication verification
  still retrieves checkpoint bytes before evaluation preflight; preflight
  remains before loading checkpoint state or mutating the tracking store.

### 2026-11-22 · Implementation · Share publication commit mechanics, not evidence
- **Context:** Prove publication once, maintenance Step 1; baseline
  `3ff78c2`, implementation `8fd0931`. No full experiment runs.
- **Observation:** Training and evaluation now use one synchronous tag write and
  readback sequence before recording FINISHED. Artifact evidence checks and
  cleanup remain with each publisher; FINISHED verification stays read-only.
- **Evidence / reasoning:** The unchanged publication, staged evaluation,
  entrypoint and tracking suites passed before and after. Whole-`src`
  Debtmap 0.24.1 fell from 300.77 to 268.38 (−32.39). The 32.39-point
  `_publish_files` finding disappeared, with no new findings.
- **Consequence:** Keep publication-specific evidence in the callers and apply
  changes to the tag commit sequence in one place.

### 2026-11-22 · Implementation · One record per published artifact
- **Context:** Prove publication once, maintenance Step 2; baseline
  `db9bc58`, implementation `74664cc`. No full experiment runs.
- **Observation:** Training publication uses one ordered list of artifact paths,
  sources and identities for manifest creation, upload reconciliation and
  verification. The manifest's own record joins the list after encoding, so
  both passes include it without adding a self-entry to the manifest.
- **Evidence / reasoning:** The unchanged publication and staged evaluation
  suites passed before and after. Whole-`src` Debtmap 0.24.1 stayed at 268.38
  with the same 16 findings, down 32.39 from the initial scan. The owner
  approved proceeding despite no incremental improvement.
- **Consequence:** Both passes read the source and identity from the same
  record. This simplifies bookkeeping but adds no measured debt reduction.

### 2026-11-29 · Implementation · JSON replacement and directory sync
- **Context:** Maintenance ticket 01, temporary JSON cleanup on failed writes.
- **Observation:** Before atomic replacement succeeds, a JSON write failure
  leaves the previous target intact. After replacement succeeds, a failure to
  sync the parent directory leaves the new file visible but its durability
  unconfirmed.
- **Evidence / reasoning:** The regression tests reproduced leftover temporary
  files on serialization, file-sync, and replacement errors without changing
  the target. The parent-directory sync runs after `os.replace` has consumed
  the temporary filename.
- **Consequence:** Clean up the temporary file on pre-replacement errors and
  report a directory-sync failure without attempting rollback.

### 2026-11-29 · Implementation · Check staging paths at fit setup
- **Context:** Maintenance ticket 02, shared staging workspace guards.
- **Observation:** POSIX `Path.name` treats a backslash as part of the name,
  and `mkdir(exist_ok=True)` accepts a symlink to an existing directory.
- **Evidence / reasoning:** The preflight regressions reproduced acceptance of
  a backslash ID and writes through a linked `staging/` directory. They create
  links after callback construction, so a constructor-only check is too early.
- **Consequence:** Validate IDs at construction and check both workspace path
  components at fit setup through the helper shared with publication and
  evaluation. The check assumes the existing sequential, single-owner workflow.

### 2026-11-30 · Implementation · Measure each staged checkpoint once
- **Context:** Maintenance ticket 03, duplicate hashing at epoch boundaries.
- **Observation:** Each saved Best or Latest checkpoint was read in full twice
  immediately after syncing. The second read could detect a change between
  reads, but could not prevent a change after the second read.
- **Evidence / reasoning:** The regression observed two measurements per saved
  file before the fix and one after it. It independently checks the recorded
  byte count and SHA-256 against the saved bytes.
- **Consequence:** Record the identity from one post-sync measurement. Keep
  completion and publication verification in place; no wall-clock savings were
  measured.

### 2026-11-30 · Implementation · Share Git output without sharing policy
- **Context:** Maintenance ticket 04, Git and JSON helper cleanup.
- **Observation:** Fingerprinting and run tracking used the same Git output
  pattern, but only tracking explicitly disabled pagination.
- **Evidence / reasoning:** Tracking already imports fingerprint helpers, and
  publication already uses the fingerprint module's JSON value type. Keeping
  both shared definitions there avoids a new utility module. The Git callers
  still choose whether to read the tree or commit ID and how to handle dirtiness.
- **Consequence:** Use one no-pager Git helper and one JSON value type. Keep
  training's clean-worktree requirement and evaluation's dirty provenance tag.

### 2026-11-30 · Implementation · Batch SoftMoE layer budget reads
- **Context:** Maintenance ticket 05; red `05ebd10`, green `3763439`.
- **Observation:** A six-layer SoftMoE ViT previously read each budget twice:
  once for the router cap and again for expert capacity. It also read a scalar
  to validate the budget vector. A single detached vector read now supplies
  all three decisions while the original tensors carry task gradients.
- **Evidence / reasoning:** The CPU regression observed twelve scalar budget
  reads before the fix. On CPU and native MPS, both ViT forward paths made one
  vector read and no scalar budget reads after it. Fixed and nonuniform learned
  budgets matched the standalone layer reference for logits, routing metrics,
  and task gradients, including allocation gradients.
- **Consequence:** This removes per-layer budget transfers, not the solver or
  gate-validity checks. The instrumentation counts Python tensor conversions,
  not backend-internal synchronization or wall-clock training speed.

### 2026-11-30 · Implementation · Test routing through the active forwards
- **Context:** Maintenance ticket 07, removal of unused model forwards.
- **Observation:** The gate-injection and auxiliary-only APIs had no production
  callers, but several tests used them to exercise shared dispatch and loss code.
- **Evidence / reasoning:** The soft metrics path accepts real router inputs,
  not arbitrary gate tensors. Equal logits and a fractional budget produce
  known raw weights and capacity, letting the test verify ties, rejected-token
  and gate gradients, and unused experts without bypassing the router. A second
  controlled projection verifies unequal request counts before capacity. The
  top-k metrics path still exposes the same differentiable pre-capacity loss.
- **Consequence:** Check routing and gradients through the active paths and
  keep the per-token reference independent of the dispatch engine. Arbitrary
  supplied-gate validation no longer belongs to the public contract.

### 2026-11-30 · Implementation · Expert lists support slicing
- **Context:** Maintenance ticket 08, ExpertBank step.
- **Observation:** Registering fresh DenseFFNs directly in a plain ModuleList
  fixes the slicing failure without moving experts to a different attribute or
  changing when they are initialized.
- **Evidence / reasoning:** The regression first failed with TypeError at
  `experts[:2]`, then confirmed the slice contains the same expert objects in
  order. A seed-0 MoEFFN had identical ordered parameter names, state-dict keys
  and tensors before and after the change, and strictly loaded its old state.
- **Consequence:** Use the ordinary ModuleList indexing and slicing interface;
  a slice selects existing experts rather than copying their weights.

### 2026-11-30 · Implementation · Test classification loss at the training step
- **Context:** Maintenance ticket 08, classification-loss step.
- **Observation:** The wrapper forwarded the logits, labels, mean reduction,
  and smoothing to PyTorch. The classification step already owns the choice
  of when to apply smoothing and when to add the MoE auxiliary loss.
- **Evidence / reasoning:** The retained dense step tests independently check
  the mean loss and head-bias gradient for train, validation, and test. The
  top-k and soft step tests cover auxiliary composition and the
  classification-only soft objective.
- **Consequence:** Call cross-entropy directly and test the stage policy where
  it lives. The deleted tests for extreme logits and smoothing boundaries
  exercised PyTorch's implementation through the wrapper.

### 2026-11-30 · Implementation · Measure stored bytes before matching artifacts
- **Context:** Maintenance ticket 01, training publication recovery.
- **Observation:** The publication manifest requires a positive byte count,
  but the file downloaded from MLflow may have been truncated to zero bytes.
- **Evidence / reasoning:** Both zero-byte regression cases originally raised
  a schema validation error. With raw digest and size comparison, recovery
  replaced the truncated file, and empty post-upload readback instead raised
  the publication verification error and left staging intact.
- **Consequence:** Keep the positive-size constraint for expected identities,
  not for measuring the bytes being compared against them.

### 2026-12-09 · Experiment · Reuse routing captures across offline views
- **Context:** S13.1, [class-conditioned routing analysis](docs/experiment_spec.md#future-class-conditioned-routing-analysis).
- **Observation:** Routing analysis is a separate pass over the official test
  set. Its trace keeps each token's ordered requests and actual dispatch
  decisions together so the same capture can answer questions about usage,
  patch ranks and top-2 pairs.
- **Evidence / reasoning:** Capacity is shared over a batch and across router
  choice ranks. Rebatching can change which requests run; per-expert totals
  alone cannot show whether two requests came from the same patch or which
  rank survived.
- **Consequence:** Match official evaluation's batches and reuse the verified
  trace for different offline views. Report capture and evaluation as separate
  test-set passes when both are run.

### 2026-12-09 · Implementation · Packed choices preserve raw gate weights
- **Context:** S13.2, [routing capture](docs/experiment_spec.md#routing-capture).
- **Observation:** Each token's parallel expert IDs, retained flags and raw
  gate weights share a slice specified by two offsets. Gate weights for
  dropped choices are preserved as well as weights for executed choices.
- **Evidence / reasoning:** Choice positions preserve the first versus second
  distinction without promoting a surviving choice. Raw gates cannot be
  reconstructed from IDs. Offsets permit variable choice counts in a future
  format-compatible capture and use only the existing PyTorch stack.
- **Consequence:** Counts, ranks and pairs can use the same trace; a later
  weighted view can use the saved probabilities without another test pass.
