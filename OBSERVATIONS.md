# Observations

What we learn while building and running the experiments: results and their
likely causes, effects of architecture choices and data protocols, non-obvious
implementation decisions, library limitations and errors that took effort to
solve. Rules for this file are in [AGENTS.md](AGENTS.md) ("Observations log").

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
