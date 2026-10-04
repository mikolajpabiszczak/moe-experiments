# AGENTS.md

Instructions for AI coding agents working in this repository.

## Purpose

This repository contains small-scale experiments comparing dense Vision
Transformers with sparse Mixture-of-Experts (MoE) variants on CIFAR-100.
The MoE layer replaces only the FFN of each Transformer block; everything else
(attention, data, training recipe) stays identical, so differences in results
can be attributed to the FFN design.

The owner wants to understand every line of code. Optimize for readability and
small, reviewable steps over speed or cleverness.

## Key documents

- [docs/moe_cifar100_conversation.md](docs/moe_cifar100_conversation.md):
  design and experiment specification; the source of truth. If code and this
  document disagree, stop and ask.
- [docs/implementation_plan.md](docs/implementation_plan.md): ordered list of
  implementation steps and their status.
- [OBSERVATIONS.md](OBSERVATIONS.md): running log of findings: experiment
  results and their causes, architecture/data-protocol effects, implementation
  choices, library limitations, common errors.

## Rule #1: Step protocol (always applies)

Work proceeds in small steps listed in
[docs/implementation_plan.md](docs/implementation_plan.md). Every step follows
the gates below. This applies in every mode, including autopilot, auto-approve
and background runs. Never skip, merge or batch gates. "Ask the user" means:
ask, then stop until they answer (use your question tool if one is available).

1. **Plan (gate).** Before changing any file, present a mini-plan:
   - the goal of the step and the files to create or modify;
   - public interfaces (function/class signatures, config fields);
   - success criteria: how the result will be verified;
   - assumptions;
   - open decisions, each with options and a recommendation.

   Ask the user to approve. Make no file changes before approval.
2. **Implement.** Change only what was approved (see "Change discipline").
   Mark the step as done in `docs/implementation_plan.md`.
3. **Verify.** Run the smallest relevant checks (see "Commands") and keep their
   output.
4. **Review (gate).** Present the review summary (see "Review summary") and ask
   the user to approve. If they request changes, apply them, verify again and
   ask again.
5. **Commit (user only).** The user commits. Agents never run git write
   commands. Suggest a commit message, then wait until the user confirms the
   commit before starting the next step's Plan gate.

**One step = one concept = one commit.** If a step turns out bigger than
planned, stop, propose a split and go back to the Plan gate.

**Also stop and ask when:** verification fails for reasons outside the step's
scope; the design document is ambiguous or seems wrong; a new dependency, a
dataset download or a run longer than a smoke test would be needed.

## Change discipline

Based on Andrej Karpathy's observations on common LLM coding mistakes.

- **Think before coding.** State your assumptions. If a request can be read in
  more than one reasonable way, present the options instead of silently
  picking one. If a simpler approach exists, say so.
- **Simplicity first.** Write the minimum code that meets the approved plan.
  No speculative features, options, abstractions or "future-proofing". No
  error handling for situations that cannot happen.
- **Surgical changes.** Touch only what the step requires. Don't reformat,
  rename, refactor or "improve" nearby code, comments or docs. Match the
  existing style. Remove only what your own change made unused. If you notice
  an unrelated problem, mention it in the review summary instead of fixing it.
- **Goal-driven.** Turn the step into checks that can be verified (usually
  tests) and don't report it as done until they pass.

The test: every changed line must trace back to the approved mini-plan.

## Never do

- Run git commands that change repository state (`add`, `commit`, `push`,
  `pull`, `merge`, `rebase`, `reset`, `restore`, `checkout`, `switch`, `stash`,
  `tag`, creating or deleting branches), or tools that commit or tag (e.g.
  `cz bump`). Read-only commands such as `git status`, `git diff` and
  `git log` are fine.
- Edit `uv.lock` by hand or install packages with `pip`. Use `uv` (see
  "Dependencies").
- Add datasets, model checkpoints, MLflow run data or other large binary files
  to the repository.
- Download datasets or start a run longer than a smoke test without asking.
- Delete or move files outside the step's scope.
- Put secrets, tokens or machine-specific absolute paths in code or configs.
- Silence checks to make them pass: no `# ty: ignore`, `# type: ignore`,
  `# noqa`, `pytest.skip`, `xfail` or weakened assertions without the user's
  approval. If approved, ignores must name the rule (`# ty: ignore[rule]`);
  `# type: ignore` has no effect in this project.
- Use mocks, monkeypatching or fake implementations of the code under test (or
  of PyTorch) in tests. Any test double requires the user's approval at the
  Plan gate (see "Testing").

## Tech stack

| Concern                 | Tool                                                               |
| ----------------------- | ------------------------------------------------------------------ |
| Language                | Python 3.14 (see `.python-version`)                                |
| Dependencies / envs     | uv                                                                 |
| Lint + format           | ruff                                                               |
| Type checking           | ty                                                                 |
| Tests                   | pytest                                                             |
| Deep learning           | PyTorch + Lightning (`lightning` package, not `pytorch-lightning`) |
| Dataset                 | torchvision (CIFAR-100)                                            |
| Experiment tracking     | MLflow                                                             |
| Configuration           | Pydantic models loaded from YAML                                   |
| Tensor shapes           | jaxtyping annotations, checked by beartype during tests            |
| Command-line interfaces | typer                                                              |
| Logging                 | loguru                                                             |
| Git hooks / commits     | pre-commit (run via `uvx`), commitizen (Conventional Commits)      |

Runs on a single machine (CPU, Apple MPS or a single CUDA GPU). No distributed
training code. Don't add tools or libraries outside this table without asking.

## Commands

Run project tools through uv so the project environment is used:

```bash
uv sync                                  # create/update the environment from uv.lock
uv run pytest tests/models/test_ffn.py   # targeted tests (prefer during a step)
uv run pytest                            # all tests
uv run ruff check                        # lint
uv run ruff format                       # format (add --check to only verify)
TY_UV=1 uv run ty check                  # type check (TY_UV=1: see below)
uvx pre-commit run --all-files           # all git hooks
```

`TY_UV=1` lets ty read the dependency list from uv, so it can report imports
of packages that are not declared directly in `pyproject.toml`.

Before the Review gate, run at least: `ruff check`, `ruff format --check`,
`ty check` and the tests related to the step. Developer tools that are not
project dependencies (uv, pre-commit, commitizen) are listed in
[README.md](README.md).

## Dependencies

- Runtime packages: `uv add <package>`; dev tools: `uv add --dev <package>`;
  removal: `uv remove <package>`.
- `pyproject.toml` and `uv.lock` always change together, so they belong in the
  same commit.
- Ask before adding any package (see "Tech stack").
- Tools that are pinned both in `uv.lock` and in `.pre-commit-config.yaml`
  (e.g. ruff) must use the same version. When you change one, change the other
  in the same step.

## Code standards

- Type hints on all functions, methods and module-level constants; `ty check`
  must pass.
- Every public class and function has a short docstring saying what it does.
- Small, focused modules and functions, one idea per module (e.g.
  `models/router.py`).
- Plain PyTorch. No extra tensor libraries (einops, ...) unless approved.
- No hard-coded hyperparameters (sizes, rates, seeds, ...) in model or training
  code; they come from the config objects.
- Use the design document's names: `d_model`, `num_heads`, `num_experts`,
  `top_k`, `capacity_factor`, `aux_loss_weight`, ...
- Command-line entry points use typer. Messages use loguru (no `print`, no
  standard-library `logging` in our code). Metrics go to MLflow, not to the
  log.
- Comments explain *why*, not *what*. Add short inline comments to dense or
  tricky lines (indexing, gather/scatter, masking, numerical stability) and to
  anything that could easily go wrong.

### Tensor shapes

Annotate tensor arguments and return values with jaxtyping; shapes are checked
by beartype when tests run (pytest option in `pyproject.toml`; not during
training). Inside functions, write the shape of intermediate tensors in a
comment wherever it changes.

The same hook makes beartype check every annotation in `moe_experiments` during
tests, and it is stricter than ty: an `int` is rejected where `float` is
annotated, so tests pass `2.0`, not `2`. Dimension symbols:

| Symbol | Meaning                                            |
| ------ | -------------------------------------------------- |
| B      | batch size                                         |
| L      | tokens per image (patches + CLS)                   |
| D      | `d_model`                                          |
| H      | attention heads                                    |
| Dh     | head dim (D / H)                                   |
| F      | FFN hidden dim                                     |
| E      | number of experts                                  |
| K      | experts per token (top-k)                          |
| T      | B·L tokens routed together (the design doc's T)    |
| C      | expert capacity                                    |

```python
def forward(self, x: Float[Tensor, "B L D"]) -> Float[Tensor, "B L D"]:
    q = self.q_proj(x)  # (B, L, D)
    q = q.view(B, L, H, Dh).transpose(1, 2)  # (B, H, L, Dh)
```

## Testing

Tests are the contract for a step and should be hard to satisfy by shortcut.

- **Test behaviour through a component's public interface** (e.g. the whole
  MoE layer, not its private helpers). Prefer checks that are hard to cheat:
  - properties and invariants on random inputs over several seeds (e.g.
    identical experts ⇒ MoE equals the dense FFN);
  - comparison with a simple, obviously correct reference implementation
    (e.g. a per-token loop vs vectorised gather/scatter);
  - small end-to-end checks (e.g. a tiny model overfits a few random batches,
    so the loss clearly drops).
- **Expected values are independent of the code under test**: computed by
  hand, from the design document's formulas, or with a reference
  implementation. No tests that only check "it runs" or restate the
  implementation.
- **Tests first.** The Plan gate lists the planned tests: what each one checks
  and where its expected values come from. After approval, write the tests,
  show them failing, then implement.
- **Approved tests are fixed.** Don't change or delete them during
  implementation without asking. The review summary lists any test changes and
  the reasons.
- Every component that returns tensors has an explicit output-shape test, in
  addition to the jaxtyping annotations.
- Required MoE sanity checks (design document): identical experts equal the
  dense FFN (top-1); only the selected experts and the router receive
  gradients; token order is preserved through dispatch and combine.
- Tests live in `tests/` mirroring the source layout, use tiny sizes, set their
  seeds and are fast. They never download data.
- Tests create tensors and modules on the `device` fixture, never on a
  hard-coded device. Choose it with `uv run pytest --device=cpu|mps|cuda`
  (default `cpu`).
- Compare floats with `torch.testing.assert_close`.
- **Bug fixes** start with a test that reproduces the bug. The test itself
  contains a comment describing the bug and why the test was added.
- No test doubles (see "Never do"). Use real small objects instead: a dataset
  of random tensors instead of the CIFAR-100 download, MLflow writing to
  pytest's `tmp_path`. If a stand-in really seems unavoidable, propose it with
  a reason at the Plan gate.

## Experiments and reproducibility

- **Fair comparison.** Dense and MoE variants differ only in the FFN slot of
  the Transformer block. Attention, data, augmentation, optimizer, schedule,
  number of optimisation steps and effective batch size are identical. Never
  tune a setting for one variant only.
- **Stages and paths.** An experiment is a DAG of stages (e.g. download →
  split → train → evaluate). Each stage declares its inputs and outputs
  explicitly. Code never invents or guesses file paths ("magic names"); every
  path comes from the pipeline definition or the config. A run is fully
  defined by its config; no settings through code edits or environment
  variables. The pipeline tool is chosen in its own step; until then, don't
  introduce pipeline or file-layout conventions.
- **Seeds.** All randomness (initialisation, augmentation, data loading) is
  seeded from the config. The train/validation split uses its own fixed seed,
  the same for every run.
- **Test set.** Model selection uses only the validation set. The official test
  set is evaluated once, on the best validation checkpoint.
- **Tracking.** Every run logs to MLflow: the full resolved config, the git
  commit hash plus whether the working tree had uncommitted changes, the
  metrics, and the MoE router metrics listed in the design document.
- **Compute.** Agents run only smoke runs (a few steps on a tiny subset). The
  owner launches full training runs.

## Project layout

The layout grows step by step. Create a package or directory only in the step
that first needs it.

Source code (Python only):

- `src/moe_experiments/config/`: Pydantic config schemas, YAML loading
- `src/moe_experiments/models/`: attention, FFN, router, MoE, Transformer
  block, ViT
- `src/moe_experiments/data/`: CIFAR-100 split, transforms, LightningDataModule
- `src/moe_experiments/training/`: loss, LR schedule, LightningModule, entry
  point
- `src/moe_experiments/metrics/`: classification and MoE router metrics
- `tests/`: mirrors `src/moe_experiments/`

Documentation: `AGENTS.md`, `README.md`, `OBSERVATIONS.md`, `docs/`.

Run artifacts (downloaded data, splits, checkpoints, MLflow data) never go into
`src/` or `tests/`. They live in gitignored top-level directories (e.g.
`data/`, `models/`); the exact names and structure are decided in the pipeline
step.

### Architecture

Complete model definitions are implemented in this repository. Never import
whole models or model families from other libraries or repositories (Hugging
Face, timm, `torchvision.models`, ...). PyTorch layers and blocks
(`nn.Linear`, `nn.LayerNorm`, `nn.MultiheadAttention`,
`F.scaled_dot_product_attention`, ...) may be used, as long as the dense and
MoE architectures stay directly comparable.

The only place where dense and MoE models differ is the FFN slot of the
Transformer block. Keep that interface stable: a dense FFN and an MoE layer
must be interchangeable there. (For example, `nn.TransformerEncoderLayer`
doesn't qualify, because its FFN is built in and cannot be swapped for an MoE
layer.)

## Review summary

At the Review gate, present these parts in this order, then ask for approval:

1. **What changed:** every file created or modified (as a link), one line
   each.
2. **Why:** how the change fulfils the approved plan; any deviation from the
   plan and the reason for it.
3. **Concepts explained:** a short explanation of the key ideas and of the
   non-obvious lines (with links), for a reader who wants to understand every
   line.
4. **Tests:** tests added; evidence that they failed before the
   implementation; any change to approved tests and why.
5. **Verification:** the commands run and their results.
6. **Noticed, not changed:** unrelated problems found along the way.
7. **OBSERVATIONS.md:** entries added in this step, if any (see "Observations
   log").
8. **Commit message:** a suggestion in Conventional Commits format,
   `type(scope): summary` (e.g. `feat(models): add dense FFN`), as checked by
   commitizen.

## Observations log

[OBSERVATIONS.md](OBSERVATIONS.md) records what we learn: experiment results
and their likely causes, effects of architecture choices and data protocols,
non-obvious implementation decisions, library limitations and errors that took
effort to solve.

- **When:** add an entry in the step where something is learned or decided
  (e.g. a Plan-gate decision with trade-offs, a library gotcha, a result the
  owner asks to analyse). Entries are reviewed at the Review gate like any
  other change.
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
