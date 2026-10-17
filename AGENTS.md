# AGENTS.md

Instructions for AI coding agents working in this repository.

## Purpose

This repository contains small-scale experiments comparing dense Vision
Transformers with sparse Mixture-of-Experts (MoE) variants on CIFAR-100.
The [specification](docs/experiment_spec.md) owns experiment contracts;
this file owns agent workflow and development standards.

The owner wants to understand every line of code. Optimize for readability and
small, reviewable steps over speed or cleverness.

## Key documents

- [README.md](README.md): setup and essential usage commands.
- [docs/experiment_spec.md](docs/experiment_spec.md): authoritative current
  contracts and separate future requirements/open decisions. If code
  disagrees or an open decision blocks implementation, stop and ask.
- [docs/moe_cifar100_conversation.md](docs/moe_cifar100_conversation.md):
  historical background, not an authoritative specification.
- [docs/implementation_plan.md](docs/implementation_plan.md): ordered list of
  implementation steps and their status.
- [OBSERVATIONS.md](OBSERVATIONS.md): decision reasoning, findings and library
  gotchas; append-only history with maintenance rules and an entry template.

Keep each document in its role. Update specification contracts in place,
replacing superseded wording rather than appending approval/step chronology.
Record approved contracts in the same step, before implementation; once complete,
describe implemented behavior directly. Preserve genuinely future requirements
and unresolved decisions separately. Keep detailed usage/contracts out of
the README when a short instruction and specification link suffice.

## Rule #1: Step protocol (always applies)

File changes follow the gates below, in every mode, including autopilot,
auto-approve and background runs. Read-only investigation, reviews and
explanations do not require these gates. Planned implementation follows
[docs/implementation_plan.md](docs/implementation_plan.md); maintenance outside
that plan is a separately approved step, not completion of a numbered step.
Never skip, merge or batch gates. "Ask the user" means: ask, then stop until
they answer (use your question tool if one is available).

1. **Plan (gate).** Before changing any file, present a mini-plan:
   - the goal of the step and the files to create or modify;
   - public interfaces (function/class signatures, config fields);
   - success criteria: how the result will be verified;
   - assumptions;
   - open decisions, each with options and a recommendation.

   For test changes, identify the distinct regression risk and expected-value
   source per test family, which existing tests can be reused, and any
   expensive fixtures or dependency substitutes.

   Specify the phase branch, stage ownership and any reason to skip red.
   Assess whether high-risk behavior needs independent review even if tests
   pass (see "Independent review"); record the decision and rationale.
   Ask for approval before edits; approval authorizes scoped stage commits,
   not acceptance of the completed step.
2. **Branch ready (before any edit).** Complete "Git and MR workflow" setup.
   Report the phase branch, remote and base commit: for a new phase, verify
   local `main` equals fetched remote `main`; for a continuation, confirm branch
   ownership. Do not edit on `main` or proceed without this evidence.
3. **Red complete or waived (before implementation).** Follow "Red/green
   stages": the main agent writes tests, verifies the intended failure, then
   commits. Report the failing assertion, command/result and red commit hash,
   or the approved reason to skip red.
   Do not start green without this record. Separately approved interface
   scaffolding follows the exception in "Red/green stages".
4. **Green (main agent).** Implement against the approved contract and red-stage
   record, keeping committed tests fixed. Verify and commit this stage
   separately; report the checks and commit hash.
   Documentation-only and test-only steps omit green, with the reason recorded.
5. **Verify.** Run the smallest relevant checks (see "Commands") and keep their
   output. Complete any required independent review before the Review gate.
6. **Review (gate).** Present the review summary (see "Review summary") and ask
   the user to approve. If they request changes, apply them, verify again and
   ask again. Mark a numbered step as done in `docs/implementation_plan.md`
   only after verification passes and the user approves the review; this
   status update is part of the step.
7. **Finalize and push.** After Review approval, commit any approved completion
   bookkeeping separately, then push the reviewed phase branch. Do not include
   unreviewed changes. Report the commits and push result before starting the
   next step's Plan gate.

**One step = one concept, with separate stage commits.** Several approved steps
may share one phase branch and MR. If a step grows beyond its plan, stop,
propose a split and return to the Plan gate.

**Also stop and ask when:** verification fails for reasons outside the step's
scope; the design document is ambiguous or seems wrong; a new dependency, a
dataset download or a run longer than a smoke test would be needed.

**Workflow violation:** if edits or implementation have already bypassed these
checkpoints, stop, preserve the work and report the missing evidence. Ask for a
recovery plan; do not silently continue or manufacture retrospective red-stage
evidence or commits.

Later approved specification revisions supersede earlier proposals.
The plan and observations log never override the specification.

## Git and MR workflow

All changes reach `main` through a user-opened, user-squash-merged MR (a pull
request on GitHub). Only the parent mutates Git, using the operations below.

- **Preflight:** inspect branch, worktree and index. Preserve unrelated changes
  and untracked files. Stop on overlapping changes, uncertain branch ownership,
  someone else's staged work, or switching that would disturb existing work.
- **New phase, after Plan approval:** fetch the configured remote; safely switch
  to local `main` and fast-forward it to remote `main`. Verify equality before
  creating `<type>/<short-kebab-case-description>` using a Conventional Commit
  type, such as `feat/router-capacity` or `perf/expert-dispatch`. Stop on fetch
  failure, an ambiguous remote, unpublished local `main` commits or divergence.
- **Continuation:** verify and reuse the approved phase branch, not a fresh
  branch per step. If integration with remote changes is needed, stop and ask
  the user to handle it; do not restart from `main` or integrate automatically.
- **Stage and commit:** stage explicit in-scope paths only, never `git add .`
  or `git add -A`. Inspect each staged diff for ownership, scope and unintended
  changes. Keep hooks enabled; inspect hook edits and rerun relevant checks
  before restaging. If hooks cannot pass within the stage, stop and ask.
- **Audit:** use meaningful `type(scope): summary` commit subjects. Bodies record
  step, stage, change rationale, verification commands and outcomes: intended
  failing assertion and observed failure for red, passing checks for green,
  and reasons plus user approval for test corrections. The reviewed branch tip
  must pass required checks even though intermediate commits may be red.
- **Push after Review approval:** push only the reviewed phase branch to the
  verified remote, explicitly setting its upstream on first push. Stop and
  report a rejection; never force-push or push `main`, all branches, tags or
  deletions.
- **Forbidden:** committing on `main`, opening/merging MRs, amending/rebasing/
  squashing commits, resetting/restoring work, stashing, deleting branches,
  changing tags or automatic version/commit tools such as `cz bump`. The only
  allowed merge is the new-phase fast-forward of local `main`.

## Red/green stages

The main agent owns tests, implementation, documentation, verification and
commits, retaining context across stages. Delegate independent scrutiny under
"Independent review", not routine red/green work. Inspect each stage's diff
and evidence before committing; separation is by stage, not by author.

1. **Red:** edit only approved tests/fixtures, not
   implementation, contracts or tool configuration. Run focused tests against
   pre-implementation code to demonstrate the intended behavioral failure, not
   an import/setup failure. Commit this test stage before green.
2. **Green:** implement without editing tests, fixtures,
   expected values, test configuration or contracts, or weakening checks. Run
   focused tests, then required step checks; commit separately before Review.
   Ordinary failures against clear, unchanged expectations are implementation
   work for the main agent, not reasons to change tests or summon a reviewer.
3. **Test correction:** obtain independent review of the evidence and proposed
   correction, then user approval before changing tests or acceptance criteria.
   Preserve implementation work in a separate checkpoint commit before editing
   tests, recording incomplete/failing verification honestly. The main agent
   makes the approved test correction in a separate commit; further
   implementation belongs in another commit. Rerun checks and repeat Review.

If a missing API blocks meaningful red tests or passing hooks, seek approval for
a minimal interface scaffold: the main agent creates it in a
separate commit before red, without implementing the behavior under test.

Skip red only with a reason in the approved plan. Behavior-preserving maintenance
uses existing tests before/after; docs-only work needs no artificial tests or
subagents. Approved test-only maintenance stays with the main agent without an
invented failure or green stage. The main agent commits documentation/bookkeeping
separately, including approved contracts before implementation. No empty commits.

## Independent review

- Use a separate, read-only reviewer for suspected test defects, disputed
  requirements, or proposed weaker assertions, skips, wider tolerances or
  reduced acceptance targets. Do not escalate every failing test.
- At Plan time, consider review even when tests pass for high-risk changes:
  routing/capacity, gradients, loss composition, checkpoint selection and
  reproducibility. Revisit the decision if new risks emerge. Passing tests
  alone do not validate shared assumptions between tests and implementation.
- Give the reviewer the approved contract, relevant tests and implementation,
  exact verification evidence, and the proposed correction separated from
  established facts. Ask for an evidence-backed finding: implementation defect,
  test defect, contract ambiguity or insufficient evidence.
- The reviewer advises; it does not edit files, mutate Git, delegate further
  or approve changes. The user decides changes to tests, acceptance criteria
  and scope. If review is required but unavailable, stop and ask; do not
  substitute self-review. Out-of-scope failures still require stopping.
- Record reviewer identity, findings and their disposition in the Review
  summary; preserve correction rationale and user approval in commit bodies.
  A separate context offers scrutiny, not guaranteed correctness or enforced
  isolation.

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

- Mutate Git outside "Git and MR workflow".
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
- Replace the behavior under test with a test double, or introduce
  dependency-boundary doubles outside the approved testing plan.

## Tech stack

| Concern                 | Tool                                                               |
| ----------------------- | ------------------------------------------------------------------ |
| Language                | Python 3.14 (see `.python-version`)                                |
| Dependencies / envs     | uv                                                                 |
| Lint + format           | ruff                                                               |
| Type checking           | ty                                                                 |
| Tests / coverage        | pytest + pytest-cov                                                |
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
uv run pytest --no-cov tests/models/test_ffn.py  # routine targeted tests
uv run pytest                            # all tests
uv run ruff check                        # lint
uv run ruff format                       # format (add --check to only verify)
TY_UV=1 uv run ty check                  # type check (TY_UV=1: see below)
uvx pre-commit run --all-files           # all git hooks
```

`TY_UV=1` enables ty's direct-dependency checks through uv (see
[OBSERVATIONS.md](OBSERVATIONS.md) for tool explanations).

The current pytest configuration measures statement coverage of
`moe_experiments` unless `--no-cov` is supplied. Prefer `--no-cov` for routine
targeted checks. Coverage is an optional diagnostic, not an acceptance
criterion; no minimum threshold is enforced. Targeted reports describe only
their selected tests, not the full suite. Coverage artifacts are gitignored.

For code changes, before the Review gate run at least: `ruff check`,
`ruff format --check`, `ty check` and the tests related to the step.
Documentation-only changes need relevant documentation checks, if any,
not Python lint/type checks or runtime tests. Developer tools that are not
project dependencies (uv, pre-commit, commitizen) are listed in [README.md](README.md).

## Dependencies

- Runtime packages: `uv add <package>`; dev tools: `uv add --dev <package>`;
  removal: `uv remove <package>`.
- Dependency changes in `pyproject.toml` and `uv.lock` belong in the same
  commit. Tool-configuration-only changes do not require a lockfile change.
- Ask before adding any package (see "Tech stack").
- Tools that are pinned both in `uv.lock` and in `.pre-commit-config.yaml`
  (e.g. ruff) must use the same version. When you change one, change the other
  in the same step.

## Code standards

- Use explicit parameter names in function and method calls wherever the API
  supports keyword arguments. Retain positional arguments only when required
  by positional-only or variadic APIs. This includes tests; do not change
  library or framework signatures to enforce the rule. Apply it to new and
  changed code; migration of unrelated existing code requires a separately
  approved step.
- Type hints on all functions, methods and module-level constants; `ty check`
  must pass.
- Every public class and function in source code has a short docstring saying
  what it does. Test functions, fixtures and test helpers are exempt.
- Use Google-style `Args` and `Returns` sections where applicable to describe
  public interface parameters and results, including tensor shapes. Document
  constructor arguments in the class docstring and explicit errors under
  `Raises`. Omit sections that do not apply, such as `Returns` for constructors.
- Pydantic configuration fields are documented in `Field(description=...)`
  and the generated JSON Schema, not duplicated in class `Args` sections.
  Class docstrings point to that documentation; validators and loaders still
  document their applicable parameters, results and errors.
- Small, focused modules and functions, one idea per module (e.g.
  `models/router.py`).
- Plain PyTorch. No extra tensor libraries (einops, ...) unless approved.
- No hard-coded hyperparameters (sizes, rates, seeds, ...) in model or training
  code; they come from the config objects.
- Implementation functions and classes (data, models, training and metrics)
  take explicit, required keyword-only settings, not configuration objects or
  replacement settings containers. Configuration schemas/loaders and
  orchestration (CLI, pipeline assembly and training entry points) may handle
  config objects and extract individual values for implementation calls.
  Defaults and strict scalar validation stay in configuration; implementations
  retain operational checks without duplicating configuration validation.
  Structured domain inputs/results such as `DataSplit` are not configuration.
- Use the design document's names: `d_model`, `num_heads`, `num_experts`,
  `top_k`, `capacity_factor`, `aux_loss_weight`, ...
- Command-line entry points use typer. Messages use loguru (no `print`, no
  standard-library `logging` in our code). Metrics go to MLflow, not to the
  log.
- Comments explain *why*, not *what*. Add short inline comments to dense or
  tricky lines (indexing, gather/scatter, masking, numerical stability) and to
  anything that could easily go wrong.

Ruff checks Google-style docstrings (`D`), missing return sections (`DOC201`)
and directly raised exceptions (`DOC501`). Only those two preview rules are
explicitly enabled; test docstrings are exempt. These checks do not guarantee
complete `Args` sections, constructor documentation, propagated-error
documentation or accurate prose and tensor shapes; review those manually.
`FBT003` catches positional boolean literals in calls, not arbitrary positional
arguments. Review other calls against the API's keyword support; Ruff cannot
enforce the full keyword-call rule.

### Tensor shapes

Annotate tensor arguments and return values with jaxtyping; shapes are checked
by beartype when tests run (pytest option in `pyproject.toml`; not during
training). Inside functions, write the shape of intermediate tensors in a
comment wherever it changes.

The hook also checks non-tensor annotations: pass `2.0`, not `2`, for `float`
parameters. Details are in [OBSERVATIONS.md](OBSERVATIONS.md). Dimension symbols:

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
    q = self.q_proj(input=x)  # (B, L, D)
    q = q.view(size=(B, L, H, Dh)).transpose(dim0=1, dim1=2)  # (B, H, L, Dh)
```

## Testing

Tests protect experiment correctness, not coverage numbers. Prefer a small
suite that catches plausible repository bugs over exhaustive checks of every
function, input type or dependency behavior. Required experiment behaviors
are listed in [the specification](docs/experiment_spec.md#verification-requirements).

### Choosing tests

- For each proposed test or parameterized family, explain briefly which
  plausible bug it catches and why existing tests do not already catch it.
  Extend an existing test when that gives the same protection more simply.
- Test at the lowest level that exposes the behavior. Use integration tests
  for wiring and lifecycle behavior that component tests cannot establish.
  Do not repeat a component's full test matrix through every caller.
- Focus effort on our decisions: tensor layout, routing and capacity,
  gradients, data partitioning, loss composition, update scheduling, metric
  aggregation, checkpoint selection and experiment reproducibility.
- Test dependency configuration and integration, not the dependency itself.
  A thin wrapper usually needs only representative argument-forwarding and
  result checks, not a new mathematical or validation conformance suite.
- Parameterize distinct behavioral cases and meaningful boundaries, not
  arbitrary combinations. Additional seeds, shapes and model variants must
  exercise a distinct risk; do not multiply them by default.

### Assertions and references

- Exercise behavior through the public interface of the component under test.
  Prefer hand-calculated cases, invariants and simple reference algorithms.
  A reference must not call the implementation it is intended to verify.
  It may reuse lower-level components whose correctness is tested elsewhere.
- Assert tensor output shapes in behavioral tests. Separate shape-only tests
  are unnecessary when those tests already cover the relevant dimensions.
- Keep controlled edge cases such as ties, identical experts, zero branches
  and constant logits when they isolate a specific behavior. Do not use them
  as evidence that the whole model learns.
- Learning tests use a fixed tiny dataset with distinguishable inputs and
  multiple balanced classes. Require both substantial loss reduction and
  high training accuracy, so a constant predictor cannot pass. Establish a
  bounded update budget and numerical criteria before implementation; do
  not weaken them merely to obtain a pass.
- Do not assert private framework state, exact random draw sequences, warning
  wording or incidental serialization formatting unless that detail is an
  explicit supported contract.
- Use `torch.testing.assert_close` for tensor comparisons, with tolerances
  appropriate to the numerical operation and backend.

### Fixtures and integration boundaries

- Keep the behavior under test real. Small datasets, real model components
  and temporary local storage are preferred when inexpensive.
- Test doubles are allowed at dependency boundaries when they make a test
  substantially simpler, faster or able to reproduce a failure. Identify
  the boundary and reason in the Plan gate. Do not replace the mathematical
  implementation or gradient path being tested.
- Fixtures prepare only what the assertion needs. Do not train a model to
  test path validation, initialize tracking for argument parsing, or run a
  whole test suite to check command forwarding.
- Retain a small number of real end-to-end checks for important boundaries,
  including checkpoint production/reloading and local tracking. Do not
  multiply these by settings already covered in component tests.
- Unit tests define their own inputs. A separate recipe-conformance suite
  may read `configs/` to verify shipped recipes and comparison invariants;
  it must not train, download data or turn current recipes into golden
  snapshots of every setting.
- Tests live in `tests/`, use tiny inputs and seed their randomness. They
  must not download external data or depend on owner run artifacts.
  Temporary files belong under `tmp_path`. Localhost download fixtures are
  permitted for tests specifically exercising download behavior.

### Devices, instrumentation and warnings

- Numerical/backend tests use the `device` fixture, selected with
  `--device=cpu|mps|cuda` (default CPU). Configuration, filesystem, tracking
  and CPU data-preparation tests do not require an accelerator. Run selected
  numerical and tiny-training checks on the production backend, rather than
  repeating all infrastructure tests there.
- Jaxtyping/beartype checks are diagnostic instrumentation, not evidence of
  production validation. Keep one hook smoke test; verify promised runtime
  checks without the hook when it would otherwise mask the behavior.
- Keep unexpected warnings visible. Known third-party warnings may have
  narrowly scoped, reviewed filters; do not require deprecated warnings to
  occur or freeze their full text and source filenames.
- Document backend limitations explicitly. Never silently fall back to CPU
  or treat an unexecuted backend check as passing.

### Changes and verification

- For behavior changes and bug fixes, write a focused regression test and
  demonstrate the relevant failure before implementing, using the separate
  stages and commits in "Red/green stages". An import or setup
  failure alone does not prove that a test detects the intended bug.
  Bug regressions include a short comment explaining the bug.
- Behavior-preserving maintenance uses relevant existing tests before and
  after. Documentation-only changes need no artificial runtime tests.
- Tests may be consolidated or removed as approved maintenance. Preserve
  distinct regression protection and explain what replaces it. Do not
  quietly weaken an approved assertion during implementation.
- Run the smallest relevant selection first. Broaden verification when
  shared behavior or integration boundaries are affected.
- Coverage is an optional diagnostic for finding unexplored code, not a
  target or acceptance criterion. Add a test for a missing behavior, not
  merely for an uncovered line.

## Experiments and reproducibility

- **Fair comparison.** Follow "Architecture"; keep data, augmentation,
  optimizer, schedule, number of optimisation steps and effective batch size
  identical. Never tune a setting for one variant only.
- **Stages and paths.** Task stages declare explicit inputs/outputs and
  dependency edges. Paths come from explicit inputs or approved defaults,
  never guesses. Numerical settings come from config, not code edits or
  environment variables. Follow the
  [pipeline contract](docs/experiment_spec.md#pipeline-and-local-artifacts);
  new path/layout conventions need approval.
- **Seeds.** All randomness (initialisation, augmentation, data loading) is
  seeded from the config. The train/validation split uses its own fixed seed,
  the same for every run.
- **Test set.** Model selection uses only the validation set. The official test
  set is evaluated once, on the best validation checkpoint.
- **Tracking.** Preserve the specification's full resolved config, git
  provenance, classification and router metrics in MLflow.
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
`src/` or `tests/`. Use the existing gitignored `data/`, `models/` and `mlflow/`
directories through explicit stage inputs/approved defaults, not invented paths.

### Architecture

Implement complete models here; never import whole models or model families
from other libraries or repositories (Hugging Face, timm,
`torchvision.models`, ...). PyTorch layers and blocks (`nn.Linear`,
`nn.LayerNorm`, `nn.MultiheadAttention`, `F.scaled_dot_product_attention`, ...)
are allowed.

Dense and MoE architectures differ only in each Transformer block's FFN slot;
attention stays identical. Keep the FFN interface stable and interchangeable.
`nn.TransformerEncoderLayer` doesn't qualify: its built-in FFN cannot be
swapped for an MoE layer.

## Review summary

At the Review gate, present these parts in this order, then ask for approval:

1. **What changed:** every file created or modified (as a link), one line
   each.
2. **Why:** how the change fulfils the approved plan; any deviation from the
   plan and the reason for it.
3. **Concepts explained:** a short explanation of the key ideas and of the
   non-obvious lines (with links), for a reader who wants to understand every
   line.
4. **Tests:** distinct behaviors protected; tests added, reused, consolidated
   or removed; relevant pre-fix failure evidence; verification results and
   remaining limitations. Test count and coverage percentage are not evidence
   of correctness. Explain any change to approved tests.
5. **Verification:** the commands run and their results; any independent
   review's identity, findings and disposition, or the reason it was not needed.
6. **Noticed, not changed:** unrelated problems found along the way.
7. **OBSERVATIONS.md:** entries added in this step, if any (see "Observations
   log").
8. **Commit audit:** branch name, stage commit hashes and Conventional Commit
   subjects in order, including any scaffold, incomplete checkpoint or test
   correction. Explain any omitted red stage. Suggest the message for any
   post-approval bookkeeping commit; report the push result after approval.

## Observations log

Add an entry to [OBSERVATIONS.md](OBSERVATIONS.md) in the step where something
is learned or decided (e.g. a decision with trade-offs, a library gotcha, or a
result the owner asks to analyse). Follow that file's maintenance rules and
entry template. Entries are reviewed at the Review gate like any other change.
