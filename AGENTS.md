# AGENTS.md

Instructions for AI coding agents in this repository.

## Purpose

This repository compares dense Vision Transformers with sparse Mixture-of-Experts (MoE) models on CIFAR-100.
The [specification](docs/experiment_spec.md) defines the experiment contracts.
This file defines the agent workflow and development standards.

The owner wants to understand every line of code.
Write readable code and make small, reviewable changes.

## Key documents

- [README.md](README.md): setup instructions and essential commands.
- [docs/experiment_spec.md](docs/experiment_spec.md): authoritative current contracts, future requirements, and open decisions. If the code disagrees with the specification, stop and ask the user. If an open decision blocks implementation, stop and ask the user.
- [docs/moe_cifar100_conversation.md](docs/moe_cifar100_conversation.md): historical background. This file is not an authoritative specification.
- [docs/implementation_plan.md](docs/implementation_plan.md): ordered list of implementation steps and their status.
- [OBSERVATIONS.md](OBSERVATIONS.md): decision rationale, findings, and library notes. This file is an append-only history with maintenance rules and an entry template.

Keep each document in its assigned role.
Update specification contracts in place and replace obsolete text.
Do not append approval history or step chronology to the specification.
Record approved contracts in the same step before you implement the code.
After you complete the implementation, describe the implemented behavior directly.
Keep future requirements and unresolved decisions in separate sections.
Keep detailed contracts out of [README.md](README.md) when a short instruction and a link to the specification are sufficient.

## Rule #1: Step protocol (always applies)

Follow these gates for all file changes in every mode, including autopilot, auto-approve, and background runs.
You do not need these gates for read-only investigations, reviews, or explanations.
Follow [docs/implementation_plan.md](docs/implementation_plan.md) for planned implementation steps.
Treat maintenance work outside that plan as a separate step that requires user approval.
Do not skip, merge, or batch gates.
When a rule says "ask the user", ask the question and stop until the user answers.
Use your question tool if it is available.

1. **Plan (gate).** Before you change any file, present a mini-plan with these items:
   - the goal of the step and the files to create or modify;
   - the public interfaces (function signatures, class signatures, and config fields);
   - the success criteria and verification method;
   - your assumptions;
   - the open decisions, with options and a recommendation for each decision.

   If you plan to change tests, state these items for each test family:
   - the distinct regression risk;
   - the source of the expected values;
   - the existing tests that you can reuse;
   - any expensive fixtures or dependency doubles.

   State the phase branch, the stage ownership, and any reason to skip the red stage.
   Decide if high-risk behavior requires an independent review even when tests pass (see "Independent review").
   Record this decision and the reason for it.
   Ask the user for approval before you edit any files.
   Plan approval authorizes scoped stage commits, but it does not accept the completed step.

2. **Branch ready (before any edit).** Complete the setup in "Git and MR workflow".
   Report the branch name, remote name, and base commit hash.
   For a new phase, verify and report that local `main` matches the fetched remote `main`.
   For a continuation step, verify and report the branch ownership.
   Do not edit files on `main`.
   Do not continue without this evidence.

3. **Red complete or waived (before implementation).** Follow the rules in "Red/green stages", including the scaffold exception.
   Before you start the green stage, report the failing assertion, the test command and output, and the red commit hash.
   If you skip the red stage, report the approved reason.

4. **Green (main agent).** Implement the changes according to the approved contract and the red-stage record (see "Red/green stages").
   Report the verification checks and the green commit hash.
   If the step changes only documentation or only tests, omit the green stage and record the reason.

5. **Verify.** Run the smallest applicable checks (see "Commands") and save their output.
   Complete any required independent review before the Review gate.

6. **Review (gate).** Present the review summary (see "Review summary") and ask the user for approval.
   If the user requests changes, apply the changes, run the verification checks again, and ask for approval again.
   Mark a numbered step as done in [docs/implementation_plan.md](docs/implementation_plan.md) only after verification passes and the user approves the review.
   This status update is part of the step.

7. **Finalize and push.** After the user approves the review, commit any approved completion bookkeeping in a separate commit.
   Push the reviewed phase branch to the remote repository.
   Do not include unreviewed changes.
   Report the commit hashes and the push result before you start the Plan gate for the next step.

**One step = one concept, with separate stage commits.**
Multiple approved steps can share one phase branch and one MR.
If a step grows beyond its approved plan, stop, propose a split, and return to the Plan gate.

**Stop and ask the user in these situations:**
- verification fails for reasons outside the scope of the step;
- the specification is ambiguous or appears incorrect;
- the task requires a new dependency, a dataset download, or a training run longer than a smoke test.

**Workflow violation:**
If edits or implementation bypassed these gates, stop immediately and keep the current work.
Report the missing evidence and ask the user for a recovery plan.
Do not continue silently, and do not create retroactive red-stage evidence or commits.

Later approved revisions to the specification replace earlier proposals.
The implementation plan and the observations log never override the specification.

## Git and MR workflow

All changes reach `main` through a GitHub pull request (MR) that the user opens and squash-merges.
Only the main agent can modify Git state.
Follow these procedures for all Git operations:

- **Preflight:** Inspect the current branch, the worktree, and the staging index.
  Keep unrelated changes and untracked files intact.
  Stop if you find overlapping changes, uncertain branch ownership, or files staged by someone else.
  Stop if switching branches would disturb existing work.
- **New phase (after Plan approval):** Fetch the configured remote repository.
  Switch safely to local `main` and fast-forward local `main` to remote `main`.
  Verify that local `main` and remote `main` have the same commit hash.
  Create a branch named `<type>/<short-kebab-case-description>` with a Conventional Commit type (for example, `feat/router-capacity` or `perf/expert-dispatch`).
  Stop if the fetch fails, the remote is ambiguous, or local `main` has unpublished or diverged commits.
- **Continuation:** Verify and reuse the approved phase branch.
  Do not create a new branch for each step in the same phase.
  If the branch requires changes from the remote repository, stop and ask the user to integrate them.
  Do not restart from `main` or merge changes automatically.
- **Stage and commit:** Stage only the explicit file paths for the current step.
  Do not run `git add .` or `git add -A`.
  Inspect each staged diff to verify file ownership, scope, and intended changes.
  Keep Git hooks enabled.
  If a hook modifies files, inspect the changes, run the applicable checks again, and stage the files again.
  If the hooks cannot pass within the current stage, stop and ask the user.
- **Audit:** Write clear commit subjects in the format `type(scope): summary`.
  In the commit body, record the step, the stage, the reason for the change, the verification commands, and the results:
  - for a red commit, record the intended failing assertion and the observed failure;
  - for a green commit, record the passing checks;
  - for a test correction commit, record the reason and the user's approval.
  Intermediate commits can fail tests, but the tip of the reviewed branch must pass all required checks.
- **Push after Review approval:** Push only the reviewed phase branch to the verified remote repository.
  Set the upstream branch explicitly on the first push.
  If the remote rejects the push, stop and report the error.
  Never force-push, and never push `main`, all branches, tags, or branch deletions.
- **Forbidden operations:** Do not commit on `main`.
  Do not open or merge MRs.
  Do not amend, rebase, or squash commits.
  Do not reset, restore, or stash work.
  Do not delete branches or modify tags.
  Do not run automatic version or commit tools such as `cz bump`.
  The only permitted merge is a fast-forward of local `main` at the start of a new phase.

## Red/green stages

The main agent owns the tests, implementation, documentation, verification, and commits across all stages.
Delegate only independent reviews (see "Independent review"), not routine red or green work.
Inspect the diff and verification evidence before you commit each stage.

1. **Red:** Edit only the approved test files and fixtures.
   Do not edit the implementation, contracts, or tool configuration.
   For behavior changes and bug fixes, write focused regression tests that fail on the pre-implementation behavior.
   Verify that the test fails because of the behavior, not because of an import error or setup error.
   In bug regression tests, add a short comment that explains the bug.
   Commit the red stage before you start the green stage.
2. **Green:** Implement the code without editing tests, fixtures, expected values, test configuration, or contracts.
   Do not weaken assertions or checks.
   Run the focused tests first, and then run the required checks for the step.
   Commit the green stage separately before the Review gate.
   If a test fails against clear, unchanged expectations, fix the implementation in the main agent.
   Do not change the test or request an independent review for ordinary implementation errors.
3. **Test correction:** Before you change an existing test or acceptance criterion, obtain an independent review of the evidence and the proposed correction.
   Then ask the user for approval.
   Before you edit the test, save your current implementation work in a separate checkpoint commit.
   In that checkpoint commit message, record the incomplete or failing verification results accurately.
   Apply the approved test correction in a separate commit.
   Make any subsequent implementation changes in another separate commit.
   Run the verification checks again and repeat the Review gate.

**Interface scaffold exception:**
If a missing API prevents you from running red tests or passing Git hooks, ask the user to approve a minimal interface scaffold.
Create the scaffold in a separate commit before the red stage.
Do not implement the target behavior in the scaffold commit.

**Stage exceptions and maintenance:**
Skip the red stage only when the approved plan includes a valid reason.
For behavior-preserving maintenance, run the existing tests before and after your changes.
Documentation-only steps do not require runtime tests or subagents.
For approved test-only maintenance, the main agent updates the tests directly without an artificial failure or a green stage.
Commit documentation and bookkeeping changes separately, including contracts approved before implementation.
Do not create empty commits.

You can consolidate or remove tests as approved maintenance.
Keep the distinct regression protection and explain what replaces the removed or consolidated tests.

## Independent review

- Use a separate, read-only reviewer when you suspect a test defect, encounter disputed requirements, or propose weaker assertions, skipped tests, wider tolerances, or lower acceptance targets.
  Do not escalate every failing test to a reviewer.
- At the Plan gate, evaluate if high-risk changes require an independent review even when all tests pass.
  High-risk areas include routing and capacity, gradients, loss composition, checkpoint selection, and reproducibility.
  Re-evaluate this decision if new risks appear during the step.
  Passing tests alone do not prove that the tests and the implementation share the correct assumptions.
- Provide these inputs to the reviewer:
  - the approved contract;
  - the relevant tests and implementation;
  - the exact verification output;
  - the proposed correction, clearly separated from the established facts.
  Ask the reviewer to classify the issue with evidence as one of these findings: implementation defect, test defect, contract ambiguity, or insufficient evidence.
- The reviewer only gives advice.
  The reviewer must not edit files, modify Git state, delegate tasks to other agents, or approve changes.
  Only the user can approve changes to tests, acceptance criteria, or scope.
  If a required reviewer is unavailable, stop and ask the user.
  Do not use self-review as a substitute for independent review.
- In the Review summary, record the reviewer's identity, the findings, and how you resolved them.
  In the commit body for any test correction, record the reason for the correction and the user's approval.

## Change discipline

- Identify assumptions and ambiguities before you write code.
  When multiple valid options exist, present the options to the user and recommend the simplest option that satisfies the contract.
- Write only the code required by the approved plan.
  Do not add speculative features, unnecessary abstractions, or error handling for impossible conditions.
- Modify only the files and lines within the approved scope.
  Match the existing code style.
  Remove only the code that your changes made unused.
  If you find an unrelated problem, report it in the Review summary and do not fix it.
- Trace every changed line to the approved plan.
  Verify all success criteria before you report the step as complete.

## Never do

- Do not modify Git state outside the rules in "Git and MR workflow".
- Do not edit `uv.lock` manually, and do not install packages with `pip`. Use `uv` (see "Dependencies").
- Do not commit datasets, model checkpoints, MLflow run data, or large binary files to the repository.
- Do not download datasets or start a training run longer than a smoke test without user approval.
- Do not delete or move files outside the scope of the current step.
- Do not put secrets, tokens, or machine-specific absolute paths in code or configuration files.
- Do not silence checks to make them pass.
  Do not add `# ty: ignore`, `# type: ignore`, `# noqa`, `pytest.skip`, `xfail`, or weaker assertions without user approval.
  When the user approves a type-check ignore comment, specify the exact rule name: `# ty: ignore[rule]`.
  Never use `# type: ignore`, because `ty` ignores it in this project.
- Do not replace the behavior under test with mocks, monkeypatches, or fakes.
  Do not add dependency-boundary test doubles without explicit approval at the Plan gate (see "Fixtures and integration boundaries").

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

This project runs on a single machine (CPU, Apple MPS, or a single CUDA GPU).
Do not write distributed training code.
Do not add tools or libraries outside this table without user approval.

## Commands

Run all project tools through `uv` to use the project environment:

```bash
uv sync                                  # create or update the environment from uv.lock
uv run pytest --no-cov tests/models/test_ffn.py  # run targeted tests without coverage
uv run pytest                            # run all tests with coverage
uv run ruff check                        # run the linter
uv run ruff format                       # format code (add --check to verify without editing)
TY_UV=1 uv run ty check                  # run the type checker (see note on TY_UV=1 below)
uvx pre-commit run --all-files           # run all Git hooks
```

`TY_UV=1` enables `ty` direct-dependency checks through `uv` (see [OBSERVATIONS.md](OBSERVATIONS.md) for details).

By default, `pytest` measures statement coverage of `moe_experiments`.
Pass `--no-cov` when you run routine targeted checks.
Coverage is an optional diagnostic tool, not an acceptance target.
Write tests for missing behaviors, not for uncovered lines.
The project does not enforce a minimum coverage percentage.
Targeted coverage reports reflect only the selected tests, and Git ignores all coverage artifacts.

For code changes, run at least these commands before the Review gate:
- `uv run ruff check`
- `uv run ruff format --check`
- `TY_UV=1 uv run ty check`
- `uv run pytest` on the tests related to the step

Run the smallest relevant test selection first.
Run a broader test selection when your changes affect shared behavior or integration boundaries.
Documentation-only changes require only applicable documentation checks, not Python lint checks, type checks, or runtime tests.
See [README.md](README.md) for developer tools that are not project dependencies (`uv`, `pre-commit`, and `commitizen`).

## Dependencies

- To add a runtime package, run `uv add <package>`.
- To add a development tool, run `uv add --dev <package>`.
- To remove a package, run `uv remove <package>`.
- Commit dependency changes in `pyproject.toml` and `uv.lock` together in the same commit.
  Changes that only modify tool configuration in `pyproject.toml` do not require a `uv.lock` change.
- Ask the user for approval before you add any package (see "Tech stack").
- Keep tool versions synchronized between `uv.lock` and `.pre-commit-config.yaml` (for example, `ruff`).
  When you update a tool version in one file, update it in the other file in the same step.

## Code standards

- Pass explicit keyword arguments (`param=value`) in all function and method calls where the API supports keyword arguments.
  Use positional arguments only when the API requires positional-only or variadic (`*args`) arguments.
  Apply this rule to both source code and tests.
  Do not change third-party library or framework signatures to force keyword support.
  Apply this rule to all new and modified code.
  Do not migrate unrelated existing calls unless the user approves a separate step.
- Add type hints to all functions, methods, and module-level constants.
  All code must pass `TY_UV=1 uv run ty check`.
- Write a short docstring for every public class and public function in source code.
  Test functions, fixtures, and test helpers do not require docstrings.
- Use Google-style `Args`, `Returns`, and `Raises` sections in docstrings to describe public parameters, return values, tensor shapes, and explicit exceptions.
  Document constructor (`__init__`) arguments in the class docstring.
  Omit sections that do not apply (for example, omit `Returns` on constructors).
- Document Pydantic configuration fields in `Field(description=...)` and in the generated JSON Schema.
  Do not duplicate Pydantic field descriptions in an `Args` section on the class docstring; instead, point to the field definitions and schema.
  Include standard `Args`, `Returns`, and `Raises` sections on configuration validators and loader functions.
- Write small, focused modules and functions with one concept per module (for example, `models/router.py`).
- Use plain PyTorch for tensor operations.
  Do not add extra tensor libraries (such as `einops`) without user approval.
- Do not hard-code hyperparameters (such as sizes, learning rates, or seeds) in model or training code.
  Read all hyperparameters from configuration objects.
- In implementation functions and classes (data, models, training, and metrics), require explicit keyword-only parameters for settings.
  Do not pass configuration objects or custom settings containers into implementation functions or classes.
  Use configuration schemas, loaders, and orchestration code (CLI, pipeline assembly, and training entry points) to load configuration objects and pass individual values to implementation calls.
  Keep default values and strict scalar validation in the configuration layer.
  Keep operational checks in the implementation layer without duplicating configuration validation.
  Structured domain objects (such as `DataSplit`) are domain data, not configuration containers.
- Use the parameter names from the specification: `d_model`, `num_heads`, `num_experts`, `top_k`, `capacity_factor`, `aux_loss_weight`, and so on.
- Build CLI entry points with `typer`.
  Log application messages with `loguru`.
  Do not use `print` or the standard-library `logging` module in repository code.
  Log experiment metrics to MLflow, not to the text log.
- Write comments that explain *why* the code does something, not *what* it does.
  Add short inline comments to complex operations such as tensor indexing, gather/scatter, masking, and numerical stability guards.

Ruff does not verify complete docstrings or keyword arguments in all calls.
Manually check `Args`, `Returns`, `Raises` (including propagated exceptions), constructor docstrings, tensor shapes, and keyword arguments at every call site.

### Tensor shapes

Annotate tensor parameters and return values with `jaxtyping`.
During tests, `beartype` checks these shape annotations automatically (configured in `pyproject.toml`; disabled during training).
Inside functions, add a short inline comment with the new tensor shape whenever a tensor operation changes the shape.

Because `beartype` also checks non-tensor type hints during tests, pass `2.0` instead of `2` for `float` parameters.
See [OBSERVATIONS.md](OBSERVATIONS.md) for details.
Use these standard dimension symbols:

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

Write tests to protect experiment correctness, not to increase coverage numbers.
Maintain a small test suite that catches plausible repository bugs instead of testing every input type or third-party library behavior.
See [the specification](docs/experiment_spec.md#verification-requirements) for the required experiment verification checks.

### Choosing tests

- For each proposed test or parameterized test family, state which plausible bug it catches and why existing tests do not catch it.
  Extend an existing test if that provides the same protection more simply.
- Test behavior at the lowest level that exposes it.
  Use integration tests only for component wiring and lifecycle behavior that unit tests cannot verify.
  Do not repeat a component's unit test matrix across its callers.
- Focus tests on repository logic: tensor layout, routing and capacity, gradients, data partitioning, loss composition, update scheduling, metric aggregation, checkpoint selection, and reproducibility.
- Test how our code configures and integrates dependencies, not whether the third-party library works internally.
  For thin wrappers, verify argument forwarding and return handling rather than re-testing library math or schema validation.
- Parameterize only distinct behaviors and boundary conditions.
  Add extra seeds, tensor shapes, or model variants only when they test a distinct risk.

### Assertions and references

- Test components through their public interfaces.
  Compute expected values from hand-calculated examples, mathematical invariants, or simple reference algorithms.
  A reference algorithm must not call the function or method under test, but it can use verified lower-level components.
- Check output tensor shapes inside behavioral tests.
  Do not write separate shape-only tests when behavioral tests already check those dimensions.
- Use controlled edge cases (such as ties, identical experts, zero-weight branches, and constant logits) to isolate specific behaviors.
  Do not treat edge-case tests as proof that the complete model learns.
- For learning tests, use a fixed, tiny dataset with distinguishable inputs and balanced classes.
  Assert both a large loss reduction and high training accuracy so that a constant predictor fails.
  Define a fixed update budget and numerical thresholds before implementation.
  Do not weaken those thresholds to make a failing test pass.
- Do not assert private framework state, exact random number sequences, exact warning messages, or incidental serialization formatting unless the specification requires them.
- Compare tensors with `torch.testing.assert_close` and set tolerances that match the numerical operation and compute backend.

### Fixtures and integration boundaries

- Use small, real objects by default: tiny tensor datasets, real model layers, temporary files, and local MLflow storage.
  Reduce fixture size before you consider a test double.
- Never mock, monkeypatch, or fake the behavior under test, its mathematical operations, its PyTorch calls, or its gradient path.
- Treat dependency-boundary test doubles as exceptions.
  Propose each new test double at the Plan gate and get explicit user approval before you write it.
  State which boundary the double replaces, why a small real object cannot work, and which integration behaviors remain untested.
  Do not use a test double merely to make a test shorter or more convenient.
- When a test double is approved, replace the smallest possible interface rather than a whole component.
  Existing mocks in the repository do not authorize new mocks.
  Setting environment variables or test configuration values is not a test double.
- Build fixtures that set up only what the assertion requires.
  For example, do not train a model to test path validation, and do not initialize MLflow to test CLI argument parsing.
- Keep a small number of real end-to-end tests for critical boundaries, such as saving and loading checkpoints and logging to local MLflow storage.
  Do not duplicate end-to-end tests across configuration combinations that unit tests already cover.
- Define test inputs directly inside unit tests.
  A separate recipe-conformance test suite can read `configs/` to check shipped configuration files and comparison invariants.
  Recipe-conformance tests must not run training, download datasets, or freeze every hyperparameter value as a static snapshot.
- Place all tests under `tests/`, use tiny inputs, and seed all random number generators.
  Tests must not download external datasets or read artifacts from the owner's training runs.
  Write temporary files only under `tmp_path`.
  Tests that verify dataset download logic may use a `localhost` server fixture.

### Devices, instrumentation, and warnings

- Use the `device` fixture (`--device=cpu|mps|cuda`, default `cpu`) for numerical and backend tests.
  Configuration, filesystem, tracking, and CPU data-preparation tests do not need the `device` fixture.
  Run selected numerical and tiny-training tests on the target accelerator instead of running all infrastructure tests on the accelerator.
- Treat `jaxtyping` and `beartype` as diagnostic tools, not as runtime validation in production.
  Keep one smoke test for the type-checking hook.
  When a function promises an explicit runtime check, test that check without relying on `beartype`.
- Keep unexpected warnings visible during test runs.
  You may add narrow, reviewed warning filters for known third-party warnings.
  Do not assert that a third-party deprecation warning must occur, and do not assert its exact message text or source file path.
- Document any compute backend limitations explicitly.
  Never fall back silently to CPU, and never report an unexecuted backend test as passed.

## Experiments and reproducibility

- **Fair comparison:** Follow the rules in "Architecture".
  Keep the dataset, data augmentation, optimizer, learning-rate schedule, number of optimization steps, and effective batch size identical across compared model variants.
  Never tune a hyperparameter for only one model variant.
- **Stages and paths:** Define explicit input paths, output paths, and dependencies for every pipeline stage.
  Use only explicit path arguments or approved default paths; never guess paths.
  Read all numerical settings from configuration files, not from code constants or environment variables.
  Follow the [pipeline contract](docs/experiment_spec.md#pipeline-and-local-artifacts) and ask for approval before you introduce new path conventions.
- **Seeds:** Seed all random operations (weight initialization, data augmentation, and data loading) from the configuration file.
  Seed the train/validation split with its dedicated fixed seed so that every run uses the exact same split.
- **Test set:** Select models using only validation-set metrics.
  Evaluate the official test set only once per run, using the best validation checkpoint.
- **Tracking:** Log the complete resolved configuration, Git provenance, classification metrics, and router metrics to MLflow as required by the specification.
- **Compute:** Agents may run only short smoke tests on a tiny data subset.
  Only the repository owner starts full training runs.

## Project layout

Place Python source files under `src/moe_experiments/` and mirror that directory structure under `tests/`.
Create a new package or directory only in the step that first requires it.
Never place runtime artifacts inside `src/` or `tests/`.
Write runtime artifacts only to the gitignored `data/`, `models/`, and `mlflow/` directories using explicit stage inputs or approved defaults.

### Architecture

Implement complete model architectures in this repository.
Never import complete models or model families from external libraries (such as Hugging Face, `timm`, or `torchvision.models`).
You may use standard PyTorch layers and functions (such as `nn.Linear`, `nn.LayerNorm`, `nn.MultiheadAttention`, and `F.scaled_dot_product_attention`).

Dense ViT and MoE ViT models must differ only in the FFN module inside each Transformer block.
Keep the attention module and the FFN call interface identical across dense and MoE blocks.
Do not use `nn.TransformerEncoderLayer`, because its internal FFN cannot be replaced with an MoE layer.

## Review summary

At the Review gate, present these eight sections in this exact order, and then ask the user for approval:

1. **What changed:** List every created or modified file as a link, with a one-line description for each file.
2. **Why:** Explain how the changes satisfy the approved plan, and list any deviations from the plan with their reasons.
3. **Concepts explained:** Explain the key concepts and any non-obvious lines of code (with links) so the owner can understand every line.
4. **Tests:** List the distinct behaviors protected, the tests added, reused, consolidated, or removed, the pre-fix failure evidence, and any remaining limitations.
   Explain any changes made to approved tests.
   Do not use test counts or coverage percentages as evidence of correctness.
5. **Verification:** List the verification commands and their results.
   State the independent reviewer's identity, findings, and resolution, or state why an independent review was not required.
6. **Noticed, not changed:** List any unrelated issues that you noticed and left unchanged.
7. **OBSERVATIONS.md:** List any entries added to [OBSERVATIONS.md](OBSERVATIONS.md) in this step (see "Observations log").
8. **Commit audit:** List the branch name and the ordered stage commit hashes with their Conventional Commit subjects (including scaffolds, checkpoints, and test corrections).
   If you skipped the red stage, state the approved reason.
   Propose the commit message for any post-approval bookkeeping commit, and report the push result after approval.

## Observations log

Add an entry to [OBSERVATIONS.md](OBSERVATIONS.md) during a step when you record a design trade-off, discover a library behavior or limitation, or analyze a result for the owner.
Follow the maintenance rules and entry template in [OBSERVATIONS.md](OBSERVATIONS.md).
Review all [OBSERVATIONS.md](OBSERVATIONS.md) changes at the Review gate together with the rest of the step.
