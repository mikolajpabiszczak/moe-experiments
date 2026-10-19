# Agent workflow

Read this complete document before planning any file change or modifying Git state.
It defines the detailed procedure required by [AGENTS.md](../AGENTS.md).
Read the [testing policy](testing_policy.md) before proposing tests and the
[coding standards](coding_standards.md) before planning Python or dependency changes.

## Document responsibilities

Keep each document in its assigned role.
Update specification contracts in place and replace obsolete text.
Do not append approval history or step chronology to the specification.
Record approved contracts in the same step before you implement the code.
After you complete the implementation, describe the implemented behavior directly.
Keep future requirements and unresolved decisions in separate sections.
Keep detailed contracts out of [README.md](../README.md) when a short instruction and a link to the specification are sufficient.

## Step protocol

Follow these gates for all file changes in every mode, including autopilot, auto-approve, and background runs.
You do not need these gates for read-only investigations, reviews, or explanations.
Follow [docs/implementation_plan.md](implementation_plan.md) for planned implementation steps.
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
   Mark a numbered step as done in [docs/implementation_plan.md](implementation_plan.md) only after verification passes and the user approves the review.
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

- Do not modify Git state outside the rules in "Git and MR workflow".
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

`TY_UV=1` enables `ty` direct-dependency checks through `uv` (see [OBSERVATIONS.md](../OBSERVATIONS.md) for details).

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
See [README.md](../README.md) for developer tools that are not project dependencies (`uv`, `pre-commit`, and `commitizen`).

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
7. **OBSERVATIONS.md:** List any entries added to [OBSERVATIONS.md](../OBSERVATIONS.md) in this step (see [Observations log](../AGENTS.md#observations-log)).
8. **Commit audit:** List the branch name and the ordered stage commit hashes with their Conventional Commit subjects (including scaffolds, checkpoints, and test corrections).
   If you skipped the red stage, state the approved reason.
   Propose the commit message for any post-approval bookkeeping commit, and report the push result after approval.
