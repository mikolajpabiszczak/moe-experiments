# AGENTS.md

Instructions for AI coding agents in this repository.

## Purpose and authority

This repository compares dense Vision Transformers with sparse Mixture-of-Experts (MoE) models on CIFAR-100.
The owner wants to understand every line of code.
Write readable code and make small, reviewable changes.

- [Specification](docs/experiment_spec.md): authoritative experiment contracts, future requirements, and open decisions.
  If code disagrees with it, or an open decision blocks implementation, stop and ask the user.
- [Implementation plan](docs/implementation_plan.md): ordered steps and status, not a source of contracts.
- [OBSERVATIONS.md](OBSERVATIONS.md): append-only rationale, findings, and library notes, not a source of contracts.
- [README.md](README.md): setup and essential commands.
- [Historical conversation](docs/moe_cifar100_conversation.md): background, not an authoritative specification.

Later approved specification revisions replace earlier proposals.
The implementation plan and observations never override the specification.

## Mandatory reading

These documents contain mandatory rules, not optional background.
Read each complete document before the activity listed; a link does not mean its contents are already loaded.

| Before this activity | Read |
| --- | --- |
| Planning any file change, modifying Git state, or conducting the Review gate | [Agent workflow](docs/agent_workflow.md) |
| Planning Python or dependency changes, including Python tests | [Coding standards](docs/coding_standards.md) |
| Proposing or changing tests, fixtures, doubles, or acceptance criteria | [Testing policy](docs/testing_policy.md) |
| Planning or changing experiment behavior | Relevant current contracts and open decisions in the [specification](docs/experiment_spec.md) |

Read-only investigations, reviews, and explanations do not require the change gates.
Read the relevant policies when evaluating code or tests against them.

## Critical safeguards

- All file changes follow the step protocol in every mode, including autopilot, auto-approve, and background runs.
  Maintenance outside the numbered plan is a separate step requiring approval.
- Ask the user with the question tool when available, and stop until they answer.
  Do not skip, merge, or batch approval gates.
- Do not edit files before Plan approval and branch-ready evidence. Never edit or commit on `main`.
- Only the main agent modifies Git state and owns tests, implementation, documentation, verification, and commits.
  Delegate only independent reviews, not routine red or green work.
- Preserve unrelated work and untracked files. Stop for overlapping changes, someone else's staged files, or uncertain branch ownership.
- Never amend, rebase, squash, reset, restore, stash, force-push, delete branches, or modify tags.
  The only permitted merge is a fast-forward of local `main` at the start of a new phase.
  The user opens and squash-merges PRs; agents do not open or merge them.
- Do not push before Review approval or include unreviewed changes. Never push `main`, all branches, tags, or branch deletions.
- Stop and ask for specification ambiguity, out-of-scope verification failures, or new dependencies.
- Do not download datasets or start a training run longer than a smoke test without user approval.
  Only the owner starts full training runs.
- Use `uv`, not `pip`, and never edit `uv.lock` manually.
- Do not commit datasets, model checkpoints, MLflow run data, or large binary files to the repository.
- Do not put secrets, tokens, or machine-specific absolute paths in code or configuration files.
- Do not delete or move files outside the scope of the current step.
- Do not silence checks, weaken assertions, skip tests, or add dependency-boundary doubles without the required approval.
  Never replace the behavior under test, its mathematical operations, PyTorch calls, or gradient path with mocks, monkeypatches, or fakes.
- If gates were bypassed, stop immediately and keep the work.
  Report the missing evidence and ask for a recovery plan; do not manufacture retroactive red-stage evidence or commits.

## Step protocol

Follow the complete [workflow](docs/agent_workflow.md#step-protocol), including its exceptions and stop conditions:

1. **Plan gate:** present the mini-plan and obtain approval before editing.
2. **Branch ready:** report branch, remote, base hash, and new-phase alignment or continuation ownership.
3. **Red complete or waived:** report genuine failing-test evidence and its commit, or the approved waiver.
4. **Green:** implement without changing tests or contracts; verify and commit separately.
5. **Verify:** run the applicable checks, save output, and complete any required independent review.
6. **Review gate:** present the eight-section summary and obtain approval; repeat after requested changes.
7. **Finalize and push:** commit approved completion bookkeeping separately, push the reviewed branch, and report results.

One step = one concept, with separate stage commits.
Multiple approved steps may share a phase branch and PR.
If scope grows, stop, propose a split, and return to the Plan gate.
Mark numbered steps done only after verification and Review approval.

## Commands

Use the [verification commands](docs/agent_workflow.md#commands) and
[README](README.md#tracking-and-development). Run the smallest applicable checks first.
Documentation-only steps need applicable documentation checks, not Python checks or runtime tests.

## Code standards

The [coding standards](docs/coding_standards.md) own Python conventions, stack, dependencies, tensor shapes, layout, and architecture guidance.
Read them before planning Python or dependency changes.

## Testing

The [testing policy](docs/testing_policy.md) owns test mechanics; the
[specification](docs/experiment_spec.md#verification-requirements) owns required experiment verification.
Read the policy before proposing tests, not only before editing them.

## Observations log

Add an entry to [OBSERVATIONS.md](OBSERVATIONS.md) during a step when you record a design trade-off, discover a library behavior or limitation, or analyze a result for the owner.
Follow the maintenance rules and entry template in [OBSERVATIONS.md](OBSERVATIONS.md).
Review all [OBSERVATIONS.md](OBSERVATIONS.md) changes at the Review gate together with the rest of the step.
