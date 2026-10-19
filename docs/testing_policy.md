# Testing policy

Read this complete document before proposing or changing tests, fixtures, doubles, or acceptance criteria.
It defines test mechanics required by [AGENTS.md](../AGENTS.md), not experiment contracts.
Follow the [workflow](agent_workflow.md#redgreen-stages) for red/green stages, test corrections, and approval requirements.

Write tests to protect experiment correctness, not to increase coverage numbers.
Maintain a small test suite that catches plausible repository bugs instead of testing every input type or third-party library behavior.
See [the specification](experiment_spec.md#verification-requirements) for the required experiment verification checks.

## Choosing tests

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

## Assertions and references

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

## Fixtures and integration boundaries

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

## Devices, instrumentation, and warnings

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
