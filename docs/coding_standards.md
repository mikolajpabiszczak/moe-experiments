# Coding standards

Read this complete document before planning Python or dependency changes, including Python tests.
It defines development standards required by [AGENTS.md](../AGENTS.md).
Follow the [workflow](agent_workflow.md) for approvals and the
[testing policy](testing_policy.md) when proposing or changing tests.
The [specification](experiment_spec.md) remains authoritative for experiment contracts.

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

## Dependencies

- To add a runtime package, run `uv add <package>`.
- To add a development tool, run `uv add --dev <package>`.
- To remove a package, run `uv remove <package>`.
- Commit dependency changes in `pyproject.toml` and `uv.lock` together in the same commit.
  Changes that only modify tool configuration in `pyproject.toml` do not require a `uv.lock` change.
- Ask the user for approval before you add any package (see "Tech stack").
- Keep tool versions synchronized between `uv.lock` and `.pre-commit-config.yaml` (for example, `ruff`).
  When you update a tool version in one file, update it in the other file in the same step.
- Do not edit `uv.lock` manually, and do not install packages with `pip`. Use `uv`.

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
- Write small, focused modules and functions with one concept per module (for example, `models/moe/router.py`).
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
- Do not silence checks to make them pass.
  Do not add `# ty: ignore`, `# type: ignore`, `# noqa`, `pytest.skip`, `xfail`, or weaker assertions without user approval.
  When the user approves a type-check ignore comment, specify the exact rule name: `# ty: ignore[rule]`.
  Never use `# type: ignore`, because `ty` ignores it in this project.

Ruff does not verify complete docstrings or keyword arguments in all calls.
Manually check `Args`, `Returns`, `Raises` (including propagated exceptions), constructor docstrings, tensor shapes, and keyword arguments at every call site.

## Tensor shapes

Annotate tensor parameters and return values with `jaxtyping`.
During tests, `beartype` checks these shape annotations automatically (configured in `pyproject.toml`; disabled during training).
Inside functions, add a short inline comment with the new tensor shape whenever a tensor operation changes the shape.

Because `beartype` also checks non-tensor type hints during tests, pass `2.0` instead of `2` for `float` parameters.
See [OBSERVATIONS.md](../OBSERVATIONS.md) for details.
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

## Experiments and reproducibility

These development safeguards follow the [specification](experiment_spec.md), which owns the experiment contracts.

- **Fair comparison:** Follow the rules in "Architecture".
  Keep the dataset, data augmentation, optimizer, learning-rate schedule, number of optimization steps, and effective batch size identical across compared model variants.
  Never tune a hyperparameter for only one model variant.
- **Stages and paths:** Define explicit input paths, output paths, and dependencies for every pipeline stage.
  Use only explicit path arguments or approved default paths; never guess paths.
  Read all numerical settings from configuration files, not from code constants or environment variables.
  Follow the [pipeline contract](experiment_spec.md#pipeline-and-local-artifacts) and ask for approval before you introduce new path conventions.
- **Seeds:** Seed all random operations (weight initialization, data augmentation, and data loading) from the configuration file.
  Seed the train/validation split with its dedicated fixed seed so that every run uses the exact same split.
- **Test set:** Select models using only validation-set metrics.
  Evaluate the official test set once per training run using its best validation checkpoint.
  A full-test retry is permitted only under the [final-test evaluation contract](experiment_spec.md#final-test-evaluation).
- **Tracking:** Log the complete resolved configuration, Git provenance, classification metrics, and router metrics to MLflow as required by the specification.
- **Compute:** Agents may run only short smoke tests on a tiny data subset.
  Only the repository owner starts full training runs.

## Project layout

Place Python source files under `src/moe_experiments/` and mirror that directory structure under `tests/`.
Create a new package or directory only in the step that first requires it.
Never place runtime artifacts inside `src/` or `tests/`.
Use explicit paths or approved defaults for runtime artifacts.
The selected tracking directory holds MLflow artifacts and run staging; datasets and splits remain external inputs.

## Architecture

Implement complete model architectures in this repository.
Never import complete models or model families from external libraries (such as Hugging Face, `timm`, or `torchvision.models`).
You may use standard PyTorch layers and functions (such as `nn.Linear`, `nn.LayerNorm`, `nn.MultiheadAttention`, and `F.scaled_dot_product_attention`).

Dense ViT and MoE ViT models must differ only in the FFN module inside each Transformer block.
Keep the attention module and the FFN call interface identical across dense and MoE blocks.
Do not use `nn.TransformerEncoderLayer`, because its internal FFN cannot be replaced with an MoE layer.
