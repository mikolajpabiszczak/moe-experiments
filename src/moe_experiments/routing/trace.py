"""Encode and validate the versioned discrete routing tensor bundle."""

import os
from dataclasses import dataclass
from pathlib import Path
from pickle import UnpicklingError

import torch
from jaxtyping import Bool, Float, Int
from torch import Tensor

from moe_experiments.models.moe.ffn import RoutingTrace
from moe_experiments.tracking import sync_directory, sync_file

SCHEMA_VERSION: int = 1
TRACE_FILENAME: str = "trace.pt"
PENDING_TRACE_FILENAME: str = "trace.pt.tmp"
_LABEL_SHAPE: str = "B"
_SAMPLE_SHAPE: str = "N"
_OFFSET_SHAPE: str = "R_plus_1"
_ASSIGNMENT_SHAPE: str = "A"


@dataclass(frozen=True)
class TraceLayout:
    """The image, layer, token and choice dimensions of a discrete trace.

    Args:
        sample_count: Total images in the official test set.
        num_layers: Number of routed blocks.
        tokens_per_image: Tokens per image in each layer, including CLS.
        top_k: Number of requested choices in this discrete capture.
        num_experts: Number of available experts per layer.
        num_classes: Number of label classes.
    """

    sample_count: int
    num_layers: int
    tokens_per_image: int
    top_k: int
    num_experts: int
    num_classes: int

    @property
    def layer_indices(self) -> list[int]:
        """Return the block indices in model order."""
        return list(range(self.num_layers))

    @property
    def token_count(self) -> int:
        """Return the number of token rows, counting each layer separately."""
        return self.sample_count * self.num_layers * self.tokens_per_image

    @property
    def assignment_count(self) -> int:
        """Return the number of requested assignments in a complete trace."""
        return self.token_count * self.top_k

    @property
    def header(self) -> dict[str, object]:
        """Return the dimensions needed to read the trace offline."""
        return {
            "schema_version": SCHEMA_VERSION,
            "layer_indices": self.layer_indices,
            "tokens_per_image": self.tokens_per_image,
            "num_experts": self.num_experts,
            "num_classes": self.num_classes,
        }


class TraceRecorder:
    """Collect ordered inference batches in preallocated CPU tensors.

    Args:
        layout: Expected full trace dimensions.
    """

    def __init__(self, *, layout: TraceLayout) -> None:
        self._layout = layout
        self._sample_count = 0
        self._labels = torch.empty(
            size=(layout.sample_count,), dtype=torch.int64, device="cpu"
        )
        shapes = (layout.assignment_count,)
        self._expert_ids = torch.empty(
            size=shapes, dtype=torch.int32, device="cpu"
        )
        self._retained = torch.empty(
            size=shapes, dtype=torch.bool, device="cpu"
        )
        self._gate_weights = torch.empty(
            size=shapes, dtype=torch.float32, device="cpu"
        )

    def append(
        self,
        *,
        labels: Int[Tensor, _LABEL_SHAPE],
        traces: dict[int, RoutingTrace],
    ) -> None:
        """Record one complete batch in image, block, token, choice order.

        Args:
            labels: True labels for the batch, shaped (B,).
            traces: Per-block traces from the batch's single forward.

        Raises:
            ValueError: If the batch or its traces have unexpected dimensions.
            RuntimeError: If PyTorch cannot copy a batch to CPU.
        """
        layout = self._layout
        batch_size = labels.shape[0]
        start = self._sample_count
        end = start + batch_size
        if end > layout.sample_count or list(traces) != layout.layer_indices:
            raise ValueError(
                "Routing capture has unexpected samples or layers"
            )
        shape = (batch_size, layout.tokens_per_image, layout.top_k)
        for trace in traces.values():
            if not (
                trace.expert_ids.shape
                == trace.retained.shape
                == trace.gate_weights.shape
                == shape
            ):
                raise ValueError(
                    "Routing capture has an unexpected layer shape"
                )

        self._labels[start:end].copy_(other=labels)
        # A view of the CPU storage lets each block copy directly into its
        # image slots, without stacking an additional batch on the device.
        batch_shape = (layout.sample_count, layout.num_layers, *shape[1:])
        expert_ids = self._expert_ids.view(size=batch_shape)  # (I, M, L, K)
        retained = self._retained.view(size=batch_shape)  # (I, M, L, K)
        gate_weights = self._gate_weights.view(
            size=batch_shape
        )  # (I, M, L, K)
        for layer, trace in traces.items():
            expert_ids[start:end, layer].copy_(other=trace.expert_ids)
            retained[start:end, layer].copy_(other=trace.retained)
            gate_weights[start:end, layer].copy_(other=trace.gate_weights)
        self._sample_count = end

    def write(self, *, workspace: Path, metadata: dict[str, object]) -> None:
        """Durably stage a complete trace; a partial pass has no final file.

        Args:
            workspace: The newly created attempt staging directory.
            metadata: Capture identity and attempt information.

        Raises:
            ValueError: If the recorder has not covered the full dataset.
            OSError: If staging cannot be written or synced.
            RuntimeError: If PyTorch cannot serialize the bundle.
        """
        layout = self._layout
        if self._sample_count != layout.sample_count:
            raise ValueError("Routing capture did not cover the full test set")
        bundle = {
            **metadata,
            **layout.header,
            "labels": self._labels,
            "token_offsets": torch.arange(
                start=0,
                end=layout.assignment_count + 1,
                step=layout.top_k,
                dtype=torch.int64,
                device="cpu",
            ),
            "expert_ids": self._expert_ids,
            "retained": self._retained,
            "gate_weights": self._gate_weights,
        }
        temporary = workspace / PENDING_TRACE_FILENAME
        torch.save(obj=bundle, f=temporary)
        sync_file(path=temporary)
        os.replace(src=temporary, dst=workspace / TRACE_FILENAME)
        sync_directory(path=workspace)


def _read_vector(
    *, bundle: dict[str, object], key: str, size: int, dtype: torch.dtype
) -> Tensor:
    tensor = bundle.get(key)
    if not isinstance(tensor, Tensor) or (
        tensor.shape != (size,)
        or tensor.dtype != dtype
        or tensor.layout != torch.strided
    ):
        raise ValueError(f"Invalid routing trace array: {key}")
    return tensor


def validate_trace(
    *, path: Path, metadata: dict[str, object], layout: TraceLayout
) -> None:
    """Verify a complete discrete trace matches its expected attempt.

    Args:
        path: Staged or published bundle to check.
        metadata: Expected capture identity and attempt information.
        layout: Expected full trace dimensions.

    Raises:
        ValueError: If the bundle cannot be decoded or its evidence is invalid.
        OSError: If the file cannot be accessed.
    """
    try:
        bundle = torch.load(f=path, map_location="cpu", weights_only=True)
    except (RuntimeError, EOFError, UnpicklingError) as error:
        raise ValueError("Could not decode the routing trace") from error

    expected = {**metadata, **layout.header}
    if not isinstance(bundle, dict) or any(
        bundle.get(key) != value for key, value in expected.items()
    ):
        raise ValueError("Routing trace metadata does not match the attempt")

    labels = _read_vector(
        bundle=bundle,
        key="labels",
        size=layout.sample_count,
        dtype=torch.int64,
    )
    offsets = _read_vector(
        bundle=bundle,
        key="token_offsets",
        size=layout.token_count + 1,
        dtype=torch.int64,
    )
    ids = _read_vector(
        bundle=bundle,
        key="expert_ids",
        size=layout.assignment_count,
        dtype=torch.int32,
    )
    _read_vector(
        bundle=bundle,
        key="retained",
        size=layout.assignment_count,
        dtype=torch.bool,
    )
    weights = _read_vector(
        bundle=bundle,
        key="gate_weights",
        size=layout.assignment_count,
        dtype=torch.float32,
    )
    if labels.min().item() < 0 or labels.max().item() >= layout.num_classes:
        raise ValueError("Routing trace labels are outside the class range")
    if (
        offsets[0].item() != 0
        or not torch.all(input=offsets.diff() == layout.top_k).item()
    ):
        raise ValueError("Routing trace does not cover every token's choices")
    if ids.min().item() < 0 or ids.max().item() >= layout.num_experts:
        raise ValueError("Routing trace IDs are outside the expert range")
    if not torch.all(input=(weights >= 0) & (weights <= 1)).item():
        raise ValueError(
            "Routing trace gate weights are not valid probabilities"
        )


@dataclass(frozen=True)
class LoadedTrace:
    """Validated discrete routing trace tensors and dimensions on CPU.

    Args:
        labels: True class labels in test-set order, shaped (N,).
        token_offsets: Flat assignment offsets per image-layer-token row,
            shaped (R_plus_1,).
        expert_ids: Router-ordered expert indices for every assignment,
            shaped (A,).
        retained: Dispatcher retention flags for every assignment, shaped (A,).
        gate_weights: Raw softmax probabilities for every assignment,
            shaped (A,).
        layer_indices: Zero-based MoE block indices in model order.
        tokens_per_image: Tokens per image in each layer, including CLS.
        top_k: Number of requested router choices per token.
        num_experts: Number of available experts per layer.
        num_classes: Number of target label classes.
        capture_run_id: Optional MLflow capture run ID from bundle metadata.
        source_run_id: Optional source training run ID from bundle metadata.
    """

    labels: Int[Tensor, _SAMPLE_SHAPE]
    token_offsets: Int[Tensor, _OFFSET_SHAPE]
    expert_ids: Int[Tensor, _ASSIGNMENT_SHAPE]
    retained: Bool[Tensor, _ASSIGNMENT_SHAPE]
    gate_weights: Float[Tensor, _ASSIGNMENT_SHAPE]
    layer_indices: tuple[int, ...]
    tokens_per_image: int
    top_k: int
    num_experts: int
    num_classes: int
    capture_run_id: str | None = None
    source_run_id: str | None = None

    @property
    def sample_count(self) -> int:
        """Return the number of images recorded in the trace."""
        return int(self.labels.shape[0])

    @property
    def num_layers(self) -> int:
        """Return the number of routed MoE layers."""
        return len(self.layer_indices)

    @property
    def patches_per_image(self) -> int:
        """Return the number of patch tokens per image, excluding CLS."""
        return self.tokens_per_image - 1


def load_trace_file(*, path: Path) -> LoadedTrace:
    """Decode and validate a discrete routing trace file on CPU.

    Args:
        path: Path to a serialized ``trace.pt`` bundle.

    Returns:
        Validated ``LoadedTrace`` holding CPU tensors and dimensions.

    Raises:
        ValueError: If the bundle cannot be decoded or fails validation.
        OSError: If the file cannot be read.
    """
    try:
        bundle = torch.load(f=path, map_location="cpu", weights_only=True)
    except (RuntimeError, EOFError, UnpicklingError) as error:
        raise ValueError("Could not decode the routing trace") from error
    if (
        not isinstance(bundle, dict)
        or bundle.get("schema_version") != SCHEMA_VERSION
    ):
        raise ValueError("Invalid routing trace schema")

    required = (
        "layer_indices",
        "tokens_per_image",
        "num_experts",
        "num_classes",
        "labels",
        "token_offsets",
        "expert_ids",
        "retained",
        "gate_weights",
    )
    if any(key not in bundle for key in required):
        raise ValueError("Routing trace is missing required fields")
    layer_indices = bundle["layer_indices"]
    tokens_per_image = bundle["tokens_per_image"]
    num_experts = bundle["num_experts"]
    num_classes = bundle["num_classes"]
    if not (
        isinstance(layer_indices, list)
        and layer_indices
        and all(isinstance(layer, int) for layer in layer_indices)
        and layer_indices == list(range(len(layer_indices)))
        and isinstance(tokens_per_image, int)
        and tokens_per_image > 0
        and isinstance(num_experts, int)
        and num_experts > 0
        and isinstance(num_classes, int)
        and num_classes > 0
    ):
        raise ValueError("Invalid routing trace dimensions")
    labels = bundle["labels"]
    offsets = bundle["token_offsets"]
    ids = bundle["expert_ids"]
    retained = bundle["retained"]
    weights = bundle["gate_weights"]
    if not (
        isinstance(labels, Tensor)
        and labels.ndim == 1
        and labels.dtype == torch.int64
        and labels.numel() > 0
        and isinstance(offsets, Tensor)
        and offsets.ndim == 1
        and offsets.dtype == torch.int64
        and isinstance(ids, Tensor)
        and ids.ndim == 1
        and ids.dtype == torch.int32
        and isinstance(retained, Tensor)
        and retained.dtype == torch.bool
        and isinstance(weights, Tensor)
        and weights.dtype == torch.float32
        and all(
            tensor.device.type == "cpu"
            for tensor in (labels, offsets, ids, retained, weights)
        )
    ):
        raise ValueError("Invalid routing trace arrays")
    expected_offsets = (
        labels.shape[0] * len(layer_indices) * tokens_per_image + 1
    )
    if offsets.shape != (expected_offsets,) or offsets[0].item() != 0:
        raise ValueError(
            "Routing trace offsets do not cover the full token set"
        )
    differences = offsets.diff()
    if differences.numel() == 0 or not torch.all(input=differences > 0).item():
        raise ValueError("Routing trace offsets must be strictly increasing")
    if not torch.all(input=differences == differences[0]).item():
        raise ValueError(
            "Routing trace must use uniform discrete top-k offsets"
        )
    top_k = int(differences[0].item())
    expected_assignments = (expected_offsets - 1) * top_k
    if retained.shape != ids.shape or weights.shape != ids.shape:
        raise ValueError(
            "Routing trace assignment arrays have different shapes"
        )
    if (
        ids.numel() != expected_assignments
        or offsets[-1].item() != expected_assignments
        or top_k <= 0
    ):
        raise ValueError("Routing trace assignment coverage is inconsistent")
    if labels.min().item() < 0 or labels.max().item() >= num_classes:
        raise ValueError("Routing trace labels are outside the class range")
    if ids.min().item() < 0 or ids.max().item() >= num_experts:
        raise ValueError(
            "Routing trace expert IDs are outside the expert range"
        )
    if (
        not torch.isfinite(weights).all().item()
        or not torch.all(input=(weights >= 0) & (weights <= 1)).item()
    ):
        raise ValueError("Routing trace gate weights are invalid")
    capture_run_id = bundle.get("capture_run_id")
    identity = bundle.get("capture_identity")
    source_run_id = (
        identity.get("source_run_id") if isinstance(identity, dict) else None
    )
    return LoadedTrace(
        labels=labels,
        token_offsets=offsets,
        expert_ids=ids,
        retained=retained,
        gate_weights=weights,
        layer_indices=tuple(layer_indices),
        tokens_per_image=tokens_per_image,
        top_k=top_k,
        num_experts=num_experts,
        num_classes=num_classes,
        capture_run_id=capture_run_id
        if isinstance(capture_run_id, str)
        else None,
        source_run_id=source_run_id
        if isinstance(source_run_id, str)
        else None,
    )
