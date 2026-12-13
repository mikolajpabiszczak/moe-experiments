"""Offline class-conditioned summaries for discrete top-k routing traces."""

from dataclasses import dataclass
from typing import Literal

import torch
from jaxtyping import Bool, Float, Int
from torch import Tensor

from moe_experiments.routing.trace import LoadedTrace

RANK_TIE: int = -1
RANK_NONE: int = -2

_CLASS_SHAPE: str = "C_cls"
_LAYER_SHAPE: str = "M"

type TokenScope = Literal["cls", "patches"]
type ChoiceScope = Literal["first", "all"]
type AssignmentScope = Literal["requested", "executed"]
type UsageDenominator = Literal[
    "requested_assignments", "tokens", "executed_assignments"
]
type PairDenominator = Literal["tokens", "executed_pairs"]
type Weighting = Literal["count", "gate"]


@dataclass(frozen=True)
class ImageExpertUsage:
    """Per-image, per-layer expert usage vectors for a selected view.

    Args:
        values: Expert counts or gate-weight sums shaped (N, M, E).
        active_assignments: Qualifying assignments per image and layer,
            shaped (N, M).
        requested_assignments_per_image: Total requested assignments per image
            and layer in this view.
        tokens_per_image: Number of tokens per image in this view.
        no_assignment_mask: True where zero qualifying assignments occurred,
            shaped (N, M).
        token_scope: Token subset summarized (``cls`` or ``patches``).
        choice_scope: Router choice subset (``first`` or ``all``).
        assignment_scope: Assignment filter (``requested`` or ``executed``).
        weighting: Per-assignment weighting (``count`` or ``gate``).
    """

    values: Float[Tensor, "N M E"]
    active_assignments: Int[Tensor, "N M"]
    requested_assignments_per_image: int
    tokens_per_image: int
    no_assignment_mask: Bool[Tensor, "N M"]
    token_scope: TokenScope
    choice_scope: ChoiceScope
    assignment_scope: AssignmentScope
    weighting: Weighting


@dataclass(frozen=True)
class ClassExpertUsageSummary:
    """Class-conditioned versus overall expert usage for a selected view.

    Args:
        class_image_counts: Number of images per true class, shaped (C_cls,).
        overall_values: Total counts or gate weights across all images,
            shaped (M, E).
        class_values: Total counts or gate weights per class,
            shaped (M, C_cls, E).
        overall_shares: Overall expert shares under ``denominator``,
            shaped (M, E).
        class_shares: Per-class expert shares under ``denominator``,
            shaped (M, C_cls, E).
        share_diff: Signed difference ``class_shares - overall_shares``,
            shaped (M, C_cls, E).
        relative_lift: Ratio ``class_shares / overall_shares``,
            shaped (M, C_cls, E).
        overall_no_assignment_images: Images with zero active assignments per
            layer, shaped (M,).
        class_no_assignment_images: Images with zero active assignments per
            layer and class, shaped (M, C_cls).
        overall_drop_rate: Fraction of requested assignments dropped per layer,
            shaped (M,).
        class_drop_rate: Fraction of requested assignments dropped per layer
            and class, shaped (M, C_cls).
        token_scope: Token subset summarized.
        choice_scope: Router choice subset summarized.
        assignment_scope: Assignment filter summarized.
        denominator: Denominator used for ``overall_shares`` and
            ``class_shares``.
        weighting: Per-assignment weighting used.
    """

    class_image_counts: Int[Tensor, _CLASS_SHAPE]
    overall_values: Float[Tensor, "M E"]
    class_values: Float[Tensor, "M C_cls E"]
    overall_shares: Float[Tensor, "M E"]
    class_shares: Float[Tensor, "M C_cls E"]
    share_diff: Float[Tensor, "M C_cls E"]
    relative_lift: Float[Tensor, "M C_cls E"]
    overall_no_assignment_images: Int[Tensor, _LAYER_SHAPE]
    class_no_assignment_images: Int[Tensor, "M C_cls"]
    overall_drop_rate: Float[Tensor, _LAYER_SHAPE]
    class_drop_rate: Float[Tensor, "M C_cls"]
    token_scope: TokenScope
    choice_scope: ChoiceScope
    assignment_scope: AssignmentScope
    denominator: UsageDenominator
    weighting: Weighting


@dataclass(frozen=True)
class PatchRankSummary:
    """Within-image patch-usage ranks and shares across layers and classes.

    Args:
        image_ranks: Per-image competition rank state at each layer and rank
            position (``0..E-1``, ``RANK_TIE``, or ``RANK_NONE``),
            shaped (N, M, E).
        image_rank_shares: Per-image share of the count at each rank position
            under ``denominator``, shaped (N, M, E).
        overall_rank_counts: Image counts per layer, rank, and state
            (``E + 2`` states), shaped (M, E, S).
        class_rank_counts: Image counts per layer, class, rank, and state,
            shaped (M, C_cls, E, S).
        overall_rank_mean_shares: Mean rank share across images occupying each
            state, shaped (M, E, S).
        class_rank_mean_shares: Per-class mean rank share across images
            occupying each state, shaped (M, C_cls, E, S).
        state_labels: Ordered labels for the ``S = E + 2`` state axis
            (``expert_0`` .. ``expert_{E-1}``, ``tie``, ``none``).
        choice_scope: Router choice subset summarized.
        assignment_scope: Assignment filter summarized.
        denominator: Denominator used for rank shares.
    """

    image_ranks: Int[Tensor, "N M E"]
    image_rank_shares: Float[Tensor, "N M E"]
    overall_rank_counts: Int[Tensor, "M E S"]
    class_rank_counts: Int[Tensor, "M C_cls E S"]
    overall_rank_mean_shares: Float[Tensor, "M E S"]
    class_rank_mean_shares: Float[Tensor, "M C_cls E S"]
    state_labels: tuple[str, ...]
    choice_scope: ChoiceScope
    assignment_scope: AssignmentScope
    denominator: UsageDenominator


@dataclass(frozen=True)
class RankedFlowSummary:
    """Image-level adjacent-layer transitions at a selected patch-usage rank.

    Args:
        rank: Zero-based patch-usage rank (0 = winner, 1 = runner-up, ...).
        state_labels: Ordered labels for the ``S = E + 2`` state axis.
        overall_transitions: Adjacent-layer transition counts across all
            images, shaped (M_minus_1, S, S).
        class_transitions: Adjacent-layer transition counts per true class,
            shaped (C_cls, M_minus_1, S, S).
        class_image_counts: Number of images per true class, shaped (C_cls,).
        choice_scope: Router choice subset summarized.
        assignment_scope: Assignment filter summarized.
    """

    rank: int
    state_labels: tuple[str, ...]
    overall_transitions: Int[Tensor, "M_minus_1 S S"]
    class_transitions: Int[Tensor, "C_cls M_minus_1 S S"]
    class_image_counts: Int[Tensor, _CLASS_SHAPE]
    choice_scope: ChoiceScope
    assignment_scope: AssignmentScope


@dataclass(frozen=True)
class Top2PairSummary:
    """Unordered top-2 expert pair frequencies per class versus overall.

    Args:
        pairs: Canonical unordered expert pairs ``(a, b)`` with ``a < b``.
        class_image_counts: Number of images per true class, shaped (C_cls,).
        overall_counts: Pair counts across all images, shaped (M, P).
        class_counts: Pair counts per class, shaped (M, C_cls, P).
        overall_shares: Overall pair shares under ``denominator``,
            shaped (M, P).
        class_shares: Per-class pair shares under ``denominator``,
            shaped (M, C_cls, P).
        share_diff: Signed difference ``class_shares - overall_shares``,
            shaped (M, C_cls, P).
        relative_lift: Ratio ``class_shares / overall_shares``,
            shaped (M, C_cls, P).
        overall_single_retained_tokens: Tokens with exactly one retained choice
            per layer, shaped (M,).
        class_single_retained_tokens: Tokens with exactly one retained choice
            per layer and class, shaped (M, C_cls).
        overall_zero_retained_tokens: Tokens with zero retained choices per
            layer, shaped (M,).
        class_zero_retained_tokens: Tokens with zero retained choices per layer
            and class, shaped (M, C_cls).
        token_scope: Token subset summarized.
        assignment_scope: Assignment filter summarized.
        denominator: Denominator used for pair shares.
    """

    pairs: tuple[tuple[int, int], ...]
    class_image_counts: Int[Tensor, _CLASS_SHAPE]
    overall_counts: Int[Tensor, "M P"]
    class_counts: Int[Tensor, "M C_cls P"]
    overall_shares: Float[Tensor, "M P"]
    class_shares: Float[Tensor, "M C_cls P"]
    share_diff: Float[Tensor, "M C_cls P"]
    relative_lift: Float[Tensor, "M C_cls P"]
    overall_single_retained_tokens: Int[Tensor, _LAYER_SHAPE]
    class_single_retained_tokens: Int[Tensor, "M C_cls"]
    overall_zero_retained_tokens: Int[Tensor, _LAYER_SHAPE]
    class_zero_retained_tokens: Int[Tensor, "M C_cls"]
    token_scope: TokenScope
    assignment_scope: AssignmentScope
    denominator: PairDenominator


def summarize_image_expert_usage(
    *,
    trace: LoadedTrace,
    token_scope: TokenScope,
    choice_scope: ChoiceScope,
    assignment_scope: AssignmentScope,
    weighting: Weighting = "count",
) -> ImageExpertUsage:
    """Compute per-image, per-layer expert usage vectors for one counting view.

    Args:
        trace: Validated discrete routing trace on CPU.
        token_scope: Whether to summarize ``cls`` or ``patches`` tokens.
        choice_scope: Whether to include router ``first`` choice or ``all``
            choices.
        assignment_scope: Whether to count ``requested`` or ``executed``
            assignments.
        weighting: Whether to sum assignment counts (``count``) or raw softmax
            gate weights (``gate``).

    Returns:
        ``ImageExpertUsage`` with per-image, per-layer usage vectors and active
        assignment counts.

    Raises:
        ValueError: If the trace has no tokens for the requested scope or any
            view setting is invalid.
    """
    if token_scope not in ("cls", "patches"):
        raise ValueError("token_scope must be 'cls' or 'patches'")
    if choice_scope not in ("first", "all"):
        raise ValueError("choice_scope must be 'first' or 'all'")
    if assignment_scope not in ("requested", "executed"):
        raise ValueError("assignment_scope must be 'requested' or 'executed'")
    if weighting not in ("count", "gate"):
        raise ValueError("weighting must be 'count' or 'gate'")

    assignments, retained, gates = _image_assignments(trace=trace)
    token_slice = slice(0, 1) if token_scope == "cls" else slice(1, None)
    choice_slice = slice(0, 1) if choice_scope == "first" else slice(None)
    selected_ids = assignments[:, :, token_slice, choice_slice]
    selected_retained = retained[:, :, token_slice, choice_slice]
    selected_gates = gates[:, :, token_slice, choice_slice]
    if selected_ids.shape[2] == 0:
        raise ValueError("The trace has no tokens for the requested scope")

    included = (
        torch.ones_like(input=selected_retained)
        if assignment_scope == "requested"
        else selected_retained
    )
    active_counts = included.sum(dim=(2, 3), dtype=torch.int64)
    values = torch.zeros(
        size=(*selected_ids.shape[:2], trace.num_experts), dtype=torch.float32
    )
    weights = (
        selected_gates
        if weighting == "gate"
        else torch.ones_like(input=selected_gates)
    )
    weights = weights * included.to(dtype=torch.float32)
    values.scatter_add_(
        dim=2,
        index=selected_ids.flatten(start_dim=2).to(dtype=torch.int64),
        src=weights.flatten(start_dim=2),
    )
    tokens = 1 if token_scope == "cls" else trace.patches_per_image
    choices = 1 if choice_scope == "first" else trace.top_k
    return ImageExpertUsage(
        values=values,
        active_assignments=active_counts,
        requested_assignments_per_image=tokens * choices,
        tokens_per_image=tokens,
        no_assignment_mask=active_counts == 0,
        token_scope=token_scope,
        choice_scope=choice_scope,
        assignment_scope=assignment_scope,
        weighting=weighting,
    )


def _image_assignments(*, trace: LoadedTrace) -> tuple[Tensor, Tensor, Tensor]:
    """Reshape assignments into image-layer-token-choice axes.

    Args:
        trace: Validated routing trace.

    Returns:
        Expert IDs, retention flags and gates.

    Raises:
        ValueError: If trace row dimensions do not match its declared layout.
    """
    sample_count = trace.sample_count
    expected_rows = sample_count * trace.num_layers * trace.tokens_per_image
    if trace.token_offsets.shape != (expected_rows + 1,):
        raise ValueError(
            "Routing trace token rows do not match its dimensions"
        )
    shape = (
        sample_count,
        trace.num_layers,
        trace.tokens_per_image,
        trace.top_k,
    )
    ids = trace.expert_ids.to(dtype=torch.int64).view(size=shape)
    retained = trace.retained.view(size=shape)
    gates = trace.gate_weights.view(size=shape)
    return ids, retained, gates


def summarize_class_expert_usage(
    *,
    trace: LoadedTrace,
    token_scope: TokenScope,
    choice_scope: ChoiceScope,
    assignment_scope: AssignmentScope,
    denominator: UsageDenominator = "requested_assignments",
    weighting: Weighting = "count",
) -> ClassExpertUsageSummary:
    """Compare true-class expert usage against overall usage in one view.

    Args:
        trace: Validated discrete routing trace on CPU.
        token_scope: Whether to summarize ``cls`` or ``patches`` tokens.
        choice_scope: Whether to include router ``first`` choice or ``all``
            choices.
        assignment_scope: Whether to count ``requested`` or ``executed``
            assignments.
        denominator: Share denominator (``requested_assignments``, ``tokens``,
            or ``executed_assignments``).
        weighting: Whether to sum assignment counts (``count``) or raw softmax
            gate weights (``gate``).

    Returns:
        ``ClassExpertUsageSummary`` with overall and per-class values, shares,
        differences, lifts, drop rates, and zero-assignment counts.

    Raises:
        ValueError: If any view or denominator setting is invalid.
    """
    if denominator not in (
        "requested_assignments",
        "tokens",
        "executed_assignments",
    ):
        raise ValueError("Invalid expert-usage denominator")
    if (
        assignment_scope == "requested"
        and denominator == "executed_assignments"
    ):
        raise ValueError(
            "executed_assignments denominator requires executed scope"
        )
    usage = summarize_image_expert_usage(
        trace=trace,
        token_scope=token_scope,
        choice_scope=choice_scope,
        assignment_scope=assignment_scope,
        weighting=weighting,
    )
    class_mask = torch.nn.functional.one_hot(
        trace.labels.to(dtype=torch.int64), num_classes=trace.num_classes
    ).to(dtype=torch.float32)
    class_image_counts = class_mask.sum(dim=0, dtype=torch.int64)
    class_values = torch.einsum("nc,nme->mce", class_mask, usage.values)
    overall_values = usage.values.sum(dim=0)
    if denominator == "requested_assignments":
        overall_denominator = (
            trace.sample_count * usage.requested_assignments_per_image
        )
        class_denominator = (
            class_image_counts * usage.requested_assignments_per_image
        ).to(dtype=torch.float32)
    elif denominator == "tokens":
        overall_denominator = trace.sample_count * usage.tokens_per_image
        class_denominator = (class_image_counts * usage.tokens_per_image).to(
            dtype=torch.float32
        )
    else:
        overall_denominator = usage.active_assignments.sum(dim=0).to(
            dtype=torch.float32
        )
        class_denominator = torch.einsum(
            "nc,nm->mc", class_mask, usage.active_assignments.to(torch.float32)
        )
    overall_shares = _safe_divide(
        numerator=overall_values,
        denominator=_expand_denominator(
            denominator=overall_denominator, values=overall_values
        ),
    )
    class_shares = _safe_divide(
        numerator=class_values,
        denominator=_expand_denominator(
            denominator=class_denominator, values=class_values
        ),
    )
    share_diff = class_shares - overall_shares.unsqueeze(dim=1)
    relative_lift = _safe_divide(
        numerator=class_shares, denominator=overall_shares.unsqueeze(dim=1)
    )

    requested = usage.requested_assignments_per_image
    if assignment_scope == "requested":
        dropped = torch.zeros_like(input=usage.active_assignments)
    else:
        dropped = requested - usage.active_assignments
    overall_drop_rate = dropped.sum(dim=0).to(torch.float32) / (
        trace.sample_count * requested
    )
    class_dropped = torch.einsum(
        "nc,nm->mc", class_mask, dropped.to(dtype=torch.float32)
    )
    class_drop_rate = _safe_divide(
        numerator=class_dropped,
        denominator=(class_image_counts * requested)
        .to(torch.float32)
        .unsqueeze(dim=0),
    )
    overall_none = usage.no_assignment_mask.sum(dim=0, dtype=torch.int64)
    class_none = torch.einsum(
        "nc,nm->mc", class_mask, usage.no_assignment_mask.to(torch.float32)
    ).to(dtype=torch.int64)
    return ClassExpertUsageSummary(
        class_image_counts=class_image_counts,
        overall_values=overall_values,
        class_values=class_values,
        overall_shares=overall_shares,
        class_shares=class_shares,
        share_diff=share_diff,
        relative_lift=relative_lift,
        overall_no_assignment_images=overall_none,
        class_no_assignment_images=class_none,
        overall_drop_rate=overall_drop_rate,
        class_drop_rate=class_drop_rate,
        token_scope=token_scope,
        choice_scope=choice_scope,
        assignment_scope=assignment_scope,
        denominator=denominator,
        weighting=weighting,
    )


def _expand_denominator(
    *, denominator: Tensor | int, values: Tensor
) -> Tensor:
    """Broadcast a denominator over expert or pair values.

    Returns:
        Denominator tensor expanded to the shape of ``values``.
    """
    tensor = torch.as_tensor(data=denominator, dtype=torch.float32)
    return tensor.unsqueeze(dim=-1).expand_as(other=values)


def _safe_divide(*, numerator: Tensor, denominator: Tensor) -> Tensor:
    """Divide finite numerators while preserving zero-denominator states.

    Returns:
        Quotient with ``NaN`` where the denominator is zero.
    """
    quotient = numerator / torch.where(
        condition=denominator == 0,
        input=torch.ones_like(input=denominator),
        other=denominator,
    )
    return torch.where(
        condition=denominator == 0,
        input=torch.full_like(input=numerator, fill_value=float("nan")),
        other=quotient,
    )


def summarize_patch_ranks(
    *,
    trace: LoadedTrace,
    choice_scope: ChoiceScope,
    assignment_scope: AssignmentScope,
    denominator: UsageDenominator = "requested_assignments",
) -> PatchRankSummary:
    """Compute count-based within-image patch-usage ranks with explicit ties.

    Args:
        trace: Validated discrete routing trace on CPU.
        choice_scope: Whether to count router ``first`` choice or ``all``
            choices across patches.
        assignment_scope: Whether to count ``requested`` or ``executed``
            assignments.
        denominator: Share denominator for per-image and mean rank shares.

    Returns:
        ``PatchRankSummary`` with per-image competition rank states, shares,
        and per-layer class/overall rank counts and mean shares.

    Raises:
        ValueError: If the trace has no patch tokens or any setting is invalid.
    """
    if denominator not in (
        "requested_assignments",
        "tokens",
        "executed_assignments",
    ):
        raise ValueError("Invalid patch-rank denominator")
    if (
        assignment_scope == "requested"
        and denominator == "executed_assignments"
    ):
        raise ValueError(
            "executed_assignments denominator requires executed scope"
        )
    usage = summarize_image_expert_usage(
        trace=trace,
        token_scope="patches",
        choice_scope=choice_scope,
        assignment_scope=assignment_scope,
        weighting="count",
    )
    order = torch.argsort(
        input=usage.values, dim=2, descending=True, stable=True
    )
    sorted_values = torch.gather(input=usage.values, dim=2, index=order)
    ranks = torch.full_like(input=order, fill_value=RANK_NONE)
    for rank in range(trace.num_experts):
        value = sorted_values[:, :, rank]
        equal = usage.values == value.unsqueeze(dim=2)
        nonzero = value != 0
        tie = equal.sum(dim=2) > 1
        tie_state = torch.full_like(
            input=order[:, :, rank], fill_value=RANK_TIE
        )
        selected = torch.where(
            condition=tie, input=tie_state, other=order[:, :, rank]
        )
        ranks[:, :, rank] = torch.where(
            condition=nonzero, input=selected, other=RANK_NONE
        )
    if denominator == "requested_assignments":
        divisor = usage.requested_assignments_per_image
    elif denominator == "tokens":
        divisor = usage.tokens_per_image
    else:
        divisor = usage.active_assignments
    rank_shares = _safe_divide(
        numerator=sorted_values,
        denominator=_expand_denominator(
            denominator=divisor, values=sorted_values
        ),
    )
    states = (
        *(f"expert_{expert}" for expert in range(trace.num_experts)),
        "tie",
        "none",
    )
    overall_counts, overall_mean = _rank_state_statistics(
        ranks=ranks, shares=rank_shares, num_experts=trace.num_experts
    )
    class_counts = torch.zeros(
        size=(
            trace.num_layers,
            trace.num_classes,
            trace.num_experts,
            trace.num_experts + 2,
        ),
        dtype=torch.int64,
    )
    class_mean = torch.full(
        size=class_counts.shape, fill_value=float("nan"), dtype=torch.float32
    )
    for class_id in range(trace.num_classes):
        class_slice = trace.labels == class_id
        counts, means = _rank_state_statistics(
            ranks=ranks[class_slice],
            shares=rank_shares[class_slice],
            num_experts=trace.num_experts,
        )
        class_counts[:, class_id] = counts
        class_mean[:, class_id] = means
    return PatchRankSummary(
        image_ranks=ranks,
        image_rank_shares=rank_shares,
        overall_rank_counts=overall_counts,
        class_rank_counts=class_counts,
        overall_rank_mean_shares=overall_mean,
        class_rank_mean_shares=class_mean,
        state_labels=states,
        choice_scope=choice_scope,
        assignment_scope=assignment_scope,
        denominator=denominator,
    )


def _rank_state_index(*, ranks: Tensor, num_experts: int) -> Tensor:
    """Map expert IDs and sentinel states onto one compact state axis.

    Returns:
        Nonnegative state indices, with tie and none after expert indices.
    """
    tie = torch.full_like(input=ranks, fill_value=num_experts)
    none = torch.full_like(input=ranks, fill_value=num_experts + 1)
    return torch.where(
        condition=ranks == RANK_TIE,
        input=tie,
        other=torch.where(
            condition=ranks == RANK_NONE, input=none, other=ranks
        ),
    )


def _rank_state_statistics(
    *, ranks: Tensor, shares: Tensor, num_experts: int
) -> tuple[Tensor, Tensor]:
    """Aggregate rank states and mean shares at each layer and rank.

    Returns:
        State counts and per-state mean shares.
    """
    if ranks.shape[0] == 0:
        shape = (ranks.shape[1], num_experts, num_experts + 2)
        return torch.zeros(size=shape, dtype=torch.int64), torch.full(
            size=shape, fill_value=float("nan")
        )
    states = _rank_state_index(ranks=ranks, num_experts=num_experts)
    layer_rank_states = states.permute(dims=(1, 2, 0)).flatten(end_dim=1)
    layer_rank_shares = shares.permute(dims=(1, 2, 0)).flatten(end_dim=1)
    counts = torch.zeros(
        size=(layer_rank_states.shape[0], num_experts + 2), dtype=torch.int64
    )
    sums = torch.zeros(
        size=(layer_rank_states.shape[0], num_experts + 2),
        dtype=torch.float32,
    )
    for row, (state, share) in enumerate(
        zip(layer_rank_states, layer_rank_shares, strict=True)
    ):
        counts[row].scatter_add_(
            dim=0,
            index=state,
            src=torch.ones_like(input=state, dtype=torch.int64),
        )
        sums[row].scatter_add_(dim=0, index=state, src=share)
    shape = (ranks.shape[1], num_experts, num_experts + 2)
    return counts.view(size=shape), _safe_divide(
        numerator=sums, denominator=counts.to(dtype=torch.float32)
    ).view(size=shape)


def summarize_ranked_flows(
    *,
    trace: LoadedTrace,
    rank: int,
    choice_scope: ChoiceScope,
    assignment_scope: AssignmentScope,
) -> RankedFlowSummary:
    """Count image-level adjacent-layer transitions at one patch-usage rank.

    Args:
        trace: Validated discrete routing trace on CPU.
        rank: Zero-based patch-usage rank (``0 <= rank < num_experts``).
        choice_scope: Whether to count router ``first`` choice or ``all``
            choices across patches.
        assignment_scope: Whether to count ``requested`` or ``executed``
            assignments.

    Returns:
        ``RankedFlowSummary`` giving each image one vote per adjacent layer
        transition across all ``E + 2`` states.

    Raises:
        ValueError: If ``rank`` is out of range, the trace has fewer than two
            layers, or any setting is invalid.
    """
    if rank < 0 or rank >= trace.num_experts:
        raise ValueError("rank is outside the expert range")
    if trace.num_layers < 2:
        raise ValueError("Ranked flows require at least two routed layers")
    ranks = summarize_patch_ranks(
        trace=trace,
        choice_scope=choice_scope,
        assignment_scope=assignment_scope,
    ).image_ranks[:, :, rank]
    states = _rank_state_index(ranks=ranks, num_experts=trace.num_experts)
    state_count = trace.num_experts + 2
    overall = torch.zeros(
        size=(trace.num_layers - 1, state_count, state_count),
        dtype=torch.int64,
    )
    class_flows = torch.zeros(
        size=(
            trace.num_classes,
            trace.num_layers - 1,
            state_count,
            state_count,
        ),
        dtype=torch.int64,
    )
    for layer in range(trace.num_layers - 1):
        start = states[:, layer]
        end = states[:, layer + 1]
        index = start * state_count + end
        overall[layer].view(size=(-1,)).scatter_add_(
            dim=0,
            index=index,
            src=torch.ones_like(input=index, dtype=torch.int64),
        )
        for class_id in range(trace.num_classes):
            selected = trace.labels == class_id
            class_index = index[selected]
            class_flows[class_id, layer].view(size=(-1,)).scatter_add_(
                dim=0,
                index=class_index,
                src=torch.ones_like(input=class_index, dtype=torch.int64),
            )
    class_counts = torch.bincount(
        input=trace.labels, minlength=trace.num_classes
    )
    state_labels = (
        *(f"expert_{expert}" for expert in range(trace.num_experts)),
        "tie",
        "none",
    )
    return RankedFlowSummary(
        rank=rank,
        state_labels=state_labels,
        overall_transitions=overall,
        class_transitions=class_flows,
        class_image_counts=class_counts,
        choice_scope=choice_scope,
        assignment_scope=assignment_scope,
    )


def summarize_top2_pairs(
    *,
    trace: LoadedTrace,
    token_scope: TokenScope,
    assignment_scope: AssignmentScope,
    denominator: PairDenominator = "tokens",
) -> Top2PairSummary:
    """Count unordered top-2 expert pairs per class versus overall.

    Args:
        trace: Validated discrete top-2 routing trace on CPU.
        token_scope: Whether to summarize ``cls`` or ``patches`` tokens.
        assignment_scope: Whether to count ``requested`` pairs or ``executed``
            pairs where both assignments ran.
        denominator: Share denominator (``tokens`` or ``executed_pairs``).

    Returns:
        ``Top2PairSummary`` with canonical unordered pair counts, shares,
        differences, lifts, and single/zero-retained token counts.

    Raises:
        ValueError: If ``trace.top_k != 2``, a token selects duplicate experts,
            or any view or denominator setting is invalid.
    """
    if trace.top_k != 2:
        raise ValueError("Top-2 pair summaries require top_k=2")
    if token_scope not in ("cls", "patches"):
        raise ValueError("token_scope must be 'cls' or 'patches'")
    if assignment_scope not in ("requested", "executed"):
        raise ValueError("assignment_scope must be 'requested' or 'executed'")
    if denominator not in ("tokens", "executed_pairs"):
        raise ValueError("Invalid top-2 pair denominator")
    if assignment_scope == "requested" and denominator == "executed_pairs":
        raise ValueError(
            "executed_pairs denominator requires executed assignment scope"
        )
    ids, retained, _ = _image_assignments(trace=trace)
    token_slice = slice(0, 1) if token_scope == "cls" else slice(1, None)
    selected = ids[:, :, token_slice]
    keeps = retained[:, :, token_slice]
    if selected.shape[2] == 0:
        raise ValueError("The trace has no tokens for the requested scope")
    if torch.any(input=selected[:, :, :, 0] == selected[:, :, :, 1]).item():
        raise ValueError("Top-2 tokens must select distinct experts")
    pairs = tuple(
        (first, second)
        for first in range(trace.num_experts)
        for second in range(first + 1, trace.num_experts)
    )
    pair_lookup = torch.full(
        size=(trace.num_experts, trace.num_experts),
        fill_value=-1,
        dtype=torch.int64,
    )
    for index, (first, second) in enumerate(pairs):
        pair_lookup[first, second] = index
        pair_lookup[second, first] = index
    low = selected.amin(dim=-1)
    high = selected.amax(dim=-1)
    pair_ids = pair_lookup[low, high]
    retained_count = keeps.sum(dim=-1, dtype=torch.int64)
    counted = torch.ones_like(input=retained_count, dtype=torch.bool)
    if assignment_scope == "executed":
        counted = retained_count == 2
    layer_index = torch.arange(trace.num_layers).view(size=(1, -1, 1))
    layer_index = layer_index.expand_as(other=pair_ids)
    class_index = trace.labels.view(size=(-1, 1, 1)).expand_as(other=pair_ids)
    count_shape = (trace.num_layers, len(pairs))
    overall = torch.zeros(size=count_shape, dtype=torch.int64)
    overall.view(size=(-1,)).scatter_add_(
        dim=0,
        index=(layer_index * len(pairs) + pair_ids)[counted],
        src=torch.ones_like(input=pair_ids[counted], dtype=torch.int64),
    )
    by_class = torch.zeros(
        size=(trace.num_layers, trace.num_classes, len(pairs)),
        dtype=torch.int64,
    )
    by_class.view(size=(-1,)).scatter_add_(
        dim=0,
        index=(
            layer_index * trace.num_classes * len(pairs)
            + class_index * len(pairs)
            + pair_ids
        )[counted],
        src=torch.ones_like(input=pair_ids[counted], dtype=torch.int64),
    )
    retained_singles = retained_count == 1
    retained_zeroes = retained_count == 0
    singles = retained_singles.sum(dim=(0, 2), dtype=torch.int64)
    zeroes = retained_zeroes.sum(dim=(0, 2), dtype=torch.int64)
    executed_pairs = retained_count == 2
    class_singles = torch.zeros(
        size=(trace.num_layers, trace.num_classes), dtype=torch.int64
    )
    class_zeroes = torch.zeros_like(input=class_singles)
    class_executed_pairs = torch.zeros_like(input=class_singles)
    for state, destination in (
        (retained_singles, class_singles),
        (retained_zeroes, class_zeroes),
        (executed_pairs, class_executed_pairs),
    ):
        destination.view(size=(-1,)).scatter_add_(
            dim=0,
            index=(
                layer_index[:, :, 0].transpose(dim0=0, dim1=1)
                * trace.num_classes
                + trace.labels.view(size=(1, -1))
            ).flatten(),
            src=state.sum(dim=2).flatten(),
        )
    executed_pair_counts = executed_pairs.sum(dim=(0, 2), dtype=torch.int64)
    tokens_per_layer = trace.sample_count * selected.shape[2]
    class_tokens = (
        torch.bincount(input=trace.labels, minlength=trace.num_classes)
        * selected.shape[2]
    )
    if denominator == "tokens":
        overall_denominator = tokens_per_layer
        class_denominator = class_tokens
    else:
        overall_denominator = executed_pair_counts
        class_denominator = class_executed_pairs
    overall_shares = _safe_divide(
        numerator=overall.to(dtype=torch.float32),
        denominator=_expand_denominator(
            denominator=overall_denominator,
            values=overall.to(dtype=torch.float32),
        ),
    )
    class_shares = _safe_divide(
        numerator=by_class.to(dtype=torch.float32),
        denominator=class_denominator.to(dtype=torch.float32).unsqueeze(
            dim=-1
        ),
    )
    share_diff = class_shares - overall_shares.unsqueeze(dim=1)
    relative_lift = _safe_divide(
        numerator=class_shares, denominator=overall_shares.unsqueeze(dim=1)
    )
    return Top2PairSummary(
        pairs=pairs,
        class_image_counts=torch.bincount(
            input=trace.labels, minlength=trace.num_classes
        ),
        overall_counts=overall,
        class_counts=by_class,
        overall_shares=overall_shares,
        class_shares=class_shares,
        share_diff=share_diff,
        relative_lift=relative_lift,
        overall_single_retained_tokens=singles,
        class_single_retained_tokens=class_singles,
        overall_zero_retained_tokens=zeroes,
        class_zero_retained_tokens=class_zeroes,
        token_scope=token_scope,
        assignment_scope=assignment_scope,
        denominator=denominator,
    )
