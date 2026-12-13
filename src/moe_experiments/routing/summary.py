"""Offline class-conditioned summaries for discrete top-k routing traces."""

from dataclasses import dataclass
from typing import Literal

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
    raise NotImplementedError("S13.3 interface scaffold")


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
    raise NotImplementedError("S13.3 interface scaffold")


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
    raise NotImplementedError("S13.3 interface scaffold")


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
    raise NotImplementedError("S13.3 interface scaffold")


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
    raise NotImplementedError("S13.3 interface scaffold")
