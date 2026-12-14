"""Offline Plotly visualizations for verified routing captures."""

from pathlib import Path

from plotly.graph_objects import Figure

from moe_experiments.routing.summary import (
    AssignmentScope,
    ChoiceScope,
    ClassExpertUsageSummary,
    PairDenominator,
    PatchRankSummary,
    RankedFlowSummary,
    TokenScope,
    Top2PairSummary,
    UsageDenominator,
    Weighting,
)


def build_usage_heatmap(
    *, summary: ClassExpertUsageSummary, layer_indices: tuple[int, ...]
) -> Figure:
    """Build class-by-expert usage-difference heatmaps per layer."""
    raise NotImplementedError


def build_ranked_flow_sankey(
    *,
    flows: dict[int, RankedFlowSummary],
    layer_indices: tuple[int, ...],
    class_id: int,
) -> Figure:
    """Build an image-level ranked flow Sankey for one true class."""
    raise NotImplementedError


def build_top2_pair_heatmap(
    *, summary: Top2PairSummary, layer_indices: tuple[int, ...]
) -> Figure:
    """Build class-by-pair frequency-difference heatmaps per layer."""
    raise NotImplementedError


def build_rank_by_expert_heatmap(
    *,
    summary: PatchRankSummary,
    layer_indices: tuple[int, ...],
    class_id: int,
) -> Figure:
    """Build rank-by-state image counts with mean patch-share details."""
    raise NotImplementedError


def analyze_routing(
    *,
    tracking_directory: Path,
    capture_run_id: str,
    output_dir: Path,
    token_scope: TokenScope = "patches",
    choice_scope: ChoiceScope = "all",
    assignment_scope: AssignmentScope = "requested",
    denominator: UsageDenominator = "requested_assignments",
    pair_denominator: PairDenominator = "tokens",
    weighting: Weighting = "count",
    class_ids: tuple[int, ...] | None = None,
    ranks: tuple[int, ...] | None = None,
) -> tuple[Path, ...]:
    """Create offline HTML plots from one verified routing capture."""
    raise NotImplementedError
