"""Offline Plotly visualizations for verified routing captures."""

from pathlib import Path
from typing import Any

import plotly.graph_objects as go
from plotly.graph_objects import Figure

from moe_experiments.routing.capture import load_verified_capture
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
    summarize_class_expert_usage,
    summarize_patch_ranks,
    summarize_ranked_flows,
    summarize_top2_pairs,
)


def _labels(prefix: str, count: int) -> tuple[str, ...]:
    return tuple(f"{prefix}_{index}" for index in range(count))


def _layer_buttons(*, layer_count: int) -> list[dict[str, Any]]:
    return [
        {
            "label": f"Layer {layer}",
            "method": "update",
            "args": [{"visible": _visible(layer=layer, count=layer_count)}],
        }
        for layer in range(layer_count)
    ]


def _visible(*, layer: int, count: int) -> list[bool]:
    return [index == layer for index in range(count)]


def _view_title(
    *,
    heading: str,
    token_scope: TokenScope | None = None,
    choice_scope: ChoiceScope | None = None,
    assignment_scope: AssignmentScope,
    denominator: str,
    weighting: Weighting | None = None,
) -> str:
    fields = [heading]
    if token_scope is not None:
        fields.append(f"tokens={token_scope}")
    if choice_scope is not None:
        fields.append(f"choices={choice_scope}")
    fields.extend(
        (f"assignments={assignment_scope}", f"denominator={denominator}")
    )
    if weighting is not None:
        fields.append(f"weighting={weighting}")
    return "; ".join(fields)


def build_usage_heatmap(
    *, summary: ClassExpertUsageSummary, layer_indices: tuple[int, ...]
) -> Figure:
    """Build class-by-expert usage-difference heatmaps per layer.

    Args:
        summary: Class-versus-overall usage summary.
        layer_indices: Model block indices matching the summary layer axis.

    Returns:
        Figure with one class-by-expert trace per layer.

    Raises:
        ValueError: If the layer indices do not match the summary.
    """
    if len(layer_indices) != summary.share_diff.shape[0]:
        raise ValueError("layer_indices must match summary layers")
    traces = [
        go.Heatmap(
            x=_labels("expert", summary.share_diff.shape[2]),
            y=_labels("class", summary.share_diff.shape[1]),
            z=summary.share_diff[layer].tolist(),
            visible=layer == 0,
            colorbar={"title": {"text": "Class share - overall share"}},
            customdata=[
                [
                    [
                        summary.class_shares[layer, class_id, expert].item(),
                        summary.overall_shares[layer, expert].item(),
                        summary.class_values[layer, class_id, expert].item(),
                        summary.class_drop_rate[layer, class_id].item(),
                    ]
                    for expert in range(summary.share_diff.shape[2])
                ]
                for class_id in range(summary.share_diff.shape[1])
            ],
            hovertemplate=(
                "class=%{y}<br>expert=%{x}<br>difference=%{z:.4f}"
                "<br>class share=%{customdata[0]:.4f}"
                "<br>overall share=%{customdata[1]:.4f}"
                "<br>value=%{customdata[2]:.4f}"
                "<br>drop rate=%{customdata[3]:.4f}<extra></extra>"
            ),
        )
        for layer in range(len(layer_indices))
    ]
    return go.Figure(data=traces).update_layout(
        title=_view_title(
            heading="Expert usage: true class minus overall",
            token_scope=summary.token_scope,
            choice_scope=summary.choice_scope,
            assignment_scope=summary.assignment_scope,
            denominator=summary.denominator,
            weighting=summary.weighting,
        ),
        xaxis_title="Expert",
        yaxis_title="True class",
        updatemenus=[{"buttons": _layer_buttons(layer_count=len(traces))}],
    )


def _rank_label(rank: int) -> str:
    names = {0: "winner", 1: "runner-up"}
    return names.get(rank, f"rank {rank + 1}")


def _rank_sankey_trace(
    *,
    summary: RankedFlowSummary,
    layer_indices: tuple[int, ...],
    class_id: int,
) -> go.Sankey:
    state_count = len(summary.state_labels)
    layer_count = len(layer_indices)
    labels = [f"class_{class_id}"] + [
        f"Layer {layer}: {state}"
        for layer in layer_indices
        for state in summary.state_labels
    ]
    starts: list[int] = []
    ends: list[int] = []
    values: list[int] = []
    first = summary.class_transitions[class_id, 0].sum(dim=1)
    for state, value in enumerate(first.tolist()):
        if value:
            starts.append(0)
            ends.append(1 + state)
            values.append(value)
    for transition_layer in range(layer_count - 1):
        matrix = summary.class_transitions[class_id, transition_layer]
        base = 1 + transition_layer * state_count
        for start in range(state_count):
            for end in range(state_count):
                value = int(matrix[start, end].item())
                if value:
                    starts.append(base + start)
                    ends.append(base + state_count + end)
                    values.append(value)
    return go.Sankey(
        node={"label": labels},
        link={"source": starts, "target": ends, "value": values},
        valueformat=",d",
        valuesuffix=" images",
    )


def build_ranked_flow_sankey(
    *,
    flows: dict[int, RankedFlowSummary],
    layer_indices: tuple[int, ...],
    class_id: int,
) -> Figure:
    """Build an image-level ranked flow Sankey for one true class.

    Args:
        flows: Ranked transition summaries keyed by patch-usage rank.
        layer_indices: Model block indices matching the transition layers.
        class_id: True class ID to visualize.

    Returns:
        Figure with rank-selectable Sankey traces.

    Raises:
        ValueError: If no ranks exist or the class ID is invalid.
    """
    if not flows:
        raise ValueError("flows must contain at least one rank")
    ordered = sorted(flows)
    traces = [
        _rank_sankey_trace(
            summary=flows[rank], layer_indices=layer_indices, class_id=class_id
        )
        for rank in ordered
    ]
    for index, trace in enumerate(traces):
        trace.visible = index == 0
    first = flows[ordered[0]]
    if class_id >= first.class_image_counts.shape[0] or class_id < 0:
        raise ValueError("class_id is outside the trace class range")
    buttons = [
        {
            "label": _rank_label(rank),
            "method": "update",
            "args": [{"visible": _visible(layer=index, count=len(ordered))}],
        }
        for index, rank in enumerate(ordered)
    ]
    return go.Figure(data=traces).update_layout(
        title=(
            f"Image-level patch usage flow for class {class_id}; "
            f"choices={first.choice_scope}; "
            f"assignments={first.assignment_scope}"
        ),
        updatemenus=[{"buttons": buttons}],
    )


def build_top2_pair_heatmap(
    *, summary: Top2PairSummary, layer_indices: tuple[int, ...]
) -> Figure:
    """Build class-by-pair frequency-difference heatmaps per layer.

    Args:
        summary: Class-versus-overall unordered top-2 pair summary.
        layer_indices: Model block indices matching the summary layer axis.

    Returns:
        Figure with one class-by-pair trace per layer.
    """
    traces = [
        go.Heatmap(
            x=tuple(f"{first}-{second}" for first, second in summary.pairs),
            y=_labels("class", summary.class_counts.shape[1]),
            z=summary.share_diff[layer].tolist(),
            visible=layer == 0,
            customdata=[
                [
                    [
                        summary.class_shares[layer, class_id, pair].item(),
                        summary.overall_shares[layer, pair].item(),
                        summary.class_counts[layer, class_id, pair].item(),
                    ]
                    for pair in range(len(summary.pairs))
                ]
                for class_id in range(summary.class_counts.shape[1])
            ],
            hovertemplate=(
                "class=%{y}<br>pair=%{x}<br>difference=%{z:.4f}"
                "<br>class share=%{customdata[0]:.4f}"
                "<br>overall share=%{customdata[1]:.4f}"
                "<br>count=%{customdata[2]}<extra></extra>"
            ),
        )
        for layer in range(len(layer_indices))
    ]
    return go.Figure(data=traces).update_layout(
        title=_view_title(
            heading="Top-2 pair frequency: true class minus overall",
            token_scope=summary.token_scope,
            assignment_scope=summary.assignment_scope,
            denominator=summary.denominator,
        ),
        xaxis_title="Unordered expert pair",
        yaxis_title="True class",
        updatemenus=[{"buttons": _layer_buttons(layer_count=len(traces))}],
    )


def build_rank_by_expert_heatmap(
    *,
    summary: PatchRankSummary,
    layer_indices: tuple[int, ...],
    class_id: int,
) -> Figure:
    """Build rank-by-state image counts with mean patch-share details.

    Args:
        summary: Per-class patch-usage rank and share summary.
        layer_indices: Model block indices matching the summary layer axis.
        class_id: True class ID to visualize.

    Returns:
        Figure with one rank-by-state trace per layer.
    """
    counts = summary.class_rank_counts[:, class_id]
    shares = summary.class_rank_mean_shares[:, class_id]
    traces = [
        go.Heatmap(
            x=summary.state_labels,
            y=tuple(
                _rank_label(rank)
                for rank in range(summary.overall_rank_counts.shape[1])
            ),
            z=counts[layer].tolist(),
            customdata=shares[layer].tolist(),
            visible=layer == 0,
            hovertemplate=(
                "rank=%{y}<br>state=%{x}<br>image count=%{z}"
                "<br>mean patch share=%{customdata:.4f}<extra></extra>"
            ),
        )
        for layer in range(len(layer_indices))
    ]
    return go.Figure(data=traces).update_layout(
        title=(
            f"Class {class_id} patch-usage ranks "
            "(mean patch share shown on hover); "
            f"choices={summary.choice_scope}; "
            f"assignments={summary.assignment_scope}; "
            f"denominator={summary.denominator}"
        ),
        xaxis_title="Expert / tie / none",
        yaxis_title="Patch-usage rank",
        updatemenus=[{"buttons": _layer_buttons(layer_count=len(traces))}],
    )


def _selected_classes(
    *, classes: int, class_ids: tuple[int, ...] | None
) -> tuple[int, ...]:
    selected = tuple(range(classes)) if class_ids is None else class_ids
    if not selected or any(
        class_id < 0 or class_id >= classes for class_id in selected
    ):
        raise ValueError("class selection is outside the trace class range")
    if len(set(selected)) != len(selected):
        raise ValueError("class selection contains duplicates")
    return selected


def _selected_ranks(
    *, experts: int, ranks: tuple[int, ...] | None
) -> tuple[int, ...]:
    selected = (0,) if ranks is None else ranks
    if not selected or any(rank < 0 or rank >= experts for rank in selected):
        raise ValueError("rank selection is outside the expert range")
    if len(set(selected)) != len(selected):
        raise ValueError("rank selection contains duplicates")
    return selected


def _write_html(*, figure: Figure, path: Path) -> Path:
    figure.write_html(
        file=path,
        include_plotlyjs=True,
        full_html=True,
        div_id=f"routing-{path.stem}",
    )
    return path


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
    """Create offline HTML plots from one verified routing capture.

    Args:
        tracking_directory: Local MLflow tracking directory.
        capture_run_id: Verified FINISHED routing capture run ID.
        output_dir: Directory receiving self-contained HTML plots.
        token_scope: CLS or patch-token usage view.
        choice_scope: First or all router choices.
        assignment_scope: Requested or capacity-retained assignments.
        denominator: Usage share denominator.
        pair_denominator: Top-2 pair share denominator.
        weighting: Count or raw gate weighting for usage only.
        class_ids: Classes included in rank visualizations; defaults to all.
        ranks: Patch-usage ranks included in flow visualizations;
            defaults to 0.

    Returns:
        Written HTML paths in stable order.

    Raises:
        ValueError: If the capture is invalid or a selection is unsupported.
        OSError: If MLflow artifacts or output files cannot be accessed.
    """
    trace = load_verified_capture(
        tracking_directory=tracking_directory, capture_run_id=capture_run_id
    )
    selected_classes = _selected_classes(
        classes=trace.num_classes, class_ids=class_ids
    )
    selected_ranks = _selected_ranks(experts=trace.num_experts, ranks=ranks)
    usage = summarize_class_expert_usage(
        trace=trace,
        token_scope=token_scope,
        choice_scope=choice_scope,
        assignment_scope=assignment_scope,
        denominator=denominator,
        weighting=weighting,
    )
    rank_summary = summarize_patch_ranks(
        trace=trace,
        choice_scope=choice_scope,
        assignment_scope=assignment_scope,
        denominator=denominator,
    )
    flows = {
        rank: summarize_ranked_flows(
            trace=trace,
            rank=rank,
            choice_scope=choice_scope,
            assignment_scope=assignment_scope,
        )
        for rank in selected_ranks
    }
    output_dir.mkdir(parents=True, exist_ok=True)
    paths = [
        _write_html(
            figure=build_usage_heatmap(
                summary=usage, layer_indices=trace.layer_indices
            ),
            path=output_dir / "usage.html",
        )
    ]
    for class_id in selected_classes:
        paths.append(
            _write_html(
                figure=build_ranked_flow_sankey(
                    flows=flows,
                    layer_indices=trace.layer_indices,
                    class_id=class_id,
                ),
                path=output_dir
                / (
                    "rank_flow.html"
                    if len(selected_classes) == 1
                    else f"rank_flow_class_{class_id}.html"
                ),
            )
        )
        paths.append(
            _write_html(
                figure=build_rank_by_expert_heatmap(
                    summary=rank_summary,
                    layer_indices=trace.layer_indices,
                    class_id=class_id,
                ),
                path=output_dir
                / (
                    "rank_by_expert.html"
                    if len(selected_classes) == 1
                    else f"rank_by_expert_class_{class_id}.html"
                ),
            )
        )
    if trace.top_k == 2:
        pairs = summarize_top2_pairs(
            trace=trace,
            token_scope=token_scope,
            assignment_scope=assignment_scope,
            denominator=pair_denominator,
        )
        paths.append(
            _write_html(
                figure=build_top2_pair_heatmap(
                    summary=pairs, layer_indices=trace.layer_indices
                ),
                path=output_dir / "top2_pairs.html",
            )
        )
    return tuple(paths)
