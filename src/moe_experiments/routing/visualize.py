"""Offline Plotly visualizations for verified routing captures."""

import json
import math
from pathlib import Path
from typing import Any

import plotly.graph_objects as go
from plotly.graph_objects import Figure
from plotly.offline import get_plotlyjs
from torch import Tensor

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
    summarize_top2_pairs,
)
from moe_experiments.routing.trace import LoadedTrace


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
            colorscale="Viridis",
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
    first = flows[ordered[0]]
    if class_id >= first.class_image_counts.shape[0] or class_id < 0:
        raise ValueError("class_id is outside the trace class range")
    traces = [
        _rank_sankey_trace(
            summary=flows[rank], layer_indices=layer_indices, class_id=class_id
        )
        for rank in ordered
    ]
    for index, trace in enumerate(traces):
        trace.visible = index == 0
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
            colorscale="Viridis",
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

    Raises:
        ValueError: If class_id is outside the summary's class range.
    """
    if class_id < 0 or class_id >= summary.class_rank_counts.shape[1]:
        raise ValueError("class_id is outside the trace class range")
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
            colorscale="Viridis",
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


def _select_indices(
    *,
    values: tuple[int, ...] | None,
    default: tuple[int, ...],
    limit: int,
    label: str,
) -> tuple[int, ...]:
    selected = default if values is None else values
    if not selected or any(index < 0 or index >= limit for index in selected):
        raise ValueError(f"{label} selection is outside the trace range")
    if len(set(selected)) != len(selected):
        raise ValueError(f"{label} selection contains duplicates")
    return selected


def _view_key(*parts: object) -> str:
    return "|".join(str(part) for part in parts)


type JsonScalar = bool | int | float | None
type JsonValue = JsonScalar | list[JsonValue]


def _tensor_list(tensor: Tensor) -> list[JsonValue]:
    def json_value(value: JsonValue) -> JsonValue:
        if isinstance(value, float) and not math.isfinite(value):
            return None
        if isinstance(value, list):
            return [json_value(value=item) for item in value]
        return value

    values = tensor.tolist()
    if not isinstance(values, list):
        raise ValueError("Expected a non-scalar tensor")
    return [json_value(value=item) for item in values]


def _usage_views(*, trace: LoadedTrace) -> dict[str, dict[str, Any]]:
    token_scopes: tuple[TokenScope, ...] = ("cls", "patches")
    choice_scopes: tuple[ChoiceScope, ...] = (
        ("first", "all") if trace.top_k > 1 else ("all",)
    )
    views: dict[str, dict[str, Any]] = {}
    for token_scope in token_scopes:
        for choice_scope in choice_scopes:
            for assignment_scope in ("requested", "executed"):
                denominators: tuple[UsageDenominator, ...] = (
                    ("requested_assignments", "tokens")
                    if assignment_scope == "requested"
                    else (
                        "requested_assignments",
                        "tokens",
                        "executed_assignments",
                    )
                )
                for denominator in denominators:
                    for weighting in ("count", "gate"):
                        summary = summarize_class_expert_usage(
                            trace=trace,
                            token_scope=token_scope,
                            choice_scope=choice_scope,
                            assignment_scope=assignment_scope,
                            denominator=denominator,
                            weighting=weighting,
                        )
                        key = _view_key(
                            token_scope,
                            choice_scope,
                            assignment_scope,
                            denominator,
                            weighting,
                        )
                        views[key] = {
                            "share_diff": _tensor_list(summary.share_diff),
                            "class_shares": _tensor_list(summary.class_shares),
                            "overall_shares": _tensor_list(
                                summary.overall_shares
                            ),
                            "class_values": _tensor_list(summary.class_values),
                            "class_drop_rate": _tensor_list(
                                summary.class_drop_rate
                            ),
                        }
    return views


def _rank_views(
    *, trace: LoadedTrace, selected_classes: tuple[int, ...]
) -> dict[str, dict[str, Any]]:
    choice_scopes: tuple[ChoiceScope, ...] = (
        ("first", "all") if trace.top_k > 1 else ("all",)
    )
    views: dict[str, dict[str, Any]] = {}
    for choice_scope in choice_scopes:
        for assignment_scope in ("requested", "executed"):
            denominators: tuple[UsageDenominator, ...] = (
                ("requested_assignments", "tokens")
                if assignment_scope == "requested"
                else (
                    "requested_assignments",
                    "tokens",
                    "executed_assignments",
                )
            )
            for denominator in denominators:
                summary = summarize_patch_ranks(
                    trace=trace,
                    choice_scope=choice_scope,
                    assignment_scope=assignment_scope,
                    denominator=denominator,
                )
                views[
                    _view_key(choice_scope, assignment_scope, denominator)
                ] = {
                    "counts": _tensor_list(
                        summary.class_rank_counts[:, selected_classes]
                    ),
                    "mean_shares": _tensor_list(
                        summary.class_rank_mean_shares[:, selected_classes]
                    ),
                    "state_labels": summary.state_labels,
                }
    return views


def _flow_views(
    *, trace: LoadedTrace, selected_classes: tuple[int, ...]
) -> dict[str, dict[str, Any]]:
    choice_scopes: tuple[ChoiceScope, ...] = (
        ("first", "all") if trace.top_k > 1 else ("all",)
    )
    views: dict[str, dict[str, Any]] = {}
    for choice_scope in choice_scopes:
        for assignment_scope in ("requested", "executed"):
            rank_summary = summarize_patch_ranks(
                trace=trace,
                choice_scope=choice_scope,
                assignment_scope=assignment_scope,
            )
            state_labels = rank_summary.state_labels
            for rank in range(trace.num_experts):
                links: list[list[list[int]]] = []
                for class_id in selected_classes:
                    selected = trace.labels == class_id
                    class_links: list[list[int]] = []
                    for transition_layer in range(trace.num_layers - 1):
                        starts = rank_summary.image_ranks[
                            selected, transition_layer, rank
                        ]
                        ends = rank_summary.image_ranks[
                            selected, transition_layer + 1, rank
                        ]
                        starts = starts.where(
                            starts != -1, trace.num_experts
                        ).where(starts != -2, trace.num_experts + 1)
                        ends = ends.where(ends != -1, trace.num_experts).where(
                            ends != -2, trace.num_experts + 1
                        )
                        matrix: dict[tuple[int, int], int] = {}
                        for start, end in zip(starts, ends, strict=True):
                            pair = (int(start.item()), int(end.item()))
                            matrix[pair] = matrix.get(pair, 0) + 1
                        class_links.extend(
                            [
                                transition_layer,
                                start_state,
                                end_state,
                                value,
                            ]
                            for (
                                start_state,
                                end_state,
                            ), value in sorted(matrix.items())
                        )
                    links.append(class_links)
                views[_view_key(rank, choice_scope, assignment_scope)] = {
                    "links": links,
                    "state_labels": state_labels,
                }
    return views


def _pair_views(*, trace: LoadedTrace) -> dict[str, dict[str, Any]]:
    if trace.top_k != 2:
        return {}
    views: dict[str, dict[str, Any]] = {}
    pairs: tuple[tuple[int, int], ...] | None = None
    for token_scope in ("cls", "patches"):
        for assignment_scope in ("requested", "executed"):
            denominators: tuple[PairDenominator, ...] = (
                ("tokens",)
                if assignment_scope == "requested"
                else ("tokens", "executed_pairs")
            )
            for denominator in denominators:
                summary = summarize_top2_pairs(
                    trace=trace,
                    token_scope=token_scope,
                    assignment_scope=assignment_scope,
                    denominator=denominator,
                )
                pairs = summary.pairs
                views[
                    _view_key(token_scope, assignment_scope, denominator)
                ] = {
                    "share_diff": _tensor_list(summary.share_diff),
                    "class_shares": _tensor_list(summary.class_shares),
                    "overall_shares": _tensor_list(summary.overall_shares),
                    "class_counts": _tensor_list(summary.class_counts),
                }
    return {key: {"pairs": pairs, **value} for key, value in views.items()}


def _dashboard_payload(
    *, trace: LoadedTrace, selected_classes: tuple[int, ...]
) -> str:
    views: dict[str, Any] = {
        "usage": _usage_views(trace=trace),
        "ranks": _rank_views(trace=trace, selected_classes=selected_classes),
        "flows": _flow_views(trace=trace, selected_classes=selected_classes),
    }
    if trace.top_k == 2:
        views["top2_pairs"] = _pair_views(trace=trace)
    payload = {
        "top_k": trace.top_k,
        "num_experts": trace.num_experts,
        "num_classes": trace.num_classes,
        "layer_indices": trace.layer_indices,
        "class_ids": selected_classes,
        "views": views,
    }
    return json.dumps(payload, allow_nan=False, separators=(",", ":")).replace(
        "<", "\\u003c"
    )


def _dashboard_html(
    *, payload: str, trace: LoadedTrace, selected_classes: tuple[int, ...]
) -> str:
    class_options = "\n".join(
        f'<option value="{class_id}">class_{class_id}</option>'
        for class_id in selected_classes
    )
    layer_options = "\n".join(
        f'<option value="{index}">Layer {layer}</option>'
        for index, layer in enumerate(trace.layer_indices)
    )
    rank_options = "\n".join(
        f'<option value="{rank}">{_rank_label(rank=rank)}</option>'
        for rank in range(trace.num_experts)
    )
    choice_control = (
        ""
        if trace.top_k == 1
        else """
      <div id="choice-scope-control" class="control">
        <label for="choice-scope-select">Router choices</label>
        <select id="choice-scope-select">
          <option value="all">All choices</option>
          <option value="first">First choice only</option>
        </select>
        <p id="choice-scope-help" class="control-help">Chooses the first
        requested router choice or all requested choices.</p>
      </div>"""
    )
    pair_control = (
        ""
        if trace.top_k != 2
        else """
      <div id="pair-denominator-control" class="control">
        <label for="pair-denominator-select">Pair denominator</label>
        <select id="pair-denominator-select">
          <option value="tokens">Tokens</option>
          <option value="executed_pairs">Executed pairs</option>
        </select>
        <p id="pair-denominator-help" class="control-help">Sets the base for
        same-token pair shares; executed pairs require both choices to run.</p>
      </div>"""
    )
    pair_panel = (
        ""
        if trace.top_k != 2
        else """
      <section id="top2-pairs-panel">
        <h2>Top-2 expert pairs</h2>
        <p class="description">Compares unordered same-token expert pairs for
        each true class with their overall frequency. Executed pairs require
        both choices to survive capacity limits.</p>
        <div id="top2-pairs" class="plot"></div>
      </section>"""
    )
    return f"""<!doctype html>
<html lang="en">
<head>
  <meta charset="utf-8">
  <meta name="viewport" content="width=device-width, initial-scale=1">
  <title>Routing dashboard</title>
  <script src="plotly.min.js"></script>
  <style>
    :root {{ color-scheme: light; }}
    body {{ font-family: system-ui, sans-serif; margin: 0; color: #17202a;
      background: #f5f7fa; }}
    .dashboard {{ display: grid; grid-template-columns: minmax(220px, 280px)
      minmax(0, 1fr); gap: 1.5rem; max-width: 1600px; margin: 0 auto;
      padding: 1.5rem; }}
    .dashboard-controls {{ position: sticky; top: 1.5rem; align-self: start;
      max-height: calc(100vh - 3rem); overflow-y: auto; padding: 1rem;
      border: 1px solid #d7dee8; border-radius: 0.6rem; background: #fff; }}
    .dashboard-controls label {{ display: block; margin-top: 0.8rem;
      font-weight: 600; }}
    .dashboard-controls select {{ width: 100%; margin-top: 0.35rem; }}
    .control-help {{ margin: 0.3rem 0 0; color: #4b5563; font-size: 0.82rem;
      line-height: 1.3; }}
    main {{ min-width: 0; }}
    h1 {{ margin-top: 0; }}
    section {{ margin-bottom: 1.5rem; padding: 1rem;
      border: 1px solid #d7dee8; border-radius: 0.6rem; background: #fff; }}
    section h2 {{ margin: 0 0 0.35rem; }}
    .description {{ margin: 0 0 1rem; max-width: 78ch; color: #4b5563; }}
    .plot {{ min-height: 420px; }}
    @media (max-width: 760px) {{ .dashboard {{ grid-template-columns: 1fr;
      padding: 0.75rem; }} .dashboard-controls {{ position: static;
      max-height: none; }} }}
  </style>
</head>
<body>
  <div class="dashboard">
    <aside class="dashboard-controls">
      <h2>Controls</h2>
      <div id="class-control" class="control">
        <label for="class-select">True class</label>
        <select id="class-select">{class_options}</select>
        <p class="control-help">Selects the class for image-level rank and flow
        panels. Clicking a usage row selects the same class.</p>
      </div>
      <div id="layer-control" class="control">
        <label for="layer-select">Layer</label>
        <select id="layer-select">{layer_options}</select>
        <p class="control-help">Selects one routed block for usage, pairs
        and rank-state heatmaps.</p>
      </div>
      <div id="rank-control" class="control">
        <label for="rank-select">Flow rank</label>
        <select id="rank-select">{rank_options}</select>
        <p class="control-help">Selects the within-image patch-usage rank
        followed between adjacent layers; winner is rank 0.</p>
      </div>
      <div id="token-scope-control" class="control">
        <label for="token-scope-select">Token scope</label>
        <select id="token-scope-select">
          <option value="patches">Patch tokens</option>
          <option value="cls">CLS token</option>
        </select>
        <p id="token-scope-help" class="control-help">Restricts usage to
        the CLS token or to patch tokens.</p>
      </div>
{choice_control}
      <div id="assignment-scope-control" class="control">
        <label for="assignment-scope-select">Assignment scope</label>
        <select id="assignment-scope-select">
          <option value="requested">Requested assignments</option>
          <option value="executed">Capacity-retained assignments</option>
        </select>
        <p id="assignment-scope-help" class="control-help">Counts requested
        routes or only assignments retained by capacity limits.</p>
      </div>
      <div id="denominator-control" class="control">
        <label for="denominator-select">Usage denominator</label>
        <select id="denominator-select">
          <option value="requested_assignments">Requested assignments</option>
          <option value="tokens">Tokens</option>
          <option value="executed_assignments">Executed assignments</option>
        </select>
        <p id="denominator-help" class="control-help">Sets the base for expert
        shares; executed-only denominators require executed assignments.</p>
      </div>
{pair_control}
      <div id="weighting-control" class="control">
        <label for="weighting-select">Usage weighting</label>
        <select id="weighting-select">
          <option value="count">Count</option>
          <option value="gate">Raw gate probability</option>
        </select>
        <p id="weighting-help" class="control-help">Weights each included route
        as one or by its raw gate probability.</p>
      </div>
    </aside>
    <main>
      <h1>Routing dashboard</h1>
      <section id="usage-panel">
        <h2>Expert usage</h2>
        <p class="description">Compares each true class's expert usage share
        with the overall share in the selected layer. Positive values mean
        higher-than-average use; click a class row to inspect that class.</p>
        <div id="usage" class="plot"></div>
      </section>
{pair_panel}
      <section id="rank-flow-panel">
        <h2>Image-level ranked flow</h2>
        <p class="description">Follows the same images through adjacent layers
        at the selected within-image patch-usage rank. Ribbon widths count
        images; tie and none remain explicit states.</p>
        <div id="rank-flow" class="plot"></div>
      </section>
      <section id="rank-by-expert-panel">
        <h2>Rank by expert state</h2>
        <p class="description">Counts images of the selected class by
        patch-usage rank and expert state in the selected layer. Hover a cell
        for its mean patch share.</p>
        <div id="rank-by-expert" class="plot"></div>
      </section>
    </main>
  </div>
  <script id="routing-data" type="application/json">{payload}</script>
  <script>
    const data = JSON.parse(
      document.getElementById("routing-data").textContent,
    );
    const byId = id => document.getElementById(id);
    const classSelect = byId("class-select");
    const layerSelect = byId("layer-select");
    const rankSelect = byId("rank-select");
    const tokenSelect = byId("token-scope-select");
    const choiceSelect = byId("choice-scope-select");
    const assignmentSelect = byId("assignment-scope-select");
    const denominatorSelect = byId("denominator-select");
    const pairDenominatorSelect = byId("pair-denominator-select");
    const weightingSelect = byId("weighting-select");
    const viridis = [[0, "#440154"], [0.111111, "#482878"],
      [0.222222, "#3e4989"], [0.333333, "#31688e"],
      [0.444444, "#26828e"], [0.555556, "#1f9e89"],
      [0.666667, "#35b779"], [0.777778, "#6ece58"],
      [0.888889, "#b5de2b"], [1, "#fde725"]];
    const choices = () => choiceSelect ? choiceSelect.value : "all";
    const key = (...parts) => parts.join("|");
    const classIndex = () => data.class_ids.indexOf(Number(classSelect.value));
    const layer = () => Number(layerSelect.value);
    const expertLabels = data.num_experts === undefined ? [] :
      Array.from({{length: data.num_experts}}, (_, i) => `expert_${{i}}`);
    const classLabels = Array.from({{length: data.num_classes}},
      (_, id) => `class_${{id}}`);

    function selectOption(select, value) {{
      if (!select) return;
      const found = [...select.options].some(
        option => option.value === value);
      if (found) {{
        select.value = value;
      }}
    }}

    function currentHelp(select, descriptions) {{
      const help = byId(`${{select.id.replace("-select", "-help")}}`);
      if (help) help.textContent = descriptions[select.value];
    }}

    function commonHeatmap(layoutTitle, values, x, y, customdata,
                           hovertemplate, ztitle) {{
      return {{
        data: [{{
          type: "heatmap", x, y, z: values, customdata,
          colorscale: viridis,
          colorbar: {{title: {{text: ztitle}}}}, hovertemplate,
        }}],
        layout: {{title: {{text: layoutTitle}}, xaxis: {{title: {{text: x[0]
          && typeof x[0] === "string" && x[0].startsWith("expert_")
          ? "Expert" : "Unordered expert pair"}}}}, yaxis: {{title: {{
          text: "True class"}}}}}},
      }};
    }}

    function renderUsage() {{
      const usageKey = key(tokenSelect.value, choices(),
        assignmentSelect.value, denominatorSelect.value,
        weightingSelect.value);
      const view = data.views.usage[usageKey];
      const selectedLayer = layer();
      const customdata = view.class_values[selectedLayer].map(
        (row, classRow) => row.map((value, expert) => [
          view.class_shares[selectedLayer][classRow][expert],
          view.overall_shares[selectedLayer][expert], value,
          view.class_drop_rate[selectedLayer][classRow],
        ]),
      );
      const figure = commonHeatmap(
        `Expert usage: true class minus overall; ` +
        `tokens=${{tokenSelect.value}}; ` +
        `choices=${{choices()}}; assignments=${{assignmentSelect.value}}; ` +
        `denominator=${{denominatorSelect.value}}; ` +
        `weighting=${{weightingSelect.value}}`,
        view.share_diff[selectedLayer], expertLabels, classLabels,
        customdata, "class=%{{y}}<br>expert=%{{x}}<br>difference=%{{z:.4f}}" +
        "<br>class share=%{{customdata[0]:.4f}}" +
        "<br>overall share=%{{customdata[1]:.4f}}" +
        "<br>value=%{{customdata[2]:.4f}}<br>drop rate=" +
        "%{{customdata[3]:.4f}}<extra></extra>", "Class share - overall share",
      );
      Plotly.react("usage", figure.data, figure.layout);
    }}

    function renderPairs() {{
      if (!pairDenominatorSelect) return;
      const pairKey = key(tokenSelect.value, assignmentSelect.value,
        pairDenominatorSelect.value);
      const view = data.views.top2_pairs[pairKey];
      const selectedLayer = layer();
      const customdata = view.class_counts[selectedLayer].map(
        (row, classRow) => row.map((count, pair) => [
          view.class_shares[selectedLayer][classRow][pair],
          view.overall_shares[selectedLayer][pair], count,
        ]),
      );
      const pairLabels = view.pairs.map(pair => pair.join("-"));
      const figure = commonHeatmap(
        `Top-2 pair frequency: true class minus overall; ` +
        `tokens=${{tokenSelect.value}}; ` +
        `assignments=${{assignmentSelect.value}}; ` +
        `denominator=${{pairDenominatorSelect.value}}`,
        view.share_diff[selectedLayer], pairLabels, classLabels,
        customdata,
        "class=%{{y}}<br>pair=%{{x}}<br>difference=%{{z:.4f}}" +
        "<br>class share=%{{customdata[0]:.4f}}" +
        "<br>overall share=%{{customdata[1]:.4f}}" +
        "<br>count=%{{customdata[2]}}<extra></extra>",
        "Class share - overall share",
      );
      Plotly.react("top2-pairs", figure.data, figure.layout);
    }}

    function renderRanks() {{
      const rankKey = key(choices(), assignmentSelect.value,
        denominatorSelect.value);
      const view = data.views.ranks[rankKey];
      const selectedLayer = layer();
      const selectedClass = classIndex();
      const figure = {{
        data: [{{
          type: "heatmap", x: view.state_labels,
          y: Array.from({{length: data.num_experts}}, (_, rank) =>
            rank === 0 ? "winner" : rank === 1 ? "runner-up" :
              `rank ${{rank + 1}}`),
          z: view.counts[selectedLayer][selectedClass],
          customdata: view.mean_shares[selectedLayer][selectedClass],
          colorscale: viridis,
          hovertemplate: "rank=%{{y}}<br>state=%{{x}}<br>image count=%{{z}}" +
            "<br>mean patch share=%{{customdata:.4f}}<extra></extra>",
        }}],
        layout: {{
          title: {{text: `Class ${{classSelect.value}} patch-usage ranks ` +
            `(mean patch share shown on hover); choices=${{choices()}}; ` +
            `assignments=${{assignmentSelect.value}}; ` +
            `denominator=${{denominatorSelect.value}}`}},
          xaxis: {{title: {{text: "Expert / tie / none"}}}},
          yaxis: {{title: {{text: "Patch-usage rank"}}}},
        }},
      }};
      Plotly.react("rank-by-expert", figure.data, figure.layout);
    }}

    function renderFlow() {{
      const flowKey = key(rankSelect.value, choices(), assignmentSelect.value);
      const view = data.views.flows[flowKey];
      const labels = [`class_${{classSelect.value}}`,
        ...data.layer_indices.flatMap(
        layerIndex => view.state_labels.map(
          state => `Layer ${{layerIndex}}: ${{state}}`),
      )];
      const stateCount = view.state_labels.length;
      const starts = [];
      const ends = [];
      const values = [];
      const links = view.links[classIndex()];
      const baseEnd = (transitionLayer, state) =>
        1 + transitionLayer * stateCount + state;
      const firstCounts = new Map();
      for (const [transitionLayer, start, end, value] of links) {{
        if (transitionLayer !== 0) continue;
        firstCounts.set(start, (firstCounts.get(start) || 0) + value);
      }}
      for (const [state, value] of firstCounts) {{
        ends.push(baseEnd(0, state)); values.push(value);
      }}
      starts.push(...[...firstCounts].map(() => 0));
      for (const [transitionLayer, start, end, value] of links) {{
        if (transitionLayer >= data.layer_indices.length - 1) continue;
        starts.push(baseEnd(transitionLayer, start));
        ends.push(baseEnd(transitionLayer + 1, end));
        values.push(value);
      }}
      const figure = {{
        data: [{{type: "sankey", node: {{label: labels}}, link: {{
          source: starts, target: ends, value: values,
        }}, valueformat: ",d", valuesuffix: " images"}}],
        layout: {{title: {{text: `Image-level patch usage flow for class ` +
          `${{classSelect.value}}; choices=${{choices()}}; ` +
          `assignments=${{assignmentSelect.value}}`}}}},
      }};
      Plotly.react("rank-flow", figure.data, figure.layout);
    }}

    function reconcileOptions() {{
      const executed = assignmentSelect.value === "executed";
      denominatorSelect.querySelector(
        '[value="executed_assignments"]').disabled =
        !executed;
      if (!executed && denominatorSelect.value === "executed_assignments") {{
        selectOption(denominatorSelect, "requested_assignments");
      }}
      if (pairDenominatorSelect) {{
        pairDenominatorSelect.querySelector(
          '[value="executed_pairs"]').disabled =
          !executed;
        if (!executed && pairDenominatorSelect.value === "executed_pairs") {{
          selectOption(pairDenominatorSelect, "tokens");
        }}
      }}
    }}

    function renderAll() {{
      reconcileOptions();
      currentHelp(tokenSelect, {{
        patches: "Patch tokens only, excluding the CLS token.",
        cls: "The single CLS token in each routed layer.",
      }});
      if (choiceSelect) currentHelp(choiceSelect, {{
        all: "Every requested router choice is included.",
        first: "Only router choice 0; secondary choices are not promoted.",
      }});
      currentHelp(assignmentSelect, {{
        requested: "Every requested route, including capacity drops.",
        executed: "Only capacity-retained assignments that actually ran.",
      }});
      currentHelp(denominatorSelect, {{
        requested_assignments: "Share of all requested assignment slots.",
        tokens: "Share per token; with top-k routes, totals can exceed one.",
        executed_assignments: "Conditional share among assignments that ran.",
      }});
      if (pairDenominatorSelect) currentHelp(pairDenominatorSelect, {{
        tokens: "Share of all token-level requested pairs, retaining drops.",
        executed_pairs:
          "Conditional share among pairs where both choices ran.",
      }});
      currentHelp(weightingSelect, {{
        count: "Each included assignment contributes one.",
        gate: "Each assignment contributes its raw gate probability.",
      }});
      renderUsage(); renderPairs(); renderRanks(); renderFlow();
    }}

    [classSelect, layerSelect, rankSelect, tokenSelect, choiceSelect,
      assignmentSelect, denominatorSelect, pairDenominatorSelect,
      weightingSelect].filter(Boolean).forEach(select =>
        select.addEventListener("change", renderAll));
    renderAll();
    byId("usage").on("plotly_click", event => {{
      const point = event.points[0];
      const label = Array.isArray(point.y) ? point.y[0] : point.y;
      const match = /^class_([0-9]+)$/.exec(label);
      if (match && data.class_ids.includes(Number(match[1]))) {{
        selectOption(classSelect, match[1]); renderAll();
      }}
    }});
  </script>
</body>
</html>
"""


def analyze_routing(
    *,
    tracking_directory: Path,
    capture_run_id: str,
    output_dir: Path,
    class_ids: tuple[int, ...] | None = None,
) -> Path:
    """Create one offline dashboard from a verified routing capture.

    Args:
        tracking_directory: Local MLflow tracking directory.
        capture_run_id: Verified FINISHED routing capture run ID.
        output_dir: Directory receiving the dashboard and shared Plotly bundle.
        class_ids: Classes included in rank visualizations; defaults to all.

    Returns:
        Path to the generated dashboard.html file.

    Raises:
        ValueError: If the capture is invalid or a selection is unsupported.
        OSError: If MLflow artifacts or output files cannot be accessed.
    """
    trace = load_verified_capture(
        tracking_directory=tracking_directory, capture_run_id=capture_run_id
    )
    selected_classes = _select_indices(
        values=class_ids,
        default=tuple(range(trace.num_classes)),
        limit=trace.num_classes,
        label="class",
    )
    payload = _dashboard_payload(
        trace=trace, selected_classes=selected_classes
    )
    dashboard_html = _dashboard_html(
        payload=payload, trace=trace, selected_classes=selected_classes
    )

    output_dir.mkdir(parents=True, exist_ok=True)
    dashboard_path = output_dir / "dashboard.html"
    dashboard_path.write_text(data=dashboard_html, encoding="utf-8")
    (output_dir / "plotly.min.js").write_text(
        data=get_plotlyjs(), encoding="utf-8"
    )
    return dashboard_path
