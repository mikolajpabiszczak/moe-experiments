"""Offline Plotly visualizations for verified routing captures."""

import json
from pathlib import Path
from typing import Any

import plotly.graph_objects as go
import plotly.io as pio
from plotly.graph_objects import Figure
from plotly.offline import get_plotlyjs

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


def _dashboard_payload(
    *,
    usage: Figure,
    flows: list[dict[str, Any]],
    pairs: Figure | None,
) -> str:
    payload: dict[str, Any] = {
        "usage": json.loads(pio.to_json(fig=usage)),
        "classes": [
            {
                "class_id": item["class_id"],
                "rank_flow": json.loads(pio.to_json(fig=item["rank_flow"])),
                "rank_by_expert": json.loads(
                    pio.to_json(fig=item["rank_by_expert"])
                ),
            }
            for item in flows
        ],
    }
    if pairs is not None:
        payload["top2_pairs"] = json.loads(pio.to_json(fig=pairs))
    return json.dumps(payload, separators=(",", ":")).replace("<", "\\u003c")


def _dashboard_html(
    *,
    payload: str,
    class_ids: tuple[int, ...],
    layer_indices: tuple[int, ...],
    ranks: tuple[int, ...],
    include_pairs: bool,
) -> str:
    class_options = "\n".join(
        f'<option value="{class_id}">class_{class_id}</option>'
        for class_id in class_ids
    )
    layer_options = "\n".join(
        f'<option value="{index}">Layer {layer}</option>'
        for index, layer in enumerate(layer_indices)
    )
    rank_options = "\n".join(
        f'<option value="{rank}">{_rank_label(rank=rank)}</option>'
        for rank in ranks
    )
    pair_panel = (
        ""
        if not include_pairs
        else """
    <section>
      <h2>Top-2 expert pairs</h2>
      <p class="description">Compares unordered same-token expert pairs
      for each true class with their overall frequency. In executed views,
      both choices must survive capacity limits.</p>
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
    body {{
      font-family: system-ui, sans-serif;
      margin: 0;
      color: #17202a;
      background: #f5f7fa;
    }}
    .dashboard {{
      display: grid;
      grid-template-columns: minmax(180px, 240px) minmax(0, 1fr);
      gap: 1.5rem;
      max-width: 1600px;
      margin: 0 auto;
      padding: 1.5rem;
    }}
    .dashboard-controls {{
      position: sticky;
      top: 1.5rem;
      align-self: start;
      padding: 1rem;
      border: 1px solid #d7dee8;
      border-radius: 0.6rem;
      background: #fff;
    }}
    .dashboard-controls label {{
      display: block;
      margin-top: 1rem;
      font-weight: 600;
    }}
    .dashboard-controls select {{ width: 100%; margin-top: 0.35rem; }}
    main {{ min-width: 0; }}
    h1 {{ margin-top: 0; }}
    section {{
      margin-bottom: 1.5rem;
      padding: 1rem;
      border: 1px solid #d7dee8;
      border-radius: 0.6rem;
      background: #fff;
    }}
    section h2 {{ margin: 0 0 0.35rem; }}
    .description {{ margin: 0 0 1rem; max-width: 78ch; color: #4b5563; }}
    .plot {{ min-height: 420px; }}
    @media (max-width: 760px) {{
      .dashboard {{ grid-template-columns: 1fr; padding: 0.75rem; }}
      .dashboard-controls {{ position: static; }}
    }}
  </style>
</head>
<body>
  <div class="dashboard">
    <aside class="dashboard-controls">
      <h2>Controls</h2>
      <label for="class-select">True class</label>
      <select id="class-select">{class_options}</select>
      <label for="layer-select">Layer</label>
      <select id="layer-select">{layer_options}</select>
      <label for="rank-select">Flow rank</label>
      <select id="rank-select">{rank_options}</select>
    </aside>
    <main>
      <h1>Routing dashboard</h1>
      <section>
        <h2>Expert usage</h2>
        <p class="description">Compares each true class's expert usage share
        with the overall share in the selected layer. Positive values mean
        higher-than-average use; click a class row to inspect that class.</p>
        <div id="usage" class="plot"></div>
      </section>
{pair_panel}
      <section>
        <h2>Image-level ranked flow</h2>
        <p class="description">Follows the same images through adjacent layers
        at the selected within-image patch-usage rank. Ribbon widths count
        images; tie and none remain explicit states.</p>
        <div id="rank-flow" class="plot"></div>
      </section>
      <section>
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
    const dataElement = document.getElementById("routing-data");
    const data = JSON.parse(dataElement.textContent);
    const classSelect = document.getElementById("class-select");
    const layerSelect = document.getElementById("layer-select");
    const rankSelect = document.getElementById("rank-select");
    const classes = new Map(
      data.classes.map(item => [String(item.class_id), item]),
    );

    function dashboardFigure(figure) {{
      const copy = JSON.parse(JSON.stringify(figure));
      delete copy.layout.updatemenus;
      return copy;
    }}

    function selectTrace(figure, index) {{
      const dashboard = dashboardFigure(figure);
      dashboard.data.forEach((trace, traceIndex) => {{
        trace.visible = traceIndex === index;
      }});
      return dashboard;
    }}

    function render(elementId, figure) {{
      Plotly.react(elementId, figure.data, figure.layout);
    }}

    function selectClass(classId) {{
      const figures = classes.get(String(classId));
      if (!figures) return;
      classSelect.value = String(classId);
      render("rank-flow", selectTrace(
        figures.rank_flow,
        rankSelect.selectedIndex,
      ));
      render("rank-by-expert", selectTrace(
        figures.rank_by_expert,
        layerSelect.selectedIndex,
      ));
    }}

    function selectLayer() {{
      render("usage", selectTrace(data.usage, layerSelect.selectedIndex));
      if (data.top2_pairs) {{
        render(
          "top2-pairs",
          selectTrace(data.top2_pairs, layerSelect.selectedIndex),
        );
      }}
      selectClass(classSelect.value);
    }}

    classSelect.addEventListener(
      "change",
      () => selectClass(classSelect.value),
    );
    layerSelect.addEventListener("change", selectLayer);
    rankSelect.addEventListener(
      "change",
      () => selectClass(classSelect.value),
    );
    selectLayer();
    document.getElementById("usage").on("plotly_click", event => {{
      const point = event.points[0];
      const label = Array.isArray(point.y) ? point.y[0] : point.y;
      const match = /^class_([0-9]+)$/.exec(label);
      if (match && classes.has(match[1])) selectClass(match[1]);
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
    token_scope: TokenScope = "patches",
    choice_scope: ChoiceScope = "all",
    assignment_scope: AssignmentScope = "requested",
    denominator: UsageDenominator = "requested_assignments",
    pair_denominator: PairDenominator = "tokens",
    weighting: Weighting = "count",
    class_ids: tuple[int, ...] | None = None,
    ranks: tuple[int, ...] | None = None,
) -> Path:
    """Create one offline dashboard from a verified routing capture.

    Args:
        tracking_directory: Local MLflow tracking directory.
        capture_run_id: Verified FINISHED routing capture run ID.
        output_dir: Directory receiving the dashboard and shared Plotly bundle.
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
    selected_ranks = tuple(
        sorted(
            _select_indices(
                values=ranks,
                default=(0,),
                limit=trace.num_experts,
                label="rank",
            )
        )
    )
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
    pairs = (
        summarize_top2_pairs(
            trace=trace,
            token_scope=token_scope,
            assignment_scope=assignment_scope,
            denominator=pair_denominator,
        )
        if trace.top_k == 2
        else None
    )
    usage_figure = build_usage_heatmap(
        summary=usage, layer_indices=trace.layer_indices
    )
    class_figures = [
        {
            "class_id": class_id,
            "rank_flow": build_ranked_flow_sankey(
                flows=flows,
                layer_indices=trace.layer_indices,
                class_id=class_id,
            ),
            "rank_by_expert": build_rank_by_expert_heatmap(
                summary=rank_summary,
                layer_indices=trace.layer_indices,
                class_id=class_id,
            ),
        }
        for class_id in selected_classes
    ]
    pair_figure = (
        build_top2_pair_heatmap(
            summary=pairs, layer_indices=trace.layer_indices
        )
        if pairs is not None
        else None
    )
    payload = _dashboard_payload(
        usage=usage_figure, flows=class_figures, pairs=pair_figure
    )
    dashboard_html = _dashboard_html(
        payload=payload,
        class_ids=selected_classes,
        layer_indices=trace.layer_indices,
        ranks=selected_ranks,
        include_pairs=pair_figure is not None,
    )

    output_dir.mkdir(parents=True, exist_ok=True)
    dashboard_path = output_dir / "dashboard.html"
    dashboard_path.write_text(data=dashboard_html, encoding="utf-8")
    (output_dir / "plotly.min.js").write_text(
        data=get_plotlyjs(), encoding="utf-8"
    )
    return dashboard_path
