import json
import re
from pathlib import Path

import plotly.graph_objects as go
import plotly.io as pio
import pytest
from plotly.colors import get_colorscale
from typer.testing import CliRunner

import moe_experiments.routing.visualize as visualize
from moe_experiments.cli import app
from moe_experiments.routing.summary import (
    summarize_class_expert_usage,
    summarize_patch_ranks,
    summarize_ranked_flows,
    summarize_top2_pairs,
)
from moe_experiments.routing.trace import LoadedTrace
from moe_experiments.routing.visualize import (
    analyze_routing,
    build_rank_by_expert_heatmap,
    build_ranked_flow_sankey,
    build_top2_pair_heatmap,
    build_usage_heatmap,
)


def _trace(*, top_k: int = 1) -> LoadedTrace:
    from tests.routing.test_summary import _trace as make_trace

    if top_k == 1:
        choices = [
            [[0]],
            [[0]],
            [[1]],
            [[1]],
            [[0]],
            [[1]],
            [[1]],
            [[0]],
            [[0]],
            [[0]],
            [[1]],
            [[1]],
        ]
        retained = [[[True]] for _ in choices]
    else:
        choices = [
            [[0, 1]],
            [[0, 2]],
            [[1, 2]],
            [[0, 1]],
            [[2, 0]],
            [[1, 0]],
            [[2, 1]],
            [[0, 2]],
            [[1, 2]],
            [[0, 1]],
            [[2, 0]],
            [[1, 0]],
        ]
        retained = [
            [[True, True]],
            [[True, False]],
            [[True, True]],
            [[False, True]],
            [[True, True]],
            [[True, False]],
        ] * 2
    return make_trace(
        labels=[0, 1],
        layers=2,
        tokens=3,
        top_k=top_k,
        experts=3,
        classes=2,
        choices=choices,
        retained=retained,
    )


def _figure_json(figure: go.Figure) -> object:
    return json.loads(pio.to_json(fig=figure))


def test_usage_heatmap_uses_class_difference_and_labels_view() -> None:
    summary = summarize_class_expert_usage(
        trace=_trace(),
        token_scope="patches",
        choice_scope="all",
        assignment_scope="requested",
    )
    figure = build_usage_heatmap(summary=summary, layer_indices=(0, 1))

    assert isinstance(figure, go.Figure)
    assert list(figure.data[0].z) == summary.share_diff[0].tolist()
    assert [color for _, color in figure.data[0].colorscale] == [
        color for _, color in get_colorscale("Viridis")
    ]
    assert "patches" in figure.layout.title.text
    assert "requested_assignments" in figure.layout.title.text
    assert figure.layout.xaxis.title.text == "Expert"
    assert figure.layout.yaxis.title.text == "True class"


def test_sankey_uses_image_transitions_and_exposes_rank_selector() -> None:
    trace = _trace()
    flows = {
        rank: summarize_ranked_flows(
            trace=trace,
            rank=rank,
            choice_scope="all",
            assignment_scope="requested",
        )
        for rank in (0, 1)
    }

    figure = build_ranked_flow_sankey(
        flows=flows, layer_indices=(0, 1), class_id=0
    )

    assert isinstance(figure.data[0], go.Sankey)
    assert figure.data[0].link.value == (1, 1)
    assert any("Layer 0" in label for label in figure.data[0].node.label)
    assert any("Layer 1" in label for label in figure.data[0].node.label)
    assert [item.label for item in figure.layout.updatemenus[0].buttons] == [
        "winner",
        "runner-up",
    ]


def test_top2_heatmap_and_rank_heatmap_keep_denominators_visible() -> None:
    trace = _trace(top_k=2)
    pairs = summarize_top2_pairs(
        trace=trace,
        token_scope="patches",
        assignment_scope="executed",
        denominator="tokens",
    )
    pair_figure = build_top2_pair_heatmap(summary=pairs, layer_indices=(0, 1))
    assert pair_figure.data[0].x == ("0-1", "0-2", "1-2")
    assert [color for _, color in pair_figure.data[0].colorscale] == [
        color for _, color in get_colorscale("Viridis")
    ]
    assert "executed" in pair_figure.layout.title.text
    assert "tokens" in pair_figure.layout.title.text

    ranks = summarize_patch_ranks(
        trace=trace,
        choice_scope="all",
        assignment_scope="requested",
    )
    rank_figure = build_rank_by_expert_heatmap(
        summary=ranks, layer_indices=(0, 1), class_id=0
    )
    assert rank_figure.data[0].y == ("winner", "runner-up", "rank 3")
    assert [color for _, color in rank_figure.data[0].colorscale] == [
        color for _, color in get_colorscale("Viridis")
    ]
    assert [list(row) for row in rank_figure.data[0].z] == (
        ranks.class_rank_counts[0, 0].tolist()
    )
    assert "mean patch share" in rank_figure.layout.title.text


@pytest.mark.parametrize("class_id", [-1, 2])
def test_rank_heatmap_rejects_invalid_class_id(class_id: int) -> None:
    summary = summarize_patch_ranks(
        trace=_trace(),
        choice_scope="all",
        assignment_scope="requested",
    )

    # Regression: negative indices silently selected the last class.
    with pytest.raises(ValueError, match="class_id"):
        build_rank_by_expert_heatmap(
            summary=summary,
            layer_indices=(0, 1),
            class_id=class_id,
        )


def test_analyze_rejects_non_verified_capture_without_creating_output(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    output = tmp_path / "plots"

    def reject(**_: object) -> LoadedTrace:
        raise ValueError("not verified")

    monkeypatch.setattr(visualize, "load_verified_capture", reject)

    with pytest.raises(ValueError, match="not verified"):
        analyze_routing(
            tracking_directory=tmp_path / "tracking",
            capture_run_id="capture",
            output_dir=output,
        )
    assert not output.exists()


def test_analyze_writes_one_deterministic_dashboard_with_all_views(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    trace = _trace(top_k=2)
    monkeypatch.setattr(visualize, "load_verified_capture", lambda **_: trace)
    output = tmp_path / "plots"
    usage = summarize_class_expert_usage(
        trace=trace,
        token_scope="patches",
        choice_scope="all",
        assignment_scope="requested",
    )
    ranks = summarize_patch_ranks(
        trace=trace,
        choice_scope="all",
        assignment_scope="requested",
    )
    flows = {
        rank: summarize_ranked_flows(
            trace=trace,
            rank=rank,
            choice_scope="all",
            assignment_scope="requested",
        )
        for rank in (0, 1)
    }
    pairs = summarize_top2_pairs(
        trace=trace, token_scope="patches", assignment_scope="requested"
    )

    dashboard = analyze_routing(
        tracking_directory=tmp_path / "tracking",
        capture_run_id="capture",
        output_dir=output,
        class_ids=(0, 1),
        # Regression: unsorted ranks mislabeled sidebar-selected traces.
        ranks=(1, 0),
    )

    assert dashboard == output / "dashboard.html"
    assert {path.name for path in output.iterdir()} == {
        "dashboard.html",
        "plotly.min.js",
    }
    html = dashboard.read_text(encoding="utf-8")
    match = re.search(
        r'<script id="routing-data" type="application/json">(.*?)</script>',
        html,
        re.DOTALL,
    )
    assert match is not None
    payload = json.loads(match.group(1))
    assert payload["usage"] == _figure_json(
        build_usage_heatmap(summary=usage, layer_indices=trace.layer_indices)
    )
    assert payload["top2_pairs"] == _figure_json(
        build_top2_pair_heatmap(
            summary=pairs, layer_indices=trace.layer_indices
        )
    )
    assert [item["class_id"] for item in payload["classes"]] == [0, 1]
    for class_id, item in zip((0, 1), payload["classes"], strict=True):
        assert item["rank_flow"] == _figure_json(
            build_ranked_flow_sankey(
                flows=flows,
                layer_indices=trace.layer_indices,
                class_id=class_id,
            )
        )
        assert item["rank_by_expert"] == _figure_json(
            build_rank_by_expert_heatmap(
                summary=ranks,
                layer_indices=trace.layer_indices,
                class_id=class_id,
            )
        )
    class_select = re.search(
        r'<select id="class-select">(.*?)</select>', html, re.DOTALL
    )
    assert class_select is not None
    assert re.findall(r'<option value="([0-9]+)">', class_select.group(1)) == [
        "0",
        "1",
    ]
    assert "views" in payload
    assert set(payload["views"]["usage"]) == {
        "cls|all|requested|requested_assignments|count",
        "cls|all|requested|requested_assignments|gate",
        "cls|all|requested|tokens|count",
        "cls|all|requested|tokens|gate",
        "cls|all|executed|requested_assignments|count",
        "cls|all|executed|requested_assignments|gate",
        "cls|all|executed|tokens|count",
        "cls|all|executed|tokens|gate",
        "cls|all|executed|executed_assignments|count",
        "cls|all|executed|executed_assignments|gate",
        "cls|first|requested|requested_assignments|count",
        "cls|first|requested|requested_assignments|gate",
        "cls|first|requested|tokens|count",
        "cls|first|requested|tokens|gate",
        "cls|first|executed|requested_assignments|count",
        "cls|first|executed|requested_assignments|gate",
        "cls|first|executed|tokens|count",
        "cls|first|executed|tokens|gate",
        "cls|first|executed|executed_assignments|count",
        "cls|first|executed|executed_assignments|gate",
        "patches|all|requested|requested_assignments|count",
        "patches|all|requested|requested_assignments|gate",
        "patches|all|requested|tokens|count",
        "patches|all|requested|tokens|gate",
        "patches|all|executed|requested_assignments|count",
        "patches|all|executed|requested_assignments|gate",
        "patches|all|executed|tokens|count",
        "patches|all|executed|tokens|gate",
        "patches|all|executed|executed_assignments|count",
        "patches|all|executed|executed_assignments|gate",
        "patches|first|requested|requested_assignments|count",
        "patches|first|requested|requested_assignments|gate",
        "patches|first|requested|tokens|count",
        "patches|first|requested|tokens|gate",
        "patches|first|executed|requested_assignments|count",
        "patches|first|executed|requested_assignments|gate",
        "patches|first|executed|tokens|count",
        "patches|first|executed|tokens|gate",
        "patches|first|executed|executed_assignments|count",
        "patches|first|executed|executed_assignments|gate",
    }
    assert set(payload["views"]["ranks"]) == {
        "all|requested|requested_assignments",
        "all|requested|tokens",
        "all|executed|requested_assignments",
        "all|executed|tokens",
        "all|executed|executed_assignments",
        "first|requested|requested_assignments",
        "first|requested|tokens",
        "first|executed|requested_assignments",
        "first|executed|tokens",
        "first|executed|executed_assignments",
    }
    assert set(payload["views"]["flows"]) == {
        "0|all|requested",
        "0|all|executed",
        "0|first|requested",
        "0|first|executed",
        "1|all|requested",
        "1|all|executed",
        "1|first|requested",
        "1|first|executed",
        "2|all|requested",
        "2|all|executed",
        "2|first|requested",
        "2|first|executed",
    }
    assert set(payload["views"]["top2_pairs"]) == {
        "cls|requested|tokens",
        "cls|executed|tokens",
        "cls|executed|executed_pairs",
        "patches|requested|tokens",
        "patches|executed|tokens",
        "patches|executed|executed_pairs",
    }
    for value in (
        "usage",
        "top2_pairs",
        "rank_flow",
        "rank_by_expert",
    ):
        assert f'id="{value.replace("_", "-")}-control"' in html
    for control_id in (
        "token-scope-select",
        "choice-scope-select",
        "assignment-scope-select",
        "denominator-select",
        "pair-denominator-select",
        "weighting-select",
    ):
        assert f'id="{control_id}"' in html
    assert "Plotly.react" in html
    assert "plotly_click" in html
    assert 'src="plotly.min.js"' in html
    assert '<aside class="dashboard-controls">' in html
    assert 'id="class-select"' in html
    assert 'id="layer-select"' in html
    assert 'id="rank-select"' in html
    assert re.findall(
        r'<option value="([0-9]+)">Layer ([0-9]+)</option>', html
    ) == [
        ("0", "0"),
        ("1", "1"),
    ]
    assert re.findall(
        r'<option value="([0-9]+)">(winner|runner-up)</option>', html
    ) == [("0", "winner"), ("1", "runner-up")]
    normalized_html = " ".join(html.split())
    for description in (
        "Compares each true class's expert usage share with the overall share",
        "Counts images of the selected class by patch-usage rank and "
        "expert state",
        "Follows the same images through adjacent layers",
        "Compares unordered same-token expert pairs for each true class",
    ):
        assert description in normalized_html
    assert "selectOption" in html
    for description in (
        "Restricts usage to the CLS token or to patch tokens.",
        "Chooses the first requested router choice or all requested choices.",
        "Counts requested routes or only assignments retained by capacity "
        "limits.",
        "Sets the base for expert shares; executed-only denominators require "
        "executed assignments.",
        "Sets the base for same-token pair shares; executed pairs require "
        "both choices to run.",
        "Weights each included route as one or by its raw gate probability.",
    ):
        assert description in normalized_html
    for value in (
        "requested assignments",
        "capacity-retained assignments",
        "raw gate probability",
    ):
        assert value in normalized_html.lower()

    analyze_routing(
        tracking_directory=tmp_path / "tracking",
        capture_run_id="capture",
        output_dir=output,
        class_ids=(0, 1),
        ranks=(1, 0),
    )
    assert dashboard.read_text(encoding="utf-8") == html


def test_analyze_top1_omits_pair_plot_and_invalid_selection_does_not_write(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(
        visualize, "load_verified_capture", lambda **_: _trace()
    )
    output = tmp_path / "plots"

    dashboard = analyze_routing(
        tracking_directory=tmp_path / "tracking",
        capture_run_id="capture",
        output_dir=output,
        class_ids=(0,),
        ranks=(0,),
    )
    html = dashboard.read_text(encoding="utf-8")
    match = re.search(
        r'<script id="routing-data" type="application/json">(.*?)</script>',
        html,
        re.DOTALL,
    )
    assert match is not None
    payload = json.loads(match.group(1))
    assert payload["top_k"] == 1
    assert set(payload["views"]) == {"usage", "ranks", "flows"}
    assert 'id="choice-scope-select"' not in html
    assert 'id="pair-denominator-select"' not in html
    assert 'id="top2-pairs"' not in html
    assert {path.name for path in output.iterdir()} == {
        "dashboard.html",
        "plotly.min.js",
    }

    invalid_class_output = tmp_path / "invalid-class"
    with pytest.raises(ValueError, match="class"):
        analyze_routing(
            tracking_directory=tmp_path / "tracking",
            capture_run_id="capture",
            output_dir=invalid_class_output,
            class_ids=(2,),
        )
    assert not invalid_class_output.exists()

    invalid_rank_output = tmp_path / "invalid-rank"
    with pytest.raises(ValueError, match="rank"):
        analyze_routing(
            tracking_directory=tmp_path / "tracking",
            capture_run_id="capture",
            output_dir=invalid_rank_output,
            ranks=(3,),
        )
    assert not invalid_rank_output.exists()


def test_sankey_rejects_invalid_class_before_indexing_trace() -> None:
    flows = {
        0: summarize_ranked_flows(
            trace=_trace(),
            rank=0,
            choice_scope="all",
            assignment_scope="requested",
        )
    }

    for class_id in (-1, 2):
        # Regression: invalid IDs indexed transitions before the bounds check.
        with pytest.raises(ValueError, match="class_id"):
            build_ranked_flow_sankey(
                flows=flows, layer_indices=(0, 1), class_id=class_id
            )


def test_invalid_top2_view_fails_before_creating_output(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(
        visualize, "load_verified_capture", lambda **_: _trace(top_k=2)
    )
    output = tmp_path / "plots"

    with pytest.raises(ValueError, match="executed_pairs"):
        analyze_routing(
            tracking_directory=tmp_path / "tracking",
            capture_run_id="capture",
            output_dir=output,
            assignment_scope="requested",
            pair_denominator="executed_pairs",
        )
    # Regression: pair validation used to happen after partial HTML writes.
    assert not output.exists()


def test_analyze_shares_one_offline_plotly_bundle(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(
        visualize, "load_verified_capture", lambda **_: _trace()
    )

    dashboard = analyze_routing(
        tracking_directory=tmp_path / "tracking",
        capture_run_id="capture",
        output_dir=tmp_path / "plots",
        ranks=(0,),
    )

    bundle = tmp_path / "plots" / "plotly.min.js"
    assert bundle.is_file()
    html = dashboard.read_text(encoding="utf-8")
    assert 'src="plotly.min.js"' in html
    assert "plotly.js v" not in html


def test_analyze_routing_cli_help_forwarding_and_invalid_indices(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    help_result = CliRunner().invoke(
        app=app, args=["analyze-routing", "--help"]
    )
    assert help_result.exit_code == 0

    calls: list[dict[str, object]] = []

    def record(**kwargs: object) -> Path:
        calls.append(kwargs)
        return Path("dashboard.html")

    monkeypatch.setattr("moe_experiments.cli.analyze_routing", record)
    arguments = [
        "analyze-routing",
        "--tracking-dir",
        str(tmp_path / "tracking"),
        "--run-id",
        "capture",
        "--output-dir",
        str(tmp_path / "plots"),
        "--classes",
        "0,1",
        "--ranks",
        "0,1",
    ]
    result = CliRunner().invoke(app=app, args=arguments)
    assert result.exit_code == 0
    assert calls[0]["class_ids"] == (0, 1)
    assert "token_scope" not in calls[0]
    assert "choice_scope" not in calls[0]
    assert "assignment_scope" not in calls[0]
    assert "denominator" not in calls[0]
    assert "pair_denominator" not in calls[0]
    assert "weighting" not in calls[0]
    assert "ranks" not in calls[0]
    assert "--token-scope" not in help_result.output
    assert "--choice-scope" not in help_result.output
    assert "--assignment-scope" not in help_result.output
    assert "--denominator" not in help_result.output
    assert "--pair-denominator" not in help_result.output
    assert "--weighting" not in help_result.output
    assert "--ranks" not in help_result.output

    invalid = CliRunner().invoke(
        app=app, args=[*arguments[:-4], "--classes", "abc"]
    )
    assert isinstance(invalid.exception, ValueError)
    assert len(calls) == 1
