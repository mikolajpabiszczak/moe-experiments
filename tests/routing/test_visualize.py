from pathlib import Path

import plotly.graph_objects as go
import pytest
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
    assert [list(row) for row in rank_figure.data[0].z] == (
        ranks.class_rank_counts[0, 0].tolist()
    )
    assert "mean patch share" in rank_figure.layout.title.text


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


def test_analyze_writes_self_contained_html_and_top2_outputs(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    trace = _trace(top_k=2)
    monkeypatch.setattr(visualize, "load_verified_capture", lambda **_: trace)
    output = tmp_path / "plots"

    paths = analyze_routing(
        tracking_directory=tmp_path / "tracking",
        capture_run_id="capture",
        output_dir=output,
        class_ids=(0,),
        ranks=(0,),
    )

    assert {path.name for path in paths} == {
        "usage.html",
        "rank_flow.html",
        "rank_by_expert.html",
        "top2_pairs.html",
    }
    first = {path.name: path.read_text(encoding="utf-8") for path in paths}
    assert (output / "plotly.min.js").is_file()
    assert all("plotly.min.js" in html for html in first.values())
    analyze_routing(
        tracking_directory=tmp_path / "tracking",
        capture_run_id="capture",
        output_dir=output,
        class_ids=(0,),
        ranks=(0,),
    )
    assert {
        path.name: path.read_text(encoding="utf-8") for path in paths
    } == first


def test_analyze_top1_omits_pair_plot_and_rejects_invalid_selection(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(
        visualize, "load_verified_capture", lambda **_: _trace()
    )

    paths = analyze_routing(
        tracking_directory=tmp_path / "tracking",
        capture_run_id="capture",
        output_dir=tmp_path / "plots",
        class_ids=(0,),
        ranks=(0,),
    )
    assert "top2_pairs.html" not in {path.name for path in paths}

    with pytest.raises(ValueError, match="class"):
        analyze_routing(
            tracking_directory=tmp_path / "tracking",
            capture_run_id="capture",
            output_dir=tmp_path / "plots",
            class_ids=(2,),
        )
    with pytest.raises(ValueError, match="rank"):
        analyze_routing(
            tracking_directory=tmp_path / "tracking",
            capture_run_id="capture",
            output_dir=tmp_path / "plots",
            ranks=(3,),
        )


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

    paths = analyze_routing(
        tracking_directory=tmp_path / "tracking",
        capture_run_id="capture",
        output_dir=tmp_path / "plots",
        ranks=(0,),
    )

    bundle = tmp_path / "plots" / "plotly.min.js"
    assert bundle.is_file()
    assert all(
        "plotly.min.js" in path.read_text(encoding="utf-8") for path in paths
    )
    assert all(
        "plotly.js v" not in path.read_text(encoding="utf-8") for path in paths
    )


def test_analyze_routing_cli_help_forwarding_and_invalid_indices(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    help_result = CliRunner().invoke(
        app=app, args=["analyze-routing", "--help"]
    )
    assert help_result.exit_code == 0

    calls: list[dict[str, object]] = []

    def record(**kwargs: object) -> tuple[Path, ...]:
        calls.append(kwargs)
        return ()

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
    assert calls[0]["ranks"] == (0, 1)

    invalid = CliRunner().invoke(
        app=app, args=[*arguments[:-4], "--classes", "abc"]
    )
    assert isinstance(invalid.exception, ValueError)
    assert len(calls) == 1
