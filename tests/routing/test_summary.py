from pathlib import Path

import pytest
import torch
from torch import Tensor

from moe_experiments.routing.summary import (
    RANK_NONE,
    RANK_TIE,
    summarize_class_expert_usage,
    summarize_image_expert_usage,
    summarize_patch_ranks,
    summarize_ranked_flows,
    summarize_top2_pairs,
)
from moe_experiments.routing.trace import LoadedTrace, load_trace_file


def _trace(
    *,
    labels: list[int],
    layers: int,
    tokens: int,
    top_k: int,
    experts: int,
    classes: int,
    choices: list[list[list[int]]],
    retained: list[list[list[bool]]],
    weights: list[list[list[float]]] | None = None,
) -> LoadedTrace:
    rows = len(choices)
    ids = torch.tensor(data=choices, dtype=torch.int32).flatten()
    keeps = torch.tensor(data=retained, dtype=torch.bool).flatten()
    gates = (
        torch.tensor(data=weights, dtype=torch.float32).flatten()
        if weights is not None
        else torch.full(size=(rows * top_k,), fill_value=1.0)
    )
    return LoadedTrace(
        labels=torch.tensor(data=labels, dtype=torch.int64),
        token_offsets=torch.arange(
            start=0, end=(rows + 1) * top_k, step=top_k, dtype=torch.int64
        ),
        expert_ids=ids,
        retained=keeps,
        gate_weights=gates,
        layer_indices=tuple(range(layers)),
        tokens_per_image=tokens,
        top_k=top_k,
        num_experts=experts,
        num_classes=classes,
        capture_run_id="capture",
        source_run_id="source",
    )


def _top2_trace() -> LoadedTrace:
    # Two images, one layer, CLS + two patches. Each row contains two choices.
    choices = [
        [[1, 0]],
        [[2, 1]],
        [[1, 2]],
        [[0, 1]],
        [[2, 0]],
        [[1, 0]],
    ]
    retained = [
        [[False, True]],
        [[True, True]],
        [[True, False]],
        [[True, True]],
        [[False, False]],
        [[False, True]],
    ]
    weights = [
        [[0.8, 0.2]],
        [[0.7, 0.3]],
        [[0.6, 0.4]],
        [[0.9, 0.1]],
        [[0.55, 0.45]],
        [[0.75, 0.25]],
    ]
    return _trace(
        labels=[0, 1],
        layers=1,
        tokens=3,
        top_k=2,
        experts=3,
        classes=3,
        choices=choices,
        retained=retained,
        weights=weights,
    )


def test_image_usage_filters_without_promoting_second_choice() -> None:
    trace = _top2_trace()

    requested = summarize_image_expert_usage(
        trace=trace,
        token_scope="patches",
        choice_scope="all",
        assignment_scope="requested",
    )
    executed_first = summarize_image_expert_usage(
        trace=trace,
        token_scope="patches",
        choice_scope="first",
        assignment_scope="executed",
    )
    weighted_executed = summarize_image_expert_usage(
        trace=trace,
        token_scope="patches",
        choice_scope="all",
        assignment_scope="executed",
        weighting="gate",
    )

    torch.testing.assert_close(
        requested.values,
        torch.tensor(data=[[[0.0, 2.0, 2.0]], [[2.0, 1.0, 1.0]]]),
    )
    torch.testing.assert_close(
        executed_first.values,
        torch.tensor(data=[[[0.0, 1.0, 1.0]], [[0.0, 0.0, 0.0]]]),
    )
    torch.testing.assert_close(
        weighted_executed.values,
        torch.tensor(data=[[[0.0, 0.9, 0.7]], [[0.25, 0.0, 0.0]]]),
    )
    assert requested.requested_assignments_per_image == 4
    assert requested.tokens_per_image == 2
    assert executed_first.no_assignment_mask.tolist() == [[False], [True]]


def test_class_usage_labels_requested_token_and_executed_denominators() -> (
    None
):
    trace = _top2_trace()

    requested = summarize_class_expert_usage(
        trace=trace,
        token_scope="patches",
        choice_scope="all",
        assignment_scope="requested",
        denominator="requested_assignments",
    )
    token_share = summarize_class_expert_usage(
        trace=trace,
        token_scope="patches",
        choice_scope="all",
        assignment_scope="requested",
        denominator="tokens",
    )
    executed = summarize_class_expert_usage(
        trace=trace,
        token_scope="patches",
        choice_scope="all",
        assignment_scope="executed",
        denominator="executed_assignments",
    )

    torch.testing.assert_close(
        requested.class_shares[:, 0], torch.tensor(data=[[0.0, 0.5, 0.5]])
    )
    torch.testing.assert_close(
        token_share.class_shares[:, 0], torch.tensor(data=[[0.0, 1.0, 1.0]])
    )
    torch.testing.assert_close(
        executed.class_shares[:, 0],
        torch.tensor(data=[[0.0, 2.0 / 3.0, 1.0 / 3.0]]),
    )
    assert torch.isnan(executed.class_shares[:, 2]).all()
    assert requested.overall_drop_rate.item() == pytest.approx(0.0)
    assert executed.overall_drop_rate.item() == pytest.approx(4 / 8)
    assert requested.class_no_assignment_images.tolist() == [[0, 0, 0]]


def test_class_usage_rejects_executed_denominator_for_requested_scope() -> (
    None
):
    # Regression: requested counts were labeled as executed-assignment shares.
    with pytest.raises(ValueError, match="executed_assignments"):
        summarize_class_expert_usage(
            trace=_top2_trace(),
            token_scope="patches",
            choice_scope="all",
            assignment_scope="requested",
            denominator="executed_assignments",
        )


def test_executed_view_reports_images_with_no_assignment() -> None:
    trace = _trace(
        labels=[0],
        layers=1,
        tokens=2,
        top_k=2,
        experts=3,
        classes=1,
        choices=[[[0, 1]], [[2, 0]]],
        retained=[[[False, False]], [[False, False]]],
    )
    usage = summarize_image_expert_usage(
        trace=trace,
        token_scope="cls",
        choice_scope="all",
        assignment_scope="executed",
    )
    summary = summarize_class_expert_usage(
        trace=trace,
        token_scope="cls",
        choice_scope="all",
        assignment_scope="executed",
        denominator="executed_assignments",
    )

    assert usage.no_assignment_mask.tolist() == [[True]]
    assert summary.overall_no_assignment_images.tolist() == [1]
    assert torch.isnan(summary.overall_shares).all()


def _rank_trace() -> LoadedTrace:
    # Four images x two layers x CLS+2 patches, top-1.
    # Layer-0 / layer-1 winners: 0/1, 1/0, tie/2, 0/none.
    choices = [
        # Image 0: layer 0 winner 0, layer 1 winner 1.
        [[0]],
        [[0]],
        [[0]],
        [[0]],
        [[1]],
        [[1]],
        # Image 1: layer 0 winner 1, layer 1 winner 0.
        [[0]],
        [[1]],
        [[1]],
        [[0]],
        [[0]],
        [[0]],
        # Image 2: layer 0 tie between 0 and 1, layer 1 winner 2.
        [[0]],
        [[0]],
        [[1]],
        [[0]],
        [[2]],
        [[2]],
        # Image 3: layer 0 winner 2, layer 1 no executed assignment.
        [[0]],
        [[2]],
        [[2]],
        [[0]],
        [[0]],
        [[0]],
    ]
    # The first layer is fully requested; both patch counts of Image 3's
    # second layer are absent from executed views.
    retained = [[[True]]] * 22 + [[[False]], [[False]]]
    return _trace(
        labels=[0, 0, 1, 1],
        layers=2,
        tokens=3,
        top_k=1,
        experts=3,
        classes=2,
        choices=choices,
        retained=retained,
    )


def test_patch_ranks_use_competition_ties_and_explicit_none() -> None:
    trace = _rank_trace()
    ranks = summarize_patch_ranks(
        trace=trace,
        choice_scope="first",
        assignment_scope="requested",
        denominator="requested_assignments",
    )

    assert ranks.image_ranks[0, 0].tolist() == [0, RANK_NONE, RANK_NONE]
    assert ranks.image_ranks[1, 0].tolist() == [1, RANK_NONE, RANK_NONE]
    assert ranks.image_ranks[2, 0].tolist() == [
        RANK_TIE,
        RANK_TIE,
        RANK_NONE,
    ]
    assert ranks.image_ranks[3, 0].tolist() == [2, RANK_NONE, RANK_NONE]
    torch.testing.assert_close(
        ranks.image_rank_shares[0, 0], torch.tensor(data=[1.0, 0.0, 0.0])
    )


def test_patch_ranks_reject_executed_denominator_for_requested_scope() -> None:
    # Regression: requested counts were labeled as executed-assignment shares.
    with pytest.raises(ValueError, match="executed_assignments"):
        summarize_patch_ranks(
            trace=_rank_trace(),
            choice_scope="first",
            assignment_scope="requested",
            denominator="executed_assignments",
        )


def test_patch_rank_class_mean_preserves_no_assignment_nan() -> None:
    # Regression: an all-dropped class mean was converted from NaN to zero.
    trace = _trace(
        labels=[0],
        layers=1,
        tokens=3,
        top_k=1,
        experts=3,
        classes=1,
        choices=[[[0]], [[0]], [[0]]],
        retained=[[[True]], [[False]], [[False]]],
    )
    summary = summarize_patch_ranks(
        trace=trace,
        choice_scope="first",
        assignment_scope="executed",
        denominator="executed_assignments",
    )

    assert torch.isnan(summary.overall_rank_mean_shares[0, :, :]).all()
    assert torch.isnan(summary.class_rank_mean_shares[0, 0, :, :]).all()


def test_ranked_flows_follow_same_images_not_layer_marginals() -> None:
    trace = _rank_trace()
    flows = summarize_ranked_flows(
        trace=trace, rank=0, choice_scope="first", assignment_scope="requested"
    )

    assert flows.class_image_counts.tolist() == [2, 2]
    # State axis is experts 0,1,2,tie,none.
    assert flows.class_transitions[:, 0].sum(dim=(1, 2)).tolist() == [2, 2]
    assert flows.overall_transitions[0].sum().item() == 4
    assert flows.class_transitions[0, 0, 0, 1].item() == 1
    assert flows.class_transitions[0, 0, 1, 0].item() == 1


def test_ranked_flows_include_explicit_none_state_for_executed_view() -> None:
    trace = _rank_trace()
    flows = summarize_ranked_flows(
        trace=trace, rank=0, choice_scope="first", assignment_scope="executed"
    )
    assert flows.class_transitions[1, 0, 2, RANK_STATE_NONE].item() == 1


# E + 2 state index appended after the expert states.
RANK_STATE_NONE = 4


def test_top2_pairs_are_unordered_and_executed_requires_both() -> None:
    trace = _top2_trace()
    summary = summarize_top2_pairs(
        trace=trace,
        token_scope="patches",
        assignment_scope="requested",
        denominator="tokens",
    )
    executed = summarize_top2_pairs(
        trace=trace,
        token_scope="patches",
        assignment_scope="executed",
        denominator="executed_pairs",
    )

    assert summary.pairs == ((0, 1), (0, 2), (1, 2))
    assert summary.overall_counts.tolist() == [[1, 1, 2]]
    assert summary.overall_shares[0].tolist() == pytest.approx(
        [0.25, 0.25, 0.5]
    )
    assert executed.overall_counts.tolist() == [[0, 0, 1]]
    assert executed.overall_single_retained_tokens.tolist() == [2]
    assert executed.overall_zero_retained_tokens.tolist() == [1]
    assert executed.overall_shares[0].tolist() == pytest.approx(
        [0.0, 0.0, 1.0]
    )


def test_top2_pairs_preserve_image_layer_class_aggregation() -> None:
    # Regression: layer indices were paired with image-major class counts.
    trace = _trace(
        labels=[0, 1],
        layers=2,
        tokens=3,
        top_k=2,
        experts=3,
        classes=2,
        choices=[
            [[0, 1]],
            [[0, 1]],
            [[0, 1]],
            [[0, 1]],
            [[0, 1]],
            [[0, 2]],
            [[1, 2]],
            [[1, 2]],
            [[1, 2]],
            [[0, 2]],
            [[0, 2]],
            [[0, 2]],
        ],
        retained=[
            [[True, True]],
            [[True, False]],
            [[False, False]],
            [[True, True]],
            [[False, False]],
            [[True, True]],
            [[True, True]],
            [[True, True]],
            [[True, True]],
            [[True, True]],
            [[False, True]],
            [[False, False]],
        ],
    )
    summary = summarize_top2_pairs(
        trace=trace,
        token_scope="patches",
        assignment_scope="executed",
        denominator="executed_pairs",
    )

    assert summary.class_single_retained_tokens.tolist() == [[1, 0], [0, 1]]
    assert summary.class_zero_retained_tokens.tolist() == [[1, 0], [1, 1]]
    torch.testing.assert_close(
        summary.class_counts[:, 0],
        torch.tensor(data=[[0, 0, 0], [0, 1, 0]]),
    )
    torch.testing.assert_close(
        summary.class_counts[:, 1],
        torch.tensor(data=[[0, 0, 2], [0, 0, 0]]),
    )
    torch.testing.assert_close(
        summary.class_shares[:, 0],
        torch.tensor(data=[[float("nan")] * 3, [0.0, 1.0, 0.0]]),
        equal_nan=True,
    )
    torch.testing.assert_close(
        summary.class_shares[:, 1],
        torch.tensor(data=[[0.0, 0.0, 1.0], [float("nan")] * 3]),
        equal_nan=True,
    )


def test_top2_pairs_reject_executed_denominator_for_requested_scope() -> None:
    trace = _top2_trace()
    with pytest.raises(ValueError, match="executed_pairs"):
        summarize_top2_pairs(
            trace=trace,
            token_scope="patches",
            assignment_scope="requested",
            denominator="executed_pairs",
        )


def test_top2_pairs_reject_other_top_k() -> None:
    trace = _trace(
        labels=[0],
        layers=1,
        tokens=1,
        top_k=1,
        experts=2,
        classes=1,
        choices=[[[0]]],
        retained=[[[True]]],
    )
    with pytest.raises(ValueError, match="top_k=2"):
        summarize_top2_pairs(
            trace=trace,
            token_scope="cls",
            assignment_scope="requested",
        )


def test_load_trace_file_decodes_valid_bundle(tmp_path: Path) -> None:
    trace = _top2_trace()
    bundle = {
        "schema_version": 1,
        "layer_indices": list(trace.layer_indices),
        "tokens_per_image": trace.tokens_per_image,
        "num_experts": trace.num_experts,
        "num_classes": trace.num_classes,
        "labels": trace.labels,
        "token_offsets": trace.token_offsets,
        "expert_ids": trace.expert_ids,
        "retained": trace.retained,
        "gate_weights": trace.gate_weights,
        "capture_run_id": "capture",
        "capture_identity": {"source_run_id": "source"},
        "attempt": 1,
        "previous_capture_run_id": None,
    }
    path = tmp_path / "trace.pt"
    torch.save(obj=bundle, f=path)

    loaded = load_trace_file(path=path)
    assert loaded.top_k == 2
    assert loaded.capture_run_id == "capture"
    assert loaded.sample_count == 2
    torch.testing.assert_close(loaded.expert_ids, trace.expert_ids)


def test_load_trace_file_rejects_nonuniform_offsets(tmp_path: Path) -> None:
    path = tmp_path / "trace.pt"
    torch.save(
        obj={
            "schema_version": 1,
            "layer_indices": [0],
            "tokens_per_image": 2,
            "num_experts": 2,
            "num_classes": 1,
            "labels": torch.tensor(data=[0]),
            "token_offsets": torch.tensor(data=[0, 1, 3]),
            "expert_ids": torch.tensor(data=[0, 1, 0], dtype=torch.int32),
            "retained": torch.tensor(data=[True, True, True]),
            "gate_weights": torch.tensor(
                data=[1.0, 1.0, 1.0], dtype=torch.float32
            ),
            "capture_run_id": "capture",
            "capture_identity": {"source_run_id": "source"},
            "attempt": 1,
            "previous_capture_run_id": None,
        },
        f=path,
    )
    with pytest.raises(ValueError, match="uniform"):
        load_trace_file(path=path)


def test_summary_inputs_are_not_mutated() -> None:
    trace = _top2_trace()
    before: dict[str, Tensor] = {
        "labels": trace.labels.clone(),
        "expert_ids": trace.expert_ids.clone(),
        "retained": trace.retained.clone(),
        "gate_weights": trace.gate_weights.clone(),
    }

    summarize_class_expert_usage(
        trace=trace,
        token_scope="patches",
        choice_scope="all",
        assignment_scope="executed",
        weighting="gate",
    )
    summarize_top2_pairs(
        trace=trace,
        token_scope="patches",
        assignment_scope="executed",
    )

    for key, value in before.items():
        torch.testing.assert_close(getattr(trace, key), value)
