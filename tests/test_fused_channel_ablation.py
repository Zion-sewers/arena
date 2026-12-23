"""Tests for the fused-channel ablation eval (arena#89)."""

from __future__ import annotations

import json

import pytest
from hypothesis import given, settings
from hypothesis import strategies as st

from agenteval_bench.fused_channel_ablation import (
    MIN_QUERIES,
    Channel,
    ChannelStatus,
    FindingKind,
    FusedChannelError,
    Item,
    Query,
    Suite,
    Thresholds,
    Verdict,
    audit_suite,
    case_from_json,
    render_summary,
)
from agenteval_bench.fused_channel_ablation_demo import healthy_suite

GRADES = (3.0, 2.0, 1.0, 0.0, 0.0, 0.0)


def _query(index, visual, text, grades=GRADES):
    return Query(
        query_id=f"q{index}",
        items=tuple(
            Item(
                item_id=f"q{index}-item{j}",
                grade=grades[j],
                scores=(("visual", float(visual[j])), ("text", float(text[j]))),
            )
            for j in range(len(grades))
        ),
    )


def _suite(visual, text, *, n=24, weights=(0.5, 0.5), thresholds=None):
    return Suite(
        suite_id="s",
        channels=(Channel("visual", weights[0]), Channel("text", weights[1])),
        queries=tuple(_query(i, visual, text) for i in range(n)),
        thresholds=thresholds or Thresholds(),
    )


def test_healthy_fusion_passes_with_both_channels_live():
    report = audit_suite(healthy_suite())
    assert report.verdict is Verdict.PASS
    assert report.query_count == 24
    for channel in report.channels:
        assert channel.status is ChannelStatus.LIVE
        assert channel.marginal > report.epsilon
        assert 0.0 < channel.positive_share <= 1.0
    assert report.min_marginal == min(c.marginal for c in report.channels)
    assert any(f.kind is FindingKind.ALL_CHANNELS_LIVE for f in report.findings)


def test_dead_channel_fails_by_name_while_fused_score_is_perfect():
    report = audit_suite(_suite([10, 9, 8, 0, 0, 0], [0, 0, 0, 0, 0, 0]))
    assert report.verdict is Verdict.FAIL
    assert report.fused_ndcg == 1.0
    text = report.channel("text")
    assert text.status is ChannelStatus.DEAD
    assert text.marginal == 0.0
    assert report.channel("visual").status is ChannelStatus.LIVE
    finding = next(
        f for f in report.findings if f.kind is FindingKind.CHANNEL_NOT_LIVE
    )
    assert "text channel contributed 0.0000" in finding.detail
    assert "dead" in finding.detail


def test_identical_twins_are_redundant_not_dead():
    report = audit_suite(_suite([10, 9, 8, 0, 0, 0], [10, 9, 8, 0, 0, 0]))
    assert report.verdict is Verdict.FAIL
    for channel in report.channels:
        assert channel.status is ChannelStatus.REDUNDANT
        assert channel.marginal == 0.0
        assert channel.solo_ndcg == 1.0


def test_shadowed_channel_works_alone_and_is_drowned_in_fusion():
    report = audit_suite(_suite([100, 90, 80, 0, 0, 0], [10, 0, 9, 8, 0, 0]))
    text = report.channel("text")
    assert report.verdict is Verdict.FAIL
    assert text.status is ChannelStatus.SHADOWED
    assert text.marginal == 0.0
    assert text.solo_ndcg > 0.9


def test_harmful_channel_fails_because_ablation_improves_score():
    report = audit_suite(_suite([10, 9, 8, 0, 0, 0], [0, 0, 0, 10, 9, 8]))
    text = report.channel("text")
    assert report.verdict is Verdict.FAIL
    assert text.status is ChannelStatus.HARMFUL
    assert text.marginal < -report.epsilon
    assert text.ablated_ndcg > report.fused_ndcg


def test_zero_weight_channel_is_dead_by_construction():
    report = audit_suite(
        _suite([10, 9, 8, 0, 0, 0], [10, 9, 8, 0, 0, 0], weights=(1.0, 0.0))
    )
    assert report.verdict is Verdict.FAIL
    assert report.channel("text").status is ChannelStatus.ZERO_WEIGHT
    assert report.channel("text").solo_ndcg == 1.0


def test_constant_channel_cannot_move_any_ranking():
    report = audit_suite(_suite([10, 9, 8, 0, 0, 0], [5, 5, 5, 5, 5, 5]))
    assert report.verdict is Verdict.FAIL
    text = report.channel("text")
    assert text.status is ChannelStatus.CONSTANT
    assert text.marginal == 0.0
    # Tie-averaged solo score: a constant channel does not get a
    # perfect solo score from item-id ordering.
    assert text.solo_ndcg < 1.0


def test_thin_suite_is_unknown_never_a_pass():
    report = audit_suite(healthy_suite(query_count=MIN_QUERIES - 1))
    assert report.verdict is Verdict.UNKNOWN
    assert any(
        f.kind is FindingKind.INSUFFICIENT_QUERIES for f in report.findings
    )


def test_structural_dead_channel_fails_even_on_thin_suite():
    report = audit_suite(_suite([10, 9, 8, 0, 0, 0], [0, 0, 0, 0, 0, 0], n=3))
    assert report.verdict is Verdict.FAIL
    assert report.channel("text").status is ChannelStatus.DEAD


def test_marginal_dead_on_thin_suite_is_unknown_not_fail():
    # Near-zero but non-zero scores: marginal-based status on thin
    # evidence must not fail the gate.
    report = audit_suite(
        _suite([10, 9, 8, 0, 0, 0], [0.001, 0, 0, 0, 0, 0], n=3)
    )
    assert report.verdict is Verdict.UNKNOWN
    assert report.channel("text").status is not ChannelStatus.LIVE


def test_epsilon_is_bounded_so_the_tripwire_cannot_be_weakened():
    with pytest.raises(FusedChannelError):
        Thresholds(epsilon=0.0)
    with pytest.raises(FusedChannelError):
        Thresholds(epsilon=0.0001)
    with pytest.raises(FusedChannelError):
        Thresholds(epsilon=0.5)
    with pytest.raises(FusedChannelError):
        Thresholds(cutoff=0)
    with pytest.raises(FusedChannelError):
        Thresholds(cutoff=True)  # type: ignore[arg-type]


def test_larger_epsilon_can_flip_live_to_not_live():
    suite = healthy_suite()
    strict = Suite(
        suite_id=suite.suite_id,
        channels=suite.channels,
        queries=suite.queries,
        thresholds=Thresholds(epsilon=0.25),
    )
    report = audit_suite(strict)
    assert report.verdict is Verdict.FAIL
    assert all(
        channel.status is not ChannelStatus.LIVE for channel in report.channels
    )


def test_missing_channel_recording_is_malformed_not_dead():
    query = Query(
        query_id="q0",
        items=(
            Item("a", 1.0, (("visual", 1.0),)),
            Item("b", 0.0, (("visual", 0.0), ("text", 0.0))),
        ),
    )
    with pytest.raises(FusedChannelError, match="exactly the declared channels"):
        Suite(
            suite_id="s",
            channels=(Channel("visual", 0.5), Channel("text", 0.5)),
            queries=(query,),
        )


def test_single_channel_and_all_zero_weights_are_refused():
    with pytest.raises(FusedChannelError, match="at least 2 channels"):
        Suite(
            suite_id="s",
            channels=(Channel("visual", 1.0),),
            queries=(_query(0, [1, 0, 0, 0, 0, 0], [0, 0, 0, 0, 0, 0]),),
        )
    with pytest.raises(FusedChannelError, match="every channel weight is zero"):
        _suite([1, 0, 0, 0, 0, 0], [0, 1, 0, 0, 0, 0], weights=(0.0, 0.0))


def test_unmeasurable_queries_are_refused():
    with pytest.raises(FusedChannelError, match="no relevant item"):
        _query(0, [1, 0, 0, 0, 0, 0], [0, 1, 0, 0, 0, 0], grades=(0, 0, 0, 0, 0, 0))
    with pytest.raises(FusedChannelError, match="all grades equal"):
        _query(0, [1, 0, 0, 0, 0, 0], [0, 1, 0, 0, 0, 0], grades=(1, 1, 1, 1, 1, 1))


def test_duplicate_ids_and_bool_scores_are_refused():
    with pytest.raises(FusedChannelError, match="duplicate item ids"):
        Query(
            query_id="q",
            items=(
                Item("a", 1.0, (("visual", 1.0), ("text", 0.0))),
                Item("a", 0.0, (("visual", 0.0), ("text", 1.0))),
            ),
        )
    with pytest.raises(FusedChannelError, match="must be finite"):
        Item("a", 1.0, (("visual", True), ("text", 0.0)))  # type: ignore[arg-type]
    with pytest.raises(FusedChannelError, match="duplicate query ids"):
        Suite(
            suite_id="s",
            channels=(Channel("visual", 0.5), Channel("text", 0.5)),
            queries=(
                _query(0, [1, 0, 0, 0, 0, 0], [0, 1, 0, 0, 0, 0]),
                _query(0, [1, 0, 0, 0, 0, 0], [0, 1, 0, 0, 0, 0]),
            ),
        )


def test_report_is_invariant_under_query_and_item_permutation():
    suite = healthy_suite()
    reversed_queries = tuple(
        Query(query.query_id, tuple(reversed(query.items)))
        for query in reversed(suite.queries)
    )
    permuted = Suite(
        suite_id=suite.suite_id,
        channels=tuple(reversed(suite.channels)),
        queries=reversed_queries,
        thresholds=suite.thresholds,
    )
    forward = audit_suite(suite)
    backward = audit_suite(permuted)
    assert forward.verdict is backward.verdict
    assert forward.fused_ndcg == pytest.approx(backward.fused_ndcg)
    for name in ("visual", "text"):
        assert forward.channel(name).marginal == pytest.approx(
            backward.channel(name).marginal
        )
        assert forward.channel(name).status is backward.channel(name).status


def test_positive_weight_rescale_does_not_change_marginals():
    suite = healthy_suite()
    scaled = Suite(
        suite_id=suite.suite_id,
        channels=tuple(
            Channel(channel.name, channel.weight * 7.0)
            for channel in suite.channels
        ),
        queries=suite.queries,
        thresholds=suite.thresholds,
    )
    base = audit_suite(suite)
    rescaled = audit_suite(scaled)
    assert rescaled.fused_ndcg == pytest.approx(base.fused_ndcg)
    for name in ("visual", "text"):
        assert rescaled.channel(name).marginal == pytest.approx(
            base.channel(name).marginal
        )


def _healthy_json() -> str:
    suite = healthy_suite()
    payload = {
        "suite_id": suite.suite_id,
        "channels": [
            {"name": channel.name, "weight": channel.weight}
            for channel in suite.channels
        ],
        "queries": [
            {
                "query_id": query.query_id,
                "items": [
                    {
                        "item_id": item.item_id,
                        "grade": item.grade,
                        "scores": dict(item.scores),
                    }
                    for item in query.items
                ],
            }
            for query in suite.queries
        ],
    }
    return json.dumps(payload)


def test_json_round_trip_matches_direct_construction():
    report = audit_suite(case_from_json(_healthy_json()))
    assert report.verdict is Verdict.PASS
    assert report.suite_id == "synthetic-healthy"


def test_json_rejects_duplicate_keys_and_non_finite_constants():
    with pytest.raises(FusedChannelError, match="duplicate JSON key"):
        case_from_json('{"suite_id": "a", "suite_id": "b", "channels": [], "queries": []}')
    with pytest.raises(FusedChannelError, match="non-finite"):
        case_from_json(
            '{"suite_id": "a", "channels": [{"name": "v", "weight": NaN}], "queries": []}'
        )


def test_json_rejects_unknown_keys_and_wrong_types():
    payload = json.loads(_healthy_json())
    payload["surprise"] = True
    with pytest.raises(FusedChannelError, match="unknown suite keys"):
        case_from_json(json.dumps(payload))
    payload = json.loads(_healthy_json())
    payload["queries"][0]["items"][0]["scores"]["visual"] = "high"
    with pytest.raises(FusedChannelError, match="must be finite"):
        case_from_json(json.dumps(payload))
    with pytest.raises(FusedChannelError, match="invalid JSON"):
        case_from_json("{not json")


def test_render_summary_names_every_channel_and_status():
    report = audit_suite(_suite([10, 9, 8, 0, 0, 0], [0, 0, 0, 0, 0, 0]))
    summary = render_summary(report)
    assert "verdict: fail" in summary
    assert "CHANNEL name=text status=dead" in summary
    assert "CHANNEL name=visual status=live" in summary


@settings(max_examples=40, deadline=None)
@given(
    visual=st.lists(
        st.floats(min_value=0.0, max_value=10.0, allow_nan=False),
        min_size=6,
        max_size=6,
    ),
    text=st.lists(
        st.floats(min_value=0.0, max_value=10.0, allow_nan=False),
        min_size=6,
        max_size=6,
    ),
)
def test_marginal_identity_and_bounds_hold_for_arbitrary_scores(visual, text):
    report = audit_suite(_suite(visual, text))
    assert 0.0 <= report.fused_ndcg <= 1.0
    for channel in report.channels:
        assert channel.marginal == pytest.approx(
            report.fused_ndcg - channel.ablated_ndcg
        )
        assert -1.0 <= channel.marginal <= 1.0
        assert 0.0 <= channel.solo_ndcg <= 1.0
        assert 0.0 <= channel.positive_share <= 1.0
    if report.verdict is Verdict.PASS:
        assert all(
            channel.status is ChannelStatus.LIVE for channel in report.channels
        )
