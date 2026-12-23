"""Tests for the fused-channel ablation eval (arena#89)."""

from __future__ import annotations

import json

import pytest
from hypothesis import given, settings
from hypothesis import strategies as st

from agenteval_bench.fused_channel_ablation import (
    MIN_QUERIES,
    Channel,
    ChannelRole,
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


def _suite(visual, text, *, n=24, weights=(0.5, 0.5), thresholds=None, roles=None):
    queries = []
    for i in range(n):
        # Per-query jitter on non-zero scores: distinct evidence,
        # same rankings. All-zero and constant channels are built
        # explicitly in their own tests.
        jittered_visual = [
            score + (i * 0.001 * (j + 1) if score else 0.0)
            for j, score in enumerate(visual)
        ]
        jittered_text = [
            score + (i * 0.0013 * (j + 1) if score else 0.0)
            for j, score in enumerate(text)
        ]
        queries.append(_query(i, jittered_visual, jittered_text))
    def _channel(name, weight, role, other):
        return Channel(
            name,
            weight,
            role=role,
            insures=other if role is ChannelRole.INSURANCE else None,
        )

    channels = (
        _channel(
            "visual", weights[0], roles[0] if roles else ChannelRole.PRIMARY, "text"
        ),
        _channel(
            "text", weights[1], roles[1] if roles else ChannelRole.PRIMARY, "visual"
        ),
    )
    return Suite(
        suite_id="s",
        channels=channels,
        queries=tuple(queries),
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
    suite = Suite(
        suite_id="s",
        channels=(Channel("visual", 0.5), Channel("text", 0.5)),
        queries=tuple(
            _query(
                i,
                [10 + i * 0.01, 9, 8, 0, 0, 0],
                [5 + i * 0.01] * 6,
            )
            for i in range(24)
        ),
    )
    report = audit_suite(suite)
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


def test_overflow_magnitudes_are_refused_not_nan():
    with pytest.raises(FusedChannelError, match="magnitude"):
        Item("a", 1.0, (("visual", 1e308), ("text", -1e308)))
    with pytest.raises(FusedChannelError, match="weight"):
        Channel("visual", 1e308)
    with pytest.raises(FusedChannelError, match="grade"):
        Item("a", 1024.0, (("visual", 1.0), ("text", 0.0)))
    with pytest.raises(FusedChannelError, match="weight"):
        Channel("visual", 10**400)  # type: ignore[arg-type]
    with pytest.raises(FusedChannelError):
        case_from_json(
            '{"suite_id": "s", "channels": [{"name": "v", "weight": '
            + "1" * 401
            + '}], "queries": []}'
        )


def test_collapsed_fusion_reads_dead_not_redundant():
    suite = Suite(
        suite_id="s",
        channels=(Channel("visual", 0.5), Channel("text", 0.5)),
        queries=tuple(
            _query(i, [0, 0, 0, 10 + i * 0.001, 9, 8], [0, 0, 0, 10, 9 + i * 0.001, 8])
            for i in range(24)
        ),
        thresholds=Thresholds(cutoff=1),
    )
    report = audit_suite(suite)
    assert report.fused_ndcg == 0.0
    assert report.verdict is Verdict.FAIL
    assert all(
        channel.status is ChannelStatus.DEAD for channel in report.channels
    )
    assert any(f.kind is FindingKind.LOW_FUSED_SCORE for f in report.findings)


def test_empty_query_list_is_refused():
    with pytest.raises(FusedChannelError, match="at least 1 query"):
        Suite(
            suite_id="s",
            channels=(Channel("visual", 0.5), Channel("text", 0.5)),
            queries=(),
        )


def test_duplicate_queries_do_not_manufacture_evidence():
    suite = healthy_suite()
    one = suite.queries[0]
    copies = tuple(
        Query(
            query_id=f"copy-{i}",
            items=tuple(
                Item(f"copy-{i}-{item.item_id}", item.grade, item.scores)
                for item in one.items
            ),
        )
        for i in range(24)
    )
    report = audit_suite(
        Suite(suite_id="s", channels=suite.channels, queries=copies)
    )
    assert report.distinct_query_count == 1
    assert report.verdict is Verdict.UNKNOWN


def test_declared_insurance_redundancy_is_retained_not_failed():
    report = audit_suite(
        _suite(
            [10, 9, 8, 0, 0, 0],
            [10, 9, 8, 0, 0, 0],
            roles=(ChannelRole.PRIMARY, ChannelRole.INSURANCE),
        )
    )
    # Declared insurance excuses redundancy on both sides of the
    # duplication, so the identical-twin suite passes.
    assert report.verdict is Verdict.PASS
    both = audit_suite(
        _suite(
            [10, 9, 8, 0, 0, 0],
            [9, 8, 7, 0, 0, 0],
            roles=(ChannelRole.PRIMARY, ChannelRole.INSURANCE),
        )
    )
    assert both.channel("text").status in (
        ChannelStatus.REDUNDANT,
        ChannelStatus.SHADOWED,
    )
    assert both.verdict is Verdict.PASS
    assert any(
        f.kind is FindingKind.CHANNEL_INSURANCE_RETAINED
        for f in both.findings
    )


def test_dead_insurance_channel_still_fails():
    report = audit_suite(
        _suite(
            [10, 9, 8, 0, 0, 0],
            [0, 0, 0, 0, 0, 0],
            roles=(ChannelRole.PRIMARY, ChannelRole.INSURANCE),
        )
    )
    assert report.verdict is Verdict.FAIL
    assert report.channel("text").status is ChannelStatus.DEAD


def test_control_characters_in_names_are_refused():
    with pytest.raises(FusedChannelError, match="control"):
        Channel("text\nverdict: pass", 0.5)


def _slice_suite(help_query_visual, help_query_text):
    queries = [_query(0, help_query_visual, help_query_text)]
    for i in range(1, 24):
        queries.append(
            _query(
                i,
                [10 + i * 0.001, 9, 8, 0, 0, 0],
                [0, 0, 0, 0, 0, 0],
            )
        )
    return Suite(
        suite_id="s",
        channels=(Channel("visual", 0.5), Channel("text", 0.5)),
        queries=tuple(queries),
    )


def test_mean_carried_by_one_query_is_thin_marginal():
    report = audit_suite(
        _slice_suite([0, 0, 0, 10, 9, 8], [10, 9, 8, 0, 0, 0])
    )
    text = report.channel("text")
    assert text.positive_count == 1
    assert text.marginal > report.epsilon
    assert text.status is ChannelStatus.THIN_MARGINAL
    assert report.verdict is Verdict.FAIL


def test_cli_exit_codes_json_and_bad_input(tmp_path, capsys):
    from agenteval_bench.cli import cmd_fused_channel_ablation

    healthy = tmp_path / "healthy.json"
    healthy.write_text(_healthy_json(), encoding="utf-8")
    assert cmd_fused_channel_ablation(["--case", str(healthy)]) == 0
    capsys.readouterr()

    out_path = tmp_path / "report.json"
    assert (
        cmd_fused_channel_ablation(
            ["--case", str(healthy), "--json", "--out", str(out_path)]
        )
        == 0
    )
    stdout = capsys.readouterr().out
    payload = json.loads(stdout)
    assert payload["command"] == "fused-channel-ablation"
    assert json.loads(out_path.read_text())["command"] == (
        "fused-channel-ablation"
    )

    dead_payload = json.loads(_healthy_json())
    for query in dead_payload["queries"]:
        for item in query["items"]:
            item["scores"]["text"] = 0.0
    dead = tmp_path / "dead.json"
    dead.write_text(json.dumps(dead_payload), encoding="utf-8")
    assert cmd_fused_channel_ablation(["--case", str(dead)]) == 1
    assert "text channel contributed 0.0000" in capsys.readouterr().out

    assert cmd_fused_channel_ablation(["--case", str(tmp_path / "nope.json")]) == 2
    bad = tmp_path / "bad.json"
    bad.write_bytes(b"\xff\xfe{}")
    assert cmd_fused_channel_ablation(["--case", str(bad)]) == 2
    assert cmd_fused_channel_ablation([]) == 2
    capsys.readouterr()


def test_slice_vital_channel_is_not_called_dead():
    queries = [_query(0, [0, 9, 8, 10, 0, 0], [10, 0, 0, 0, 0, 0])]
    for i in range(1, 24):
        queries.append(
            _query(i, [10 + i * 0.001, 9, 8, 7.9, 0, 0], [0, 0, 0, 1, 0, 0])
        )
    report = audit_suite(
        Suite(
            suite_id="s",
            channels=(Channel("visual", 0.5), Channel("text", 0.5)),
            queries=tuple(queries),
        )
    )
    text = report.channel("text")
    assert text.marginal <= report.epsilon
    assert text.marginal_max >= 0.1
    assert text.status is ChannelStatus.SLICE_VITAL
    assert report.verdict is Verdict.FAIL


def _three_channel_suite():
    # a and b are undeclared redundant twins; c is declared
    # insurance for a and live on its own slice. The waiver is
    # paired: b must still fail.
    queries = []
    for i in range(24):
        grades = (3.0, 2.0, 1.0, 3.0, 0.0, 0.0)
        items = []
        a_scores = [10, 9, 8, 0, 0, 0]
        c_scores = [0, 0, 0, 10, 9, 8]
        for j in range(6):
            jitter = i * 0.001 * (j + 1)
            items.append(
                Item(
                    item_id=f"q{i}-item{j}",
                    grade=grades[j],
                    scores=(
                        ("a", a_scores[j] + (jitter if a_scores[j] else 0.0)),
                        ("b", a_scores[j] + (jitter if a_scores[j] else 0.0)),
                        ("c", c_scores[j] + (jitter if c_scores[j] else 0.0)),
                    ),
                )
            )
        queries.append(Query(query_id=f"q{i}", items=tuple(items)))
    return Suite(
        suite_id="s",
        channels=(
            Channel("a", 0.4),
            Channel("b", 0.4),
            Channel("c", 0.2, role=ChannelRole.INSURANCE, insures="a"),
        ),
        queries=tuple(queries),
    )


def test_insurance_waiver_is_paired_not_suite_wide():
    report = audit_suite(_three_channel_suite())
    assert report.channel("b").status in (
        ChannelStatus.REDUNDANT,
        ChannelStatus.SHADOWED,
    )
    assert report.verdict is Verdict.FAIL
    assert any(
        f.kind is FindingKind.CHANNEL_NOT_LIVE and f.channel == "b"
        for f in report.findings
    )


def test_all_insurance_suite_is_refused():
    with pytest.raises(FusedChannelError, match="at least one primary"):
        Suite(
            suite_id="s",
            channels=(
                Channel("a", 0.5, role=ChannelRole.INSURANCE, insures="b"),
                Channel("b", 0.5, role=ChannelRole.INSURANCE, insures="a"),
            ),
            queries=(_query(0, [1, 0, 0, 0, 0, 0], [0, 1, 0, 0, 0, 0]),),
        )


def test_duplicate_queries_do_not_inflate_positive_count():
    # One query where text carries the ranking, copied three times,
    # plus 19 distinct queries where text does nothing. Distinct
    # statistics must keep positive_count at 1.
    help_query = _query(0, [0, 0, 0, 10, 9, 8], [10, 9, 8, 0, 0, 0])
    queries = [help_query]
    for copy in range(2):
        queries.append(
            Query(
                query_id=f"copy-{copy}",
                items=tuple(
                    Item(f"copy-{copy}-{item.item_id}", item.grade, item.scores)
                    for item in help_query.items
                ),
            )
        )
    for i in range(1, 20):
        queries.append(
            _query(i, [10 + i * 0.001, 9, 8, 0, 0, 0], [0, 0, 0, 0, 0, 0])
        )
    report = audit_suite(
        Suite(
            suite_id="s",
            channels=(Channel("visual", 0.5), Channel("text", 0.5)),
            queries=tuple(queries),
        )
    )
    assert report.query_count == 22
    assert report.distinct_query_count == 20
    assert report.channel("text").positive_count == 1
    assert report.channel("text").status is ChannelStatus.THIN_MARGINAL
    assert report.verdict is Verdict.FAIL


def test_slice_vital_insurance_is_retained():
    queries = [_query(0, [0, 9, 8, 10, 0, 0], [10, 0, 0, 0, 0, 0])]
    for i in range(1, 24):
        queries.append(
            _query(i, [10 + i * 0.001, 9, 8, 7.9, 0, 0], [0, 0, 0, 1, 0, 0])
        )
    report = audit_suite(
        Suite(
            suite_id="s",
            channels=(
                Channel("visual", 0.5),
                Channel(
                    "text",
                    0.5,
                    role=ChannelRole.INSURANCE,
                    insures="visual",
                ),
            ),
            queries=tuple(queries),
        )
    )
    assert report.channel("text").status is ChannelStatus.SLICE_VITAL
    assert report.channel("text").marginal_max_query == "q0"
    assert report.verdict is Verdict.PASS


def test_thresholds_cannot_be_tuned_to_excuse_weak_channels():
    with pytest.raises(FusedChannelError, match="epsilon"):
        Thresholds(epsilon=0.25)
    with pytest.raises(FusedChannelError, match="solo_ratio_floor"):
        Thresholds(solo_ratio_floor=0.01)


def test_json_digit_limit_and_deep_nesting_are_bad_input():
    with pytest.raises(FusedChannelError, match="invalid JSON"):
        case_from_json('{"suite_id": ' + "1" * 5000 + "}")
    with pytest.raises(FusedChannelError, match="invalid JSON"):
        case_from_json("[" * 100000 + "]" * 100000)
