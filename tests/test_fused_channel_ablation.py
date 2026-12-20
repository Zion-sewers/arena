"""Adversarial tests for the fused-channel ablation eval (arena#89).

Each test pins one way a dead, redundant, or harmful channel could
hide behind the fusion layer, or one way the attribution itself
could be gamed: constant scores, zero weight, duplicate channels
masquerading as dead, anti-correlated channels, reported values
that do not recompute, tie-break and input-order inflation, and
malformed recordings that must be refused at the boundary.
"""

from __future__ import annotations

import json
import math

import pytest

from agenteval_bench.fused_channel_ablation import (
    AblationError,
    Candidate,
    Case,
    Channel,
    ChannelClass,
    FindingKind,
    Query,
    Verdict,
    audit_case,
    case_from_json,
    render_summary,
    subset_ndcg,
)

GRADES = (3.0, 2.0, 1.0, 0.0, 0.0, 0.0)
IDS = ("z1", "y2", "x3", "c4", "b5", "a6")
VISUAL = (
    (0.95, 0.55, 0.30, 0.45, 0.20, 0.10),
    (0.90, 0.40, 0.65, 0.50, 0.15, 0.20),
    (0.85, 0.60, 0.25, 0.35, 0.50, 0.05),
    (0.92, 0.48, 0.38, 0.60, 0.12, 0.22),
)
TEXT = (
    (0.40, 0.90, 0.85, 0.15, 0.35, 0.05),
    (0.55, 0.85, 0.35, 0.20, 0.45, 0.10),
    (0.35, 0.75, 0.90, 0.10, 0.25, 0.40),
    (0.48, 0.88, 0.72, 0.18, 0.30, 0.08),
)


def make_queries(
    visual: tuple[tuple[float, ...], ...] = VISUAL,
    text: tuple[tuple[float, ...], ...] = TEXT,
) -> tuple[Query, ...]:
    return tuple(
        Query(
            query_id=f"q{index + 1}",
            candidates=tuple(
                Candidate(
                    candidate_id=IDS[pos],
                    grade=GRADES[pos],
                    scores=(
                        ("text", text[index][pos]),
                        ("visual", visual[index][pos]),
                    ),
                )
                for pos in range(len(IDS))
            ),
        )
        for index in range(len(visual))
    )


def make_case(
    queries: tuple[Query, ...] | None = None,
    channels: tuple[Channel, ...] = (
        Channel("visual", 0.6),
        Channel("text", 0.4),
    ),
    epsilon: float = 0.01,
    k: int = 3,
    reported: float | None = None,
) -> Case:
    return Case(
        name="test",
        k=k,
        epsilon=epsilon,
        channels=channels,
        queries=queries if queries is not None else make_queries(),
        reported_fused_ndcg=reported,
    )


def kinds(case: Case) -> set[FindingKind]:
    return {f.kind for f in audit_case(case).findings}


def test_healthy_fusion_passes_with_both_channels_live() -> None:
    report = audit_case(make_case())
    assert report.verdict is Verdict.PASS
    assert report.findings == ()
    assert {c.classification for c in report.channels} == {
        ChannelClass.LIVE
    }
    assert report.fused_ndcg is not None
    assert report.fused_ndcg == pytest.approx(0.960707, abs=1e-6)


def test_constant_channel_is_dead_by_name() -> None:
    constant = tuple((0.5,) * len(IDS) for _ in VISUAL)
    report = audit_case(make_case(queries=make_queries(text=constant)))
    assert report.verdict is Verdict.FAIL
    assert kinds(make_case(queries=make_queries(text=constant))) == {
        FindingKind.DEAD_CHANNEL
    }
    finding = report.findings[0]
    assert "text channel contributed 0.000000" in finding.detail
    assert "constant within every query" in finding.detail
    text = next(c for c in report.channels if c.name == "text")
    assert text.classification is ChannelClass.DEAD
    assert text.constant is True
    assert text.marginal == 0.0
    assert text.shapley == 0.0


def test_all_zero_channel_is_dead_even_when_not_constant_labelled() -> None:
    zeros = tuple((0.0,) * len(IDS) for _ in VISUAL)
    report = audit_case(make_case(queries=make_queries(text=zeros)))
    assert report.verdict is Verdict.FAIL
    assert FindingKind.DEAD_CHANNEL in {f.kind for f in report.findings}


def test_zero_weight_channel_fails_under_its_own_kind() -> None:
    case = make_case(
        channels=(Channel("visual", 1.0), Channel("text", 0.0))
    )
    report = audit_case(case)
    assert report.verdict is Verdict.FAIL
    assert {f.kind for f in report.findings} == {
        FindingKind.ZERO_WEIGHT_CHANNEL
    }


def test_duplicate_channels_are_redundant_not_dead() -> None:
    channels = (Channel("visual", 0.5), Channel("text", 0.5))
    case = make_case(
        queries=make_queries(text=VISUAL), channels=channels
    )
    report = audit_case(case)
    assert report.verdict is Verdict.FAIL
    assert {f.kind for f in report.findings} == {
        FindingKind.REDUNDANT_CHANNEL_UNDECLARED
    }
    for channel in report.channels:
        assert channel.classification is ChannelClass.REDUNDANT
        assert channel.marginal == pytest.approx(0.0, abs=1e-12)
        assert channel.shapley > 0.2
    # Identical channels split the Shapley credit exactly.
    assert report.channels[0].shapley == pytest.approx(
        report.channels[1].shapley
    )


def test_declared_backup_redundancy_passes_but_stays_named() -> None:
    channels = (
        Channel("visual", 0.5, declared_backup=True),
        Channel("text", 0.5, declared_backup=True),
    )
    case = make_case(
        queries=make_queries(text=VISUAL), channels=channels
    )
    report = audit_case(case)
    assert report.verdict is Verdict.PASS
    assert {c.classification for c in report.channels} == {
        ChannelClass.REDUNDANT
    }
    assert "class=redundant" in render_summary(report)


def test_declared_backup_does_not_excuse_a_dead_channel() -> None:
    constant = tuple((0.5,) * len(IDS) for _ in VISUAL)
    channels = (
        Channel("visual", 0.6),
        Channel("text", 0.4, declared_backup=True),
    )
    case = make_case(
        queries=make_queries(text=constant), channels=channels
    )
    assert audit_case(case).verdict is Verdict.FAIL
    assert FindingKind.DEAD_CHANNEL in kinds(case)


def test_harmful_channel_fails_and_ablation_improves() -> None:
    harmful = tuple((0.05, 0.15, 0.25, 0.95, 0.85, 0.75) for _ in VISUAL)
    report = audit_case(make_case(queries=make_queries(text=harmful)))
    assert report.verdict is Verdict.FAIL
    assert {f.kind for f in report.findings} == {
        FindingKind.HARMFUL_CHANNEL
    }
    text = next(c for c in report.channels if c.name == "text")
    assert text.classification is ChannelClass.HARMFUL
    assert text.marginal < -0.01
    assert text.ablated_ndcg > (report.fused_ndcg or 0.0)
    assert text.queries_hurt == 4
    assert text.queries_helped == 0


def test_shapley_values_sum_to_fused_minus_empty() -> None:
    report = audit_case(make_case())
    assert report.fused_ndcg is not None
    assert report.empty_ndcg is not None
    total = sum(c.shapley for c in report.channels)
    assert total == pytest.approx(
        report.fused_ndcg - report.empty_ndcg, abs=1e-9
    )


def test_marginal_is_fused_minus_ablated_recomputed() -> None:
    case = make_case()
    report = audit_case(case)
    fused = subset_ndcg(case, frozenset({"visual", "text"}))
    for channel in report.channels:
        ablated = subset_ndcg(
            case, frozenset({"visual", "text"}) - {channel.name}
        )
        assert channel.ablated_ndcg == pytest.approx(ablated)
        assert channel.marginal == pytest.approx(fused - ablated)
        solo = subset_ndcg(case, frozenset({channel.name}))
        assert channel.solo_ndcg == pytest.approx(solo)


def test_epsilon_boundary_marginal_equal_to_epsilon_is_not_live() -> None:
    # Text marginal on the healthy fixture is about 0.058; an
    # epsilon above it must trip the wire, one below must not.
    assert audit_case(make_case(epsilon=0.05)).verdict is Verdict.PASS
    report = audit_case(make_case(epsilon=0.06))
    assert report.verdict is Verdict.FAIL
    text = next(c for c in report.channels if c.name == "text")
    assert text.classification in (
        ChannelClass.REDUNDANT,
        ChannelClass.DEAD,
    )


def test_reported_fused_value_is_recomputed_not_trusted() -> None:
    honest = audit_case(make_case(reported=0.960707))
    assert honest.verdict is Verdict.PASS
    inflated = make_case(reported=0.999999)
    assert audit_case(inflated).verdict is Verdict.FAIL
    assert FindingKind.REPORTED_VALUE_MISMATCH in kinds(inflated)


def test_no_relevant_items_is_unknown_never_pass() -> None:
    queries = tuple(
        Query(
            query_id=f"q{i}",
            candidates=tuple(
                Candidate(
                    candidate_id=IDS[pos],
                    grade=0.0,
                    scores=(
                        ("text", TEXT[i][pos]),
                        ("visual", VISUAL[i][pos]),
                    ),
                )
                for pos in range(len(IDS))
            ),
        )
        for i in range(4)
    )
    report = audit_case(make_case(queries=queries))
    assert report.verdict is Verdict.UNKNOWN
    assert FindingKind.NO_RELEVANT_ITEMS in {
        f.kind for f in report.findings
    }
    assert report.fused_ndcg is None


def test_too_few_queries_is_unknown() -> None:
    report = audit_case(make_case(queries=make_queries()[:2]))
    assert report.verdict is Verdict.UNKNOWN
    assert FindingKind.TOO_FEW_QUERIES in {f.kind for f in report.findings}


def test_zero_relevant_query_is_not_silently_excluded() -> None:
    base = make_queries()
    empty_query = Query(
        query_id="q-empty",
        candidates=tuple(
            Candidate(
                candidate_id=IDS[pos],
                grade=0.0,
                scores=(("text", 0.1), ("visual", 0.2)),
            )
            for pos in range(len(IDS))
        ),
    )
    case = make_case(queries=base + (empty_query,))
    report = audit_case(case)
    assert report.verdict is Verdict.FAIL
    assert FindingKind.ZERO_RELEVANT_QUERIES_EXCLUDED in {
        f.kind for f in report.findings
    }


def test_k_beyond_candidates_fails() -> None:
    case = make_case(k=len(IDS) + 1)
    assert audit_case(case).verdict is Verdict.FAIL
    assert FindingKind.K_BEYOND_CANDIDATES in kinds(case)


def test_candidate_and_query_order_cannot_inflate() -> None:
    base = make_queries()
    shuffled = tuple(
        Query(
            query_id=query.query_id,
            candidates=tuple(reversed(query.candidates)),
        )
        for query in reversed(base)
    )
    first = audit_case(make_case(queries=base))
    second = audit_case(make_case(queries=shuffled))
    assert first.fused_ndcg == pytest.approx(second.fused_ndcg or 0.0)
    assert [c.marginal for c in first.channels] == pytest.approx(
        [c.marginal for c in second.channels]
    )


def test_three_channel_fusion_attributes_each_channel() -> None:
    # A third channel that alone ranks the grade-1 candidate first
    # must still earn a named marginal beside visual and text.
    queries = tuple(
        Query(
            query_id=f"q{i + 1}",
            candidates=tuple(
                Candidate(
                    candidate_id=IDS[pos],
                    grade=GRADES[pos],
                    scores=(
                        ("freshness", (0.1, 0.2, 0.95, 0.05, 0.05, 0.05)[pos]),
                        ("text", TEXT[i][pos]),
                        ("visual", VISUAL[i][pos]),
                    ),
                )
                for pos in range(len(IDS))
            ),
        )
        for i in range(4)
    )
    channels = (
        Channel("visual", 0.5),
        Channel("text", 0.3),
        Channel("freshness", 0.2),
    )
    report = audit_case(make_case(queries=queries, channels=channels))
    assert len(report.channels) == 3
    assert report.fused_ndcg is not None
    assert report.empty_ndcg is not None
    assert sum(c.shapley for c in report.channels) == pytest.approx(
        report.fused_ndcg - report.empty_ndcg, abs=1e-9
    )


def test_single_channel_is_refused() -> None:
    with pytest.raises(AblationError, match="at least two channels"):
        make_case(channels=(Channel("visual", 1.0),))


def test_more_than_ten_channels_refused_not_sampled() -> None:
    channels = tuple(Channel(f"c{i}", 0.1) for i in range(11))
    with pytest.raises(AblationError, match="exact"):
        Case(
            name="wide",
            k=3,
            epsilon=0.01,
            channels=channels,
            queries=(),
        )


def test_negative_weight_refused() -> None:
    with pytest.raises(AblationError, match="negative"):
        Channel("text", -0.4)


def test_missing_channel_score_refused() -> None:
    query = Query(
        query_id="q1",
        candidates=(
            Candidate("a", 1.0, (("visual", 0.9),)),
            Candidate("b", 0.0, (("visual", 0.1),)),
        ),
    )
    with pytest.raises(AblationError, match="cannot be ablated"):
        make_case(queries=(query,))


def test_duplicate_channel_and_candidate_refused() -> None:
    with pytest.raises(AblationError, match="duplicate channel"):
        make_case(
            channels=(Channel("visual", 0.5), Channel("visual", 0.5))
        )
    with pytest.raises(AblationError, match="duplicate candidate"):
        Query(
            query_id="q1",
            candidates=(
                Candidate("a", 1.0, (("visual", 0.9),)),
                Candidate("a", 0.0, (("visual", 0.1),)),
            ),
        )


def test_non_finite_and_bool_values_refused() -> None:
    with pytest.raises(AblationError):
        Channel("text", math.inf)
    with pytest.raises(AblationError):
        Candidate("a", 1.0, (("visual", math.nan),))
    with pytest.raises(AblationError):
        make_case(epsilon=0.0)
    with pytest.raises(AblationError):
        make_case(epsilon=1.0)


def _healthy_json() -> dict[str, object]:
    return {
        "name": "json-case",
        "k": 3,
        "epsilon": 0.01,
        "reported_fused_ndcg": 0.960707,
        "channels": [
            {"name": "visual", "weight": 0.6},
            {"name": "text", "weight": 0.4},
        ],
        "queries": [
            {
                "query_id": f"q{i + 1}",
                "candidates": [
                    {
                        "candidate_id": IDS[pos],
                        "grade": GRADES[pos],
                        "scores": {
                            "visual": VISUAL[i][pos],
                            "text": TEXT[i][pos],
                        },
                    }
                    for pos in range(len(IDS))
                ],
            }
            for i in range(4)
        ],
    }


def test_json_round_trip_passes() -> None:
    case = case_from_json(json.dumps(_healthy_json()))
    assert audit_case(case).verdict is Verdict.PASS


def test_json_strict_schema_refusals() -> None:
    payload = _healthy_json()
    payload["surprise"] = True
    with pytest.raises(AblationError):
        case_from_json(json.dumps(payload))

    payload = _healthy_json()
    payload["k"] = True
    with pytest.raises(AblationError):
        case_from_json(json.dumps(payload))

    payload = _healthy_json()
    channels = payload["channels"]
    assert isinstance(channels, list)
    channels[0]["weight"] = "heavy"
    with pytest.raises(AblationError):
        case_from_json(json.dumps(payload))

    with pytest.raises(AblationError):
        case_from_json("{not json")
    with pytest.raises(AblationError):
        case_from_json(json.dumps([1, 2, 3]))


def test_json_nan_score_refused() -> None:
    text = json.dumps(_healthy_json()).replace("0.95", "NaN", 1)
    with pytest.raises(AblationError):
        case_from_json(text)


def test_empty_baseline_is_random_ranking_expectation() -> None:
    # Coalition value is expected nDCG under uniform tie-breaking:
    # the empty coalition scores the random-ranking expectation,
    # and a constant channel's solo score equals it exactly.
    constant = tuple((0.5,) * len(IDS) for _ in VISUAL)
    report = audit_case(make_case(queries=make_queries(text=constant)))
    assert report.empty_ndcg == pytest.approx(0.415926, abs=1e-6)
    text = next(c for c in report.channels if c.name == "text")
    assert text.solo_ndcg == pytest.approx(report.empty_ndcg or 0.0)
    assert text.shapley == pytest.approx(0.0, abs=1e-12)


def test_renaming_candidate_ids_cannot_change_classification() -> None:
    # Regression: with an id-order baseline, identical duplicate
    # channels classified REDUNDANT under anti-relevance ids but
    # DEAD under relevance-aligned ids. Tie-averaged value makes
    # classification a function of signal only.
    def renamed(ids: tuple[str, ...]) -> tuple[Query, ...]:
        return tuple(
            Query(
                query_id=f"q{i + 1}",
                candidates=tuple(
                    Candidate(
                        candidate_id=ids[pos],
                        grade=GRADES[pos],
                        scores=(
                            ("text", VISUAL[i][pos]),
                            ("visual", VISUAL[i][pos]),
                        ),
                    )
                    for pos in range(len(IDS))
                ),
            )
            for i in range(4)
        )

    channels = (Channel("visual", 0.5), Channel("text", 0.5))
    anti = audit_case(
        make_case(queries=renamed(IDS), channels=channels)
    )
    aligned = audit_case(
        make_case(
            queries=renamed(("a1", "b2", "c3", "x4", "y5", "z6")),
            channels=channels,
        )
    )
    assert [c.classification for c in anti.channels] == [
        c.classification for c in aligned.channels
    ]
    assert [c.shapley for c in anti.channels] == pytest.approx(
        [c.shapley for c in aligned.channels]
    )
    assert anti.empty_ndcg == pytest.approx(aligned.empty_ndcg or 0.0)


def test_worse_than_random_duplicates_are_dead_not_backup() -> None:
    # Regression: identical worse-than-random channels once earned
    # positive Shapley credit against a zero id-order baseline and
    # passed as declared backups. Against the random expectation
    # their credit is negative and they fail as dead.
    bad = tuple((0.05, 0.15, 0.25, 0.95, 0.85, 0.75) for _ in VISUAL)
    channels = (
        Channel("visual", 0.5, declared_backup=True),
        Channel("text", 0.5, declared_backup=True),
    )
    case = make_case(
        queries=make_queries(visual=bad, text=bad), channels=channels
    )
    report = audit_case(case)
    assert report.verdict is Verdict.FAIL
    assert {c.classification for c in report.channels} == {
        ChannelClass.DEAD
    }
    assert all(c.shapley < 0 for c in report.channels)


def test_overflow_magnitudes_refused_at_boundary() -> None:
    with pytest.raises(AblationError, match="magnitude cap"):
        Channel("visual", 1e308)
    with pytest.raises(AblationError, match="magnitude cap"):
        Candidate("a", 1.0, (("visual", 1e308),))
    with pytest.raises(AblationError, match="magnitude cap"):
        Candidate("a", 1.0, (("visual", -1e308),))


def test_huge_json_integer_is_bad_input_not_traceback() -> None:
    text = json.dumps(_healthy_json()).replace("0.95", "1" + "0" * 400, 1)
    with pytest.raises(AblationError):
        case_from_json(text)


def test_epsilon_at_or_below_recompute_tolerance_refused() -> None:
    with pytest.raises(AblationError, match="epsilon"):
        make_case(epsilon=1e-12)
    with pytest.raises(AblationError, match="epsilon"):
        make_case(epsilon=1e-6)


def test_unknown_subset_channel_and_control_names_refused() -> None:
    with pytest.raises(AblationError, match="unknown channels"):
        subset_ndcg(make_case(), frozenset({"visual", "nope"}))
    with pytest.raises(AblationError, match="control"):
        Channel("text\nCHANNEL name=forged", 0.4)


def test_huge_int_direct_construction_and_duplicate_json_keys() -> None:
    with pytest.raises(AblationError):
        Channel("visual", 10**400)  # type: ignore[arg-type]
    text = json.dumps(_healthy_json()).replace(
        '"k": 3', '"k": 3, "k": 3', 1
    )
    with pytest.raises(AblationError, match="duplicate JSON key"):
        case_from_json(text)


def test_tiny_weight_declared_backup_is_ineffective() -> None:
    # Regression: a negligible-weight duplicate earns solo-coalition
    # Shapley credit (rank value is scale-invariant) yet can never
    # express itself in the served fusion. Declared backup must
    # prove failover effectiveness, not just solo signal.
    queries = tuple(
        Query(
            query_id=f"q{i + 1}",
            candidates=tuple(
                Candidate(
                    candidate_id=IDS[pos],
                    grade=GRADES[pos],
                    scores=(
                        ("text", TEXT[i][pos]),
                        ("visual", VISUAL[i][pos]),
                        ("visual2", VISUAL[i][pos]),
                    ),
                )
                for pos in range(len(IDS))
            ),
        )
        for i in range(4)
    )
    channels = (
        Channel("visual", 0.6),
        Channel("text", 0.4),
        Channel("visual2", 1e-9, declared_backup=True),
    )
    report = audit_case(make_case(queries=queries, channels=channels))
    assert report.verdict is Verdict.FAIL
    assert FindingKind.REDUNDANT_BACKUP_INEFFECTIVE in {
        f.kind for f in report.findings
    }
    backup = next(c for c in report.channels if c.name == "visual2")
    assert backup.classification is ChannelClass.REDUNDANT
    assert backup.backup_effective_marginal <= 0.01


def test_equal_weight_declared_backup_is_effective() -> None:
    channels = (
        Channel("visual", 0.5, declared_backup=True),
        Channel("text", 0.5, declared_backup=True),
    )
    report = audit_case(
        make_case(queries=make_queries(text=VISUAL), channels=channels)
    )
    assert report.verdict is Verdict.PASS
    assert all(
        c.backup_effective_marginal > 0.01 for c in report.channels
    )


def test_fused_below_random_baseline_fails() -> None:
    bad = tuple((0.05, 0.15, 0.25, 0.95, 0.85, 0.75) for _ in VISUAL)
    case = make_case(queries=make_queries(visual=bad, text=bad))
    report = audit_case(case)
    assert report.verdict is Verdict.FAIL
    assert FindingKind.FUSED_BELOW_RANDOM_BASELINE in {
        f.kind for f in report.findings
    }


def test_render_summary_names_every_channel() -> None:
    summary = render_summary(audit_case(make_case()))
    assert "CHANNEL name=visual class=live" in summary
    assert "CHANNEL name=text class=live" in summary
    assert "fused-channel-ablation verdict: pass" in summary
