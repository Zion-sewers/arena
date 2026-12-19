"""Adversarial tests for behavior barcodes and regime detection (#55)."""

from __future__ import annotations

import math
from dataclasses import replace

import pytest
from hypothesis import given, settings
from hypothesis import strategies as st

from agenteval_bench.behavior_barcodes import (
    BarcodeInterval,
    BarcodePolicy,
    BarcodeReport,
    BehaviorBarcodeError,
    PersonaTrace,
    RegimeAssessment,
    RegimeVerdict,
    assess_regime_change,
    bottleneck_distance,
    compute_barcode,
    default_barcode_policy,
    flag_single_scale,
    policy_from_json,
    trace_from_json,
)

POLICY = BarcodePolicy(
    version="1.0.0",
    scales=(0.5, 1.0, 2.0, 4.0),
    bottleneck_threshold=0.35,
    min_corroborating_scales=2,
    min_points=4,
    max_points=32,
    noise_lifetime=0.05,
)

SQUARE = ((0.0, 0.0), (1.0, 0.0), (1.0, 1.0), (0.0, 1.0))
SQUARE_B = tuple((x + 0.01, y) for x, y in SQUARE)
BIG_SQUARE = ((0.0, 0.0), (3.0, 0.0), (3.0, 3.0), (0.0, 3.0))


def trace(window_id: str, points, persona_id: str = "persona_a") -> PersonaTrace:
    return PersonaTrace(
        persona_id=persona_id,
        window_id=window_id,
        feature_names=("x", "y"),
        points=tuple(points),
    )


def report(window_id: str, points, policy: BarcodePolicy = POLICY) -> BarcodeReport:
    return compute_barcode(trace(window_id, points), policy)


def test_square_barcode_is_exact() -> None:
    result = report("w1", SQUARE)
    h0 = result.intervals_in(0)
    assert sum(1 for bar in h0 if bar.is_essential) == 1
    assert sorted(bar.death for bar in h0 if bar.death is not None) == [1.0, 1.0, 1.0]
    h1 = result.intervals_in(1)
    assert len(h1) == 1
    assert h1[0].birth == pytest.approx(1.0)
    assert h1[0].death == pytest.approx(math.sqrt(2.0))


def test_circle_has_one_long_loop_and_line_has_none() -> None:
    circle = tuple(
        (math.cos(i * math.pi / 4), math.sin(i * math.pi / 4)) for i in range(8)
    )
    loops = report("circle", circle).intervals_in(1)
    assert len(loops) == 1
    assert loops[0].lifetime > 1.0
    line = tuple((float(i), 0.0) for i in range(6))
    assert all(bar.lifetime < 0.1 for bar in report("line", line).intervals_in(1))


def test_two_clusters_stay_separate_across_scales() -> None:
    points = ((0.0, 0.0), (0.1, 0.0), (5.0, 0.0), (5.1, 0.0))
    result = report("clusters", points)
    assert [row.beta0 for row in result.scale_rows] == [2, 2, 2, 2]
    deaths = sorted(
        bar.death for bar in result.intervals_in(0) if bar.death is not None
    )
    assert deaths[-1] == pytest.approx(4.9)


def test_multi_scale_reporting_is_mandatory() -> None:
    result = report("w1", SQUARE)
    assert [row.scale for row in result.scale_rows] == list(POLICY.scales)
    summary = result.summary()
    for scale in POLICY.scales:
        assert f"{scale:.3g}" in summary
    assert "no single scale is the result" in summary
    with pytest.raises(BehaviorBarcodeError, match="at least three scales"):
        replace(POLICY, scales=(0.5, 1.0))
    with pytest.raises(BehaviorBarcodeError, match="at least three scales"):
        replace(POLICY, scales=(1.0,))
    with pytest.raises(BehaviorBarcodeError, match="strictly increasing"):
        replace(POLICY, scales=(0.5, 0.5, 1.0))


def test_single_scale_policy_and_flag_are_not_trusted() -> None:
    with pytest.raises(BehaviorBarcodeError, match="single-scale"):
        replace(POLICY, min_corroborating_scales=1)
    observation = flag_single_scale(report("w1", SQUARE), 1.0)
    assert observation.trusted is False
    assert "UNTRUSTED" in observation.summary()
    with pytest.raises(BehaviorBarcodeError, match="post-hoc scale"):
        flag_single_scale(report("w1", SQUARE), 0.75)
    baselines = [report("base_a", SQUARE), report("base_b", SQUARE_B)]
    with pytest.raises(TypeError, match="single-scale"):
        assess_regime_change(baselines, observation)  # type: ignore[arg-type]


def test_regime_change_alerts_on_bottleneck_with_corroboration() -> None:
    baselines = [
        report("base_a", SQUARE),
        report("base_b", tuple((x + 0.01, y) for x, y in SQUARE)),
    ]
    assessment = assess_regime_change(baselines, report("current", BIG_SQUARE))
    assert assessment.verdict is RegimeVerdict.ALERT
    assert assessment.alerted
    assert assessment.bottleneck > POLICY.bottleneck_threshold
    assert len(assessment.corroborating_scales) >= 2
    summary = assessment.summary()
    for scale in POLICY.scales:
        assert f"{scale:.3g}" in summary


def test_large_bottleneck_at_one_scale_is_suspect_not_alert() -> None:
    sparse = replace(POLICY, scales=(0.5, 1.5, 10.0), bottleneck_threshold=0.2)
    baselines = [report("base_a", SQUARE, sparse), report("base_b", SQUARE_B, sparse)]
    assessment = assess_regime_change(
        baselines, report("current", BIG_SQUARE, sparse)
    )
    assert assessment.bottleneck > sparse.bottleneck_threshold
    assert assessment.corroborating_scales == (1.5,)
    assert assessment.verdict is RegimeVerdict.SUSPECT_NOT_CORROBORATED
    assert not assessment.alerted
    assert "not trusted" in assessment.reasons[0]


def test_jitter_within_stability_bound_does_not_alert() -> None:
    baselines = [report("base_a", SQUARE), report("base_b", SQUARE_B)]
    jittered = tuple((x + 0.02, y - 0.01) for x, y in SQUARE)
    assessment = assess_regime_change(baselines, report("current", jittered))
    assert assessment.verdict is RegimeVerdict.NO_ALERT
    assert assessment.bottleneck < 0.1


def test_current_matching_one_baseline_regime_does_not_alert() -> None:
    baselines = [report("base_a", SQUARE), report("base_b", BIG_SQUARE)]
    assessment = assess_regime_change(baselines, report("current", BIG_SQUARE))
    # Baselines spanning two regimes abstain rather than suppress.
    assert assessment.verdict is RegimeVerdict.INCOHERENT_BASELINES
    assert not assessment.alerted
    assert assessment.nearest_baseline_window_id == "base_b"
    assert assessment.bottleneck == pytest.approx(0.0)


def test_bottleneck_distance_known_values() -> None:
    a = (BarcodeInterval(0, 0.0, None), BarcodeInterval(0, 0.0, 1.0))
    assert bottleneck_distance(a, a, 0) == 0.0
    shifted = (BarcodeInterval(0, 0.0, None), BarcodeInterval(0, 0.0, 3.0))
    # Match finite bars at cost 2, or both to the diagonal at
    # max(0.5, 1.5): the diagonal route wins.
    assert bottleneck_distance(a, shifted, 0) == pytest.approx(1.5)
    near = (BarcodeInterval(0, 0.0, None), BarcodeInterval(0, 0.0, 1.2))
    assert bottleneck_distance(a, near, 0) == pytest.approx(0.2)
    extra_essential = (*a, BarcodeInterval(0, 0.0, None))
    assert bottleneck_distance(a, extra_essential, 0) == math.inf
    born_late = (BarcodeInterval(1, 0.5, None),)
    assert bottleneck_distance((BarcodeInterval(1, 0.0, None),), born_late, 1) == 0.5
    # Dimension filtering: H1 bars do not leak into the H0 distance.
    with_h1 = (*a, BarcodeInterval(1, 0.0, 9.0))
    assert bottleneck_distance(a, with_h1, 0) == 0.0


def test_short_bars_are_noise_and_do_not_move_bottleneck() -> None:
    noisy = replace(POLICY, noise_lifetime=0.2)
    circle = tuple(
        (math.cos(i * math.pi / 4), math.sin(i * math.pi / 4)) for i in range(8)
    )
    circle_b = tuple((x + 0.01, y) for x, y in circle)
    nudged = ((circle[0][0] - 0.02, circle[0][1]), *circle[1:])
    baselines = [
        report("base_a", circle, noisy),
        report("base_b", circle_b, noisy),
    ]
    assessment = assess_regime_change(baselines, report("current", nudged, noisy))
    assert assessment.verdict is RegimeVerdict.NO_ALERT
    assert assessment.bottleneck < 0.1


def test_baseline_discipline_refusals() -> None:
    current = report("current", SQUARE)
    with pytest.raises(BehaviorBarcodeError, match="at least two baseline"):
        assess_regime_change([report("base_a", SQUARE)], current)
    with pytest.raises(BehaviorBarcodeError, match="duplicate baseline"):
        assess_regime_change(
            [report("base_a", SQUARE), report("base_a", SQUARE)], current
        )
    with pytest.raises(BehaviorBarcodeError, match="certify its own regime"):
        assess_regime_change(
            [report("current", SQUARE), report("base_b", SQUARE_B)], current
        )
    other_persona = compute_barcode(trace("base_b", SQUARE, "persona_b"), POLICY)
    with pytest.raises(BehaviorBarcodeError, match="persona mismatch"):
        assess_regime_change([report("base_a", SQUARE), other_persona], current)
    other_policy = report("base_b", SQUARE, replace(POLICY, version="2.0.0"))
    with pytest.raises(BehaviorBarcodeError, match="policy mismatch"):
        assess_regime_change([report("base_a", SQUARE), other_policy], current)


def test_window_bounds_and_trace_validation() -> None:
    with pytest.raises(BehaviorBarcodeError, match="below the policy floor"):
        report("thin", SQUARE[:3])
    many = tuple((float(i), float(i % 3)) for i in range(33))
    with pytest.raises(BehaviorBarcodeError, match="above the policy cap"):
        report("fat", many)
    with pytest.raises(BehaviorBarcodeError, match="finite"):
        trace("bad", ((0.0, math.nan),) * 4)
    with pytest.raises(TypeError):
        trace("bad", ((0.0, True),) * 4)
    with pytest.raises(BehaviorBarcodeError, match="coordinates"):
        trace("bad", ((0.0,),) * 4)
    with pytest.raises(BehaviorBarcodeError, match="snake_case"):
        trace("Bad Window", SQUARE)


def test_factory_only_results_and_replace_forgery_refused() -> None:
    result = report("w1", SQUARE)
    with pytest.raises(BehaviorBarcodeError, match="factory-only"):
        BarcodeReport(
            persona_id="persona_a",
            window_id="w1",
            feature_names=("x", "y"),
            policy=POLICY,
            n_points=4,
            intervals=result.intervals,
            scale_rows=result.scale_rows[:1],
            trace_fingerprint=result.trace_fingerprint,
            points_fingerprint=result.points_fingerprint,
            fingerprint=result.fingerprint,
        )
    with pytest.raises(BehaviorBarcodeError, match="content-bound"):
        replace(result, window_id="other")
    baselines = [report("base_a", SQUARE), report("base_b", SQUARE_B)]
    assessment = assess_regime_change(baselines, report("current", BIG_SQUARE))
    with pytest.raises(BehaviorBarcodeError, match="content-bound"):
        replace(assessment, verdict=RegimeVerdict.NO_ALERT)
    with pytest.raises(BehaviorBarcodeError, match="factory-only"):
        RegimeAssessment(
            persona_id="persona_a",
            feature_names=("x", "y"),
            current_window_id="current",
            baseline_window_ids=("base_a", "base_b"),
            nearest_baseline_window_id="base_a",
            policy=POLICY,
            verdict=RegimeVerdict.ALERT,
            bottleneck_h0=9.0,
            bottleneck_h1=9.0,
            bottleneck=9.0,
            baseline_dispersion=0.0,
            baselines_effectively_single_sample=False,
            corroborating_scales=(1.0, 2.0),
            current_scale_rows=assessment.current_scale_rows,
            baseline_scale_rows=assessment.baseline_scale_rows,
            reasons=("trust me",),
            report_fingerprints=assessment.report_fingerprints,
        )


def test_json_boundary_is_strict() -> None:
    payload = {
        "persona_id": "persona_a",
        "window_id": "w1",
        "feature_names": ["x", "y"],
        "points": [[0, 0], [1, 0], [1, 1], [0, 1]],
    }
    parsed = trace_from_json(payload)
    assert parsed.points == SQUARE
    with pytest.raises(BehaviorBarcodeError, match="exactly keys"):
        trace_from_json(dict(payload, aggregate=0.9))
    with pytest.raises(BehaviorBarcodeError, match="numbers"):
        trace_from_json(dict(payload, points=[[0, True]] * 4))
    assert policy_from_json(POLICY.canonical()) == POLICY
    with pytest.raises(BehaviorBarcodeError, match="at least three scales"):
        policy_from_json(dict(POLICY.canonical(), scales=[1.0]))
    with pytest.raises(BehaviorBarcodeError, match="single-scale"):
        policy_from_json(dict(POLICY.canonical(), min_corroborating_scales=1))


def test_default_policy_is_multi_scale() -> None:
    default = default_barcode_policy()
    assert len(default.scales) >= 3
    assert default.min_corroborating_scales >= 2


@settings(max_examples=40, deadline=None)
@given(
    points_a=st.lists(
        st.tuples(
            st.floats(min_value=0.0, max_value=2.0),
            st.floats(min_value=0.0, max_value=2.0),
        ),
        min_size=4,
        max_size=7,
        unique=True,
    ),
    points_b=st.lists(
        st.tuples(
            st.floats(min_value=0.0, max_value=2.0),
            st.floats(min_value=0.0, max_value=2.0),
        ),
        min_size=4,
        max_size=7,
        unique=True,
    ),
)
def test_property_bottleneck_is_a_metric_on_reports(points_a, points_b) -> None:
    report_a = report("wa", points_a)
    report_b = report("wb", points_b)
    for dimension in (0, 1):
        distance = bottleneck_distance(
            report_a.intervals, report_b.intervals, dimension
        )
        assert distance >= 0.0
        assert distance == pytest.approx(
            bottleneck_distance(report_b.intervals, report_a.intervals, dimension)
        )
        assert (
            bottleneck_distance(report_a.intervals, report_a.intervals, dimension)
            == 0.0
        )
    assert [row.scale for row in report_a.scale_rows] == list(POLICY.scales)
    assert all(row.beta0 >= 1 for row in report_a.scale_rows)


def test_clustered_scale_grid_refused() -> None:
    with pytest.raises(BehaviorBarcodeError, match="factor of at least"):
        replace(POLICY, scales=(1.49, 1.50, 1.51))
    with pytest.raises(BehaviorBarcodeError, match="factor of at least"):
        replace(POLICY, scales=(1.5, 1.5000001, 10.0))


def test_noise_bars_excluded_from_significant_profile() -> None:
    # Regression: corroboration once read the full Betti profile, so
    # a bar at or below noise_lifetime could supply corroboration.
    # The significant profile that corroboration reads excludes it.
    policy = BarcodePolicy(
        version="1.0.0",
        scales=(0.13, 0.5, 1.5, 10.0),
        bottleneck_threshold=0.2,
        min_corroborating_scales=3,
        min_points=4,
        max_points=32,
        noise_lifetime=0.05,
    )
    small = ((0.0, 0.0), (0.12, 0.0), (0.12, 0.12), (0.0, 0.12))
    current_points = (*small, (3.0, 0.0), (3.0, 3.0), (0.0, 3.0))
    result = report("current", current_points, policy)
    row = result.scale_rows[0]
    assert row.scale == 0.13
    assert row.beta1 == 1  # the tiny loop is in the full barcode
    assert row.significant_beta1 == 0  # and declared noise, so excluded
    noise_bars = [
        bar
        for bar in result.intervals_in(1)
        if bar.lifetime <= policy.noise_lifetime
    ]
    assert len(noise_bars) == 1


def test_duplicate_baseline_sample_refused_and_dispersion_reported() -> None:
    with pytest.raises(BehaviorBarcodeError, match="duplicate baseline"):
        assess_regime_change(
            [report("base_a", SQUARE), report("base_b", SQUARE)],
            report("current", BIG_SQUARE),
        )
    assessment = assess_regime_change(
        [report("base_a", SQUARE), report("base_b", BIG_SQUARE)],
        report("current", SQUARE_B),
    )
    assert assessment.baseline_dispersion > POLICY.bottleneck_threshold
    assert any("baseline dispersion" in r for r in assessment.reasons)


def test_sampling_density_confound_refused() -> None:
    dense = (*SQUARE, (0.5, 0.0), (1.0, 0.5), (0.5, 1.0), (0.0, 0.5))
    with pytest.raises(BehaviorBarcodeError, match="point counts must match"):
        assess_regime_change(
            [report("base_a", SQUARE), report("base_b", SQUARE_B)],
            report("current", dense),
        )


def test_tiny_feature_units_stay_exact() -> None:
    tiny = BarcodePolicy(
        version="1.0.0",
        scales=(1e-10, 2e-10, 4e-10),
        bottleneck_threshold=1e-11,
        min_corroborating_scales=2,
        min_points=4,
        max_points=32,
        noise_lifetime=0.0,
    )
    side = 5e-10
    points = ((0.0, 0.0), (side, 0.0), (side, side), (0.0, side))
    result = report("tiny", points, tiny)
    assert result.scale_rows[0].beta0 == 4
    assert len(result.intervals_in(0)) == 4


def test_huge_coordinates_do_not_crash_unguarded() -> None:
    points = ((0.0, 0.0), (1e308, 0.0), (0.0, 1e308), (1e308, 1e308))
    result = report("huge", points)
    assert result.intervals_in(0)
    with pytest.raises(BehaviorBarcodeError, match="out of range"):
        trace_from_json(
            {
                "persona_id": "persona_a",
                "window_id": "w1",
                "feature_names": ["x", "y"],
                "points": [[10**400, 0]] * 4,
            }
        )


def test_incoherent_noise_policy_refused() -> None:
    with pytest.raises(BehaviorBarcodeError, match="incoherent policy"):
        replace(POLICY, noise_lifetime=1.0, bottleneck_threshold=0.1)


def test_duplicate_points_in_window_refused() -> None:
    with pytest.raises(BehaviorBarcodeError, match="duplicate points"):
        trace("dup", (*SQUARE, SQUARE[0]))


def test_incoherent_baselines_abstain_and_single_sample_flagged() -> None:
    incoherent = assess_regime_change(
        [report("base_a", SQUARE), report("base_b", BIG_SQUARE)],
        report("current", SQUARE_B),
    )
    assert incoherent.verdict is RegimeVerdict.INCOHERENT_BASELINES
    single = assess_regime_change(
        [report("base_a", SQUARE), report("base_b", SQUARE_B)],
        report("current", BIG_SQUARE),
    )
    assert single.baselines_effectively_single_sample
    assert "SINGLE-SAMPLE BASELINES" in single.summary()


def test_noise_boundary_equality_policy_refused() -> None:
    # At threshold == noise_lifetime / 2 an epsilon perturbation that
    # moves a bar across the noise boundary costs slightly more than
    # noise_lifetime / 2 in filtered bottleneck distance and would
    # manufacture a corroborated alert; the boundary point itself is
    # refused, not only points strictly below it.
    with pytest.raises(BehaviorBarcodeError, match="at or below"):
        replace(POLICY, noise_lifetime=0.1, bottleneck_threshold=0.05)


def test_abstention_is_not_quiet_and_summary_carries_boundary() -> None:
    incoherent = assess_regime_change(
        [report("base_a", SQUARE), report("base_b", BIG_SQUARE)],
        report("current", SQUARE_B),
    )
    assert incoherent.abstained
    assert not incoherent.alerted
    alert = assess_regime_change(
        [report("base_a", SQUARE), report("base_b", SQUARE_B)],
        report("current", BIG_SQUARE),
    )
    assert alert.alerted and not alert.abstained
    assert alert.feature_names == ("x", "y")
    summary = alert.summary()
    assert "features=x,y" in summary
    assert "step order and feature scaling are not assessed" in summary
    assert "step order" in report("w1", SQUARE).summary()


def test_deviation_stamp_fires_in_both_directions() -> None:
    sensitive = replace(POLICY, bottleneck_threshold=0.1, noise_lifetime=0.01)
    assessment = assess_regime_change(
        [report("base_a", SQUARE, sensitive), report("base_b", SQUARE_B, sensitive)],
        report("current", BIG_SQUARE, sensitive),
    )
    summary = assessment.summary()
    assert "DEVIATES FROM DEFAULT POLICY" in summary
    assert "threshold lower" in summary
    assert "uncalibrated" in summary
    assert "WEAKER" not in summary


def test_permuted_duplicate_baseline_refused() -> None:
    permuted = (SQUARE[2], SQUARE[0], SQUARE[3], SQUARE[1])
    with pytest.raises(BehaviorBarcodeError, match="duplicate baseline"):
        assess_regime_change(
            [report("base_a", SQUARE), report("base_b", permuted)],
            report("current", BIG_SQUARE),
        )


def test_mutated_report_refused_at_consumption() -> None:
    baselines = [report("base_a", SQUARE), report("base_b", SQUARE_B)]
    current = report("current", SQUARE_B)
    donor = report("donor", BIG_SQUARE)
    object.__setattr__(current, "intervals", donor.intervals)
    object.__setattr__(current, "scale_rows", donor.scale_rows)
    with pytest.raises(BehaviorBarcodeError, match="factory-only"):
        assess_regime_change(baselines, current)
