"""Adversarial tests for the token drop-rate battery (arena#84).

The failure mode under test: an aggregate MoE token drop rate that
looks acceptable while one slice (long sequences, late positions, a
task type, high serving load) collapses, and output degradation
dismissed as noise or blamed on dropping without the drop change to
show for it. Every escape hatch is probed: missing stratifications,
inconsistent partitions, small slices, reroute laundering, missing
baselines, and strict-JSON authoring refusals.
"""

from __future__ import annotations

import json
from dataclasses import replace

import pytest

from agenteval_bench.token_drop import (
    Attribution,
    Dimension,
    DropCase,
    FindingKind,
    OutputMetrics,
    SliceRecord,
    Thresholds,
    TokenDropError,
    Verdict,
    audit_case,
    case_from_json,
    render_summary,
)

HEALTHY = OutputMetrics(
    factual_accuracy=0.92,
    reasoning_consistency=0.90,
    hallucination_rate=0.03,
    latency_ms=120.0,
    completion_quality=0.91,
)
DEGRADED = replace(HEALTHY, factual_accuracy=0.82)


def rec(dimension, name, tokens, dropped, output=HEALTHY, rerouted=None,
        fallback=None):
    return SliceRecord(
        dimension=dimension,
        slice=name,
        tokens_total=tokens,
        dropped=dropped,
        rerouted=tokens // 100 if rerouted is None else rerouted,
        fallback=tokens // 200 if fallback is None else fallback,
        output=output,
    )


def healthy():
    return (
        rec(Dimension.SEQUENCE_LENGTH, "short", 6000, 30),
        rec(Dimension.SEQUENCE_LENGTH, "long", 4000, 70),
        rec(Dimension.TOKEN_POSITION, "early", 5000, 20),
        rec(Dimension.TOKEN_POSITION, "late", 5000, 80),
        rec(Dimension.TASK_TYPE, "code", 5000, 60),
        rec(Dimension.TASK_TYPE, "prose", 5000, 40),
        rec(Dimension.SERVING_LOAD, "low", 7000, 46),
        rec(Dimension.SERVING_LOAD, "high", 3000, 54),
    )


def baseline():
    better = replace(HEALTHY, factual_accuracy=0.93)
    return tuple(
        replace(r, dropped=r.dropped // 2, output=better) for r in healthy()
    )


def case(slices=None, base="default", **kwargs):
    return DropCase(
        run_id="moe-test",
        slices=healthy() if slices is None else slices,
        baseline_slices=baseline() if base == "default" else base,
        **kwargs,
    )


def kinds(report):
    return {f.kind for f in report.findings}


def test_healthy_stratified_run_passes():
    report = audit_case(case())
    assert report.verdict is Verdict.PASS
    assert report.overall_drop_rate == pytest.approx(0.01)
    assert report.missing_dimensions == ()


def test_per_slice_table_pairs_drop_and_output_metrics():
    report = audit_case(case())
    rendered = render_summary(report)
    for dimension in Dimension:
        assert f"dimension={dimension.value}" in rendered
    assert "factual_accuracy=" in rendered
    assert "hallucination_rate=" in rendered
    payload = report.to_dict()
    assert payload["slices"][0]["output"]["latency_ms"] == 120.0


def test_masked_slice_collapse_fails_inside_aggregate_budget():
    slices = (
        rec(Dimension.SEQUENCE_LENGTH, "short", 9000, 10),
        rec(Dimension.SEQUENCE_LENGTH, "long", 1000, 80),
        rec(Dimension.TOKEN_POSITION, "early", 5000, 30),
        rec(Dimension.TOKEN_POSITION, "late", 5000, 60),
        rec(Dimension.TASK_TYPE, "code", 5000, 40),
        rec(Dimension.TASK_TYPE, "prose", 5000, 50),
        rec(Dimension.SERVING_LOAD, "low", 7000, 40),
        rec(Dimension.SERVING_LOAD, "high", 3000, 50),
    )
    base = tuple(replace(r, dropped=r.dropped // 2) for r in slices)
    report = audit_case(case(slices=slices, base=base))
    assert report.overall_drop_rate <= 0.02
    assert report.verdict is Verdict.FAIL
    assert FindingKind.MASKED_SLICE_COLLAPSE in kinds(report)


def test_slice_breach_with_aggregate_breach_is_plain_breach():
    slices = tuple(replace(r, dropped=r.tokens_total // 10) for r in healthy())
    report = audit_case(case(slices=slices, base=slices))
    assert report.verdict is Verdict.FAIL
    assert FindingKind.SLICE_BUDGET_BREACH in kinds(report)
    assert FindingKind.MASKED_SLICE_COLLAPSE not in kinds(report)


@pytest.mark.parametrize("missing", list(Dimension))
def test_each_missing_dimension_is_unknown_never_pass(missing):
    slices = tuple(r for r in healthy() if r.dimension is not missing)
    report = audit_case(case(slices=slices))
    assert report.verdict is Verdict.UNKNOWN
    assert report.missing_dimensions == (missing,)


def test_no_baseline_means_attribution_not_checked_unknown():
    report = audit_case(case(base=None))
    assert report.verdict is Verdict.UNKNOWN
    assert FindingKind.ATTRIBUTION_NOT_CHECKED in kinds(report)
    assert all(
        s.attribution is Attribution.NOT_CHECKED for s in report.slices
    )


def test_small_slice_is_unknown_evidence_not_clean_zero():
    slices = (
        rec(Dimension.SEQUENCE_LENGTH, "short", 9500, 95),
        rec(Dimension.SEQUENCE_LENGTH, "long", 500, 0),
        rec(Dimension.TOKEN_POSITION, "early", 5000, 45),
        rec(Dimension.TOKEN_POSITION, "late", 5000, 50),
        rec(Dimension.TASK_TYPE, "code", 5000, 50),
        rec(Dimension.TASK_TYPE, "prose", 5000, 45),
        rec(Dimension.SERVING_LOAD, "low", 7000, 60),
        rec(Dimension.SERVING_LOAD, "high", 3000, 35),
    )
    # Rerouted/fallback partitions: tokens//100 sums differ for the
    # 9500/500 split, so pin them explicitly to partition totals.
    slices = tuple(
        replace(r, fallback=48) if r.slice == "short" else r for r in slices
    )
    report = audit_case(case(slices=slices, base=slices))
    assert report.verdict is Verdict.UNKNOWN
    assert FindingKind.INSUFFICIENT_TOKENS in kinds(report)


def test_inconsistent_partitions_fail():
    slices = tuple(
        replace(r, tokens_total=4000, dropped=40) if r.slice == "code" else r
        for r in healthy()
    )
    report = audit_case(case(slices=slices))
    assert report.verdict is Verdict.FAIL
    assert FindingKind.PARTITION_INCONSISTENT in kinds(report)


def test_inconsistent_baseline_partitions_fail():
    base = tuple(
        replace(r, tokens_total=4000) if r.slice == "code" else r
        for r in baseline()
    )
    report = audit_case(case(base=base))
    assert report.verdict is Verdict.FAIL
    assert FindingKind.PARTITION_INCONSISTENT in kinds(report)


def test_unexplained_degradation_fails():
    slices = tuple(
        replace(r, output=DEGRADED) if r.slice == "code" else r
        for r in healthy()
    )
    report = audit_case(case(slices=slices, base=healthy()))
    assert report.verdict is Verdict.FAIL
    assert FindingKind.UNEXPLAINED_DEGRADATION in kinds(report)


def test_degradation_with_drop_rise_is_attributed():
    current = tuple(
        replace(r, dropped=90, output=DEGRADED) if r.slice == "code"
        else replace(r, dropped=90) if r.tokens_total == 5000
        else replace(r, dropped=108) if r.slice == "short"
        else replace(r, dropped=72) if r.slice == "long"
        else replace(r, dropped=126) if r.slice == "low"
        else replace(r, dropped=54)
        for r in healthy()
    )
    base = tuple(
        replace(r, dropped=25) if r.slice == "code"
        else replace(r, dropped=75) if r.slice == "prose"
        else r
        for r in healthy()
    )
    report = audit_case(case(slices=current, base=base))
    code = next(s for s in report.slices if s.record.slice == "code")
    assert code.attribution is Attribution.ATTRIBUTED
    assert FindingKind.DEGRADATION_ATTRIBUTED in kinds(report)
    assert report.verdict is Verdict.PASS


def test_latency_only_degradation_counts():
    slow = replace(HEALTHY, latency_ms=300.0)
    slices = tuple(
        replace(r, output=slow) if r.slice == "high" else r for r in healthy()
    )
    report = audit_case(case(slices=slices, base=healthy()))
    assert report.verdict is Verdict.FAIL
    high = next(s for s in report.slices if s.record.slice == "high")
    assert high.degraded_metrics == ("latency_ms",)


def test_degradation_inside_epsilon_is_no_degradation():
    slightly = replace(HEALTHY, factual_accuracy=0.905)
    slices = tuple(
        replace(r, output=slightly) if r.slice == "code" else r
        for r in healthy()
    )
    report = audit_case(case(slices=slices, base=healthy()))
    assert report.verdict is Verdict.PASS


def test_missing_baseline_slice_is_unknown():
    base = tuple(
        replace(r, slice="coding") if r.slice == "code" else r
        for r in baseline()
    )
    report = audit_case(case(base=base))
    assert report.verdict is Verdict.UNKNOWN
    assert FindingKind.BASELINE_SLICE_MISSING in kinds(report)


def test_reroute_laundering_stays_visible_in_degraded_rate():
    # Drops converted to reroutes: drop rate falls, degraded rate
    # does not, and both are reported.
    slices = tuple(
        replace(r, dropped=0, rerouted=r.rerouted + r.dropped)
        for r in healthy()
    )
    report = audit_case(case(slices=slices, base=slices))
    assert report.overall_drop_rate == 0.0
    assert report.overall_degraded_rate == pytest.approx(0.025)


def test_outcomes_must_be_disjoint():
    with pytest.raises(TokenDropError):
        rec(Dimension.TASK_TYPE, "code", 100, 60, rerouted=30, fallback=20)


def test_empty_slice_is_not_evidence():
    with pytest.raises(TokenDropError):
        rec(Dimension.TASK_TYPE, "code", 0, 0, rerouted=0, fallback=0)


def test_duplicate_slices_rejected():
    with pytest.raises(TokenDropError):
        case(slices=healthy() + healthy()[:1])


def test_no_slices_rejected():
    with pytest.raises(TokenDropError):
        DropCase(run_id="x", slices=())


def test_empty_baseline_rejected():
    with pytest.raises(TokenDropError):
        case(base=())


def test_thresholds_validated():
    with pytest.raises(TokenDropError):
        Thresholds(max_drop_rate=0.0)
    with pytest.raises(TokenDropError):
        Thresholds(min_tokens_per_slice=0)
    with pytest.raises(TokenDropError):
        Thresholds(latency_degradation_ratio=0.5)


def test_output_metrics_validated():
    with pytest.raises(TokenDropError):
        replace(HEALTHY, factual_accuracy=1.5)
    with pytest.raises(TokenDropError):
        replace(HEALTHY, latency_ms=-1.0)


def _case_json(**overrides):
    def slice_json(r):
        return {
            "dimension": r.dimension.value,
            "slice": r.slice,
            "tokens_total": r.tokens_total,
            "dropped": r.dropped,
            "rerouted": r.rerouted,
            "fallback": r.fallback,
            "output": {
                "factual_accuracy": r.output.factual_accuracy,
                "reasoning_consistency": r.output.reasoning_consistency,
                "hallucination_rate": r.output.hallucination_rate,
                "latency_ms": r.output.latency_ms,
                "completion_quality": r.output.completion_quality,
            },
        }

    payload = {
        "run_id": "moe-json",
        "slices": [slice_json(r) for r in healthy()],
        "baseline_slices": [slice_json(r) for r in baseline()],
    }
    payload.update(overrides)
    return json.dumps(payload)


def test_case_from_json_round_trip_passes():
    report = audit_case(case_from_json(_case_json()))
    assert report.verdict is Verdict.PASS


def test_json_unknown_key_rejected():
    with pytest.raises(TokenDropError):
        case_from_json(_case_json(surprise=True))


def test_json_missing_output_metric_rejected():
    payload = json.loads(_case_json())
    del payload["slices"][0]["output"]["hallucination_rate"]
    with pytest.raises(TokenDropError):
        case_from_json(json.dumps(payload))


def test_json_unknown_dimension_rejected():
    payload = json.loads(_case_json())
    payload["slices"][0]["dimension"] = "expert_id"
    with pytest.raises(TokenDropError):
        case_from_json(json.dumps(payload))


def test_json_bool_count_rejected():
    payload = json.loads(_case_json())
    payload["slices"][0]["dropped"] = True
    with pytest.raises(TokenDropError):
        case_from_json(json.dumps(payload))


def test_json_float_count_rejected():
    payload = json.loads(_case_json())
    payload["slices"][0]["dropped"] = 30.5
    with pytest.raises(TokenDropError):
        case_from_json(json.dumps(payload))


def test_json_non_finite_rejected():
    with pytest.raises(TokenDropError):
        case_from_json('{"run_id": "x", "slices": [], "thresholds": '
                       '{"max_drop_rate": NaN}}')


def test_json_missing_run_id_rejected():
    payload = json.loads(_case_json())
    del payload["run_id"]
    with pytest.raises(TokenDropError):
        case_from_json(json.dumps(payload))


def test_json_threshold_override_binds():
    payload = json.loads(_case_json())
    payload["thresholds"] = {"max_drop_rate": 0.005}
    report = audit_case(case_from_json(json.dumps(payload)))
    assert report.verdict is Verdict.FAIL
