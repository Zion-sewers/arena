"""Tests for the proxy-validity suite (arena#70).

Every behavior change ships with an adversarial test: the tests below
pin the ways a proxy sensor must be refused a gate (unknown rate,
agreement hiding false passes, abstain-all, fail-all, one collapsed
failure mode, synthetic labels, forged reports), not only the happy
path. No mocks: hand-built labeled cases and recorded readings only.
"""

from __future__ import annotations

import pytest
from hypothesis import given, settings
from hypothesis import strategies as st

from agenteval_bench.proxy_validity import (
    FailureModeReport,
    HumanLabel,
    LabeledCase,
    LabelOrigin,
    ProxyValidityPolicy,
    SensorKind,
    SensorNotGateableError,
    SensorReading,
    SensorReport,
    SensorSpec,
    SensorStatus,
    SensorVerdict,
    default_proxy_validity_policy,
    evaluate_sensor,
    evaluate_suite,
    render_suite_summary,
    require_sensor_may_gate,
    sensor_may_gate,
)

SILENCE = SensorSpec(
    name="trailing-silence",
    kind=SensorKind.SILENCE_DETECTOR,
    phenomenon="the final phoneme survived",
    measures="trailing silence duration after the word",
    blind_spots=("clipped final phoneme",),
)
TRANSCRIPTION = SensorSpec(
    name="transcription-check",
    kind=SensorKind.TRANSCRIPTION_CHECK,
    phenomenon="the utterance sounds right to a human listener",
    measures="transcript text equality",
    blind_spots=("clipped_final_phoneme", "cut_breath"),
)
MOS = SensorSpec(
    name="mos-predictor",
    kind=SensorKind.MOS_PREDICTOR,
    phenomenon="human perceptual quality",
    measures="predicted mean opinion score",
    blind_spots=("clipped_final_phoneme", "cut_breath"),
)


def _cases(
    failures: dict[str, int],
    passes: int,
    origin: LabelOrigin = LabelOrigin.HUMAN,
) -> list[LabeledCase]:
    cases: list[LabeledCase] = []
    for mode, count in failures.items():
        for index in range(count):
            cases.append(
                LabeledCase(
                    case_id=f"fail-{mode}-{index}",
                    human_label=HumanLabel.FAIL,
                    label_reason="human listener heard the failure",
                    failure_mode=mode,
                    label_origin=origin,
                )
            )
    for index in range(passes):
        cases.append(
            LabeledCase(
                case_id=f"pass-{index}",
                human_label=HumanLabel.PASS,
                label_reason="human listener accepted the case",
                label_origin=origin,
            )
        )
    return cases


def _readings(
    cases: list[LabeledCase],
    *,
    false_pass_modes: dict[str, int] | None = None,
    false_fails: int = 0,
    abstain_failures: int = 0,
    default_failure: SensorVerdict = SensorVerdict.FAIL,
    default_pass: SensorVerdict = SensorVerdict.PASS,
) -> list[SensorReading]:
    """Readings with exact false-pass counts per failure mode."""
    remaining = dict(false_pass_modes or {})
    readings: list[SensorReading] = []
    fails_left = false_fails
    abstains_left = abstain_failures
    for case in cases:
        if case.human_label is HumanLabel.FAIL:
            mode = case.failure_mode or ""
            if remaining.get(mode, 0) > 0:
                remaining[mode] -= 1
                verdict = SensorVerdict.PASS
            elif abstains_left > 0:
                abstains_left -= 1
                verdict = SensorVerdict.ABSTAIN
            else:
                verdict = default_failure
        elif fails_left > 0:
            fails_left -= 1
            verdict = SensorVerdict.FAIL
        else:
            verdict = default_pass
        readings.append(SensorReading(case.case_id, verdict))
    return readings


def _clean_report() -> SensorReport:
    cases = _cases({"clipped_final_phoneme": 40, "cut_breath": 40}, passes=40)
    return evaluate_sensor(SILENCE, cases, _readings(cases, false_fails=1))


# ------------------------------------------------------------- happy path


def test_clean_sensor_is_gateable_with_measured_zero_false_pass() -> None:
    report = _clean_report()
    assert report.status is SensorStatus.GATEABLE
    assert report.false_pass_rate == 0.0
    assert report.false_pass_interval is not None
    assert report.false_pass_interval[1] <= 0.10
    assert sensor_may_gate(report) is True
    assert require_sensor_may_gate(report) is report
    assert {mode.failure_mode for mode in report.modes} == {
        "clipped_final_phoneme",
        "cut_breath",
    }


def test_gateable_sensor_never_replaces_human_labels() -> None:
    report = _clean_report()
    assert report.may_replace_human_labels is False
    assert report.to_dict()["may_replace_human_labels"] is False


# ------------------------------------------------- unknown cannot gate


def test_no_human_failure_cases_is_unknown_not_zero() -> None:
    cases = _cases({}, passes=40)
    report = evaluate_sensor(MOS, cases, _readings(cases))
    assert report.status is SensorStatus.UNKNOWN
    assert report.false_pass_rate is None
    assert report.false_pass_interval is None
    assert sensor_may_gate(report) is False
    with pytest.raises(SensorNotGateableError, match="unknown"):
        require_sensor_may_gate(report)


def test_small_n_perfect_detection_is_still_unknown() -> None:
    # 5/5 failures caught is a point estimate of 0.0 false passes with
    # a Wilson upper bound near 0.43. It proves almost nothing.
    cases = _cases({"clipped_final_phoneme": 5}, passes=40)
    report = evaluate_sensor(SILENCE, cases, _readings(cases))
    assert report.false_pass_rate == 0.0
    assert report.status is SensorStatus.UNKNOWN
    assert sensor_may_gate(report) is False


def test_synthetic_labels_measure_nothing() -> None:
    cases = _cases(
        {"clipped_final_phoneme": 80}, passes=40, origin=LabelOrigin.SYNTHETIC
    )
    report = evaluate_sensor(SILENCE, cases, _readings(cases))
    assert report.status is SensorStatus.UNKNOWN
    assert report.failure_cases == 0
    assert report.excluded_non_human_cases == 120
    assert sensor_may_gate(report) is False


def test_unmeasured_failure_mode_blocks_the_gate() -> None:
    # One mode measured clean, a second mode present but thin: the
    # sensor is unmeasured exactly where it might be blind.
    cases = _cases({"clipped_final_phoneme": 80, "cut_breath": 3}, passes=40)
    report = evaluate_sensor(SILENCE, cases, _readings(cases))
    assert report.status is SensorStatus.UNKNOWN
    assert any("cut_breath" in reason for reason in report.reasons)


def test_no_pass_cases_is_unknown_utility() -> None:
    cases = _cases({"clipped_final_phoneme": 80}, passes=0)
    report = evaluate_sensor(SILENCE, cases, _readings(cases))
    assert report.status is SensorStatus.UNKNOWN
    assert report.false_fail_rate is None


# ------------------------------------------- measured and refuted


def test_agreement_trap_pass_everything_is_refuted() -> None:
    # 950 human-pass + 50 human-failure cases, sensor passes all:
    # 95% agreement, 100% false-pass. Agreement must not gate this.
    cases = _cases({"clipped_final_phoneme": 50}, passes=950)
    readings = _readings(cases, false_pass_modes={"clipped_final_phoneme": 50})
    report = evaluate_sensor(SILENCE, cases, readings)
    assert report.false_pass_rate == 1.0
    assert report.status is SensorStatus.NOT_GATEABLE
    assert sensor_may_gate(report) is False


def test_silence_detector_clipped_phoneme_example() -> None:
    # The issue's example: trailing silence cannot see the clipped
    # final phoneme, so most such failures pass the sensor.
    cases = _cases({"clipped_final_phoneme": 40, "cut_breath": 40}, passes=40)
    readings = _readings(cases, false_pass_modes={"clipped_final_phoneme": 32})
    report = evaluate_sensor(SILENCE, cases, readings)
    assert report.status is SensorStatus.NOT_GATEABLE
    mode = next(m for m in report.modes if m.failure_mode == "clipped_final_phoneme")
    assert mode.false_pass_rate == pytest.approx(0.8)


def test_one_collapsed_mode_hides_behind_clean_aggregate() -> None:
    # Aggregate false-pass upper bound clears 0.10 (20/440), but one
    # mode false-passes half its cases. Per-mode reporting refuses it.
    cases = _cases({"clean_mode": 400, "collapsed_mode": 40}, passes=40)
    readings = _readings(cases, false_pass_modes={"collapsed_mode": 20})
    spec = SensorSpec(
        name="aggregate-hider",
        kind=SensorKind.GENERIC_PROXY,
        phenomenon="p",
        measures="m",
    )
    report = evaluate_sensor(spec, cases, readings)
    assert report.false_pass_interval is not None
    assert report.false_pass_interval[1] <= 0.10
    assert report.status is SensorStatus.NOT_GATEABLE
    assert any("collapsed_mode" in reason for reason in report.reasons)


def test_abstain_on_every_failure_detects_nothing() -> None:
    cases = _cases({"clipped_final_phoneme": 80}, passes=40)
    readings = _readings(cases, abstain_failures=80)
    report = evaluate_sensor(SILENCE, cases, readings)
    assert report.false_pass_rate == 0.0
    assert report.status is SensorStatus.NOT_GATEABLE


def test_fail_everything_is_useless_not_gateable() -> None:
    cases = _cases({"clipped_final_phoneme": 80}, passes=40)
    readings = _readings(cases, false_fails=40)
    report = evaluate_sensor(SILENCE, cases, readings)
    assert report.false_pass_rate == 0.0
    assert report.false_fail_rate == 1.0
    assert report.status is SensorStatus.NOT_GATEABLE


def test_stricter_policy_refuses_a_default_gateable_sensor() -> None:
    cases = _cases({"clipped_final_phoneme": 40, "cut_breath": 40}, passes=40)
    policy = ProxyValidityPolicy(max_false_pass_upper=0.01)
    report = evaluate_sensor(SILENCE, cases, _readings(cases), policy)
    assert report.status is SensorStatus.NOT_GATEABLE


# ------------------------------------------------------- suite shape


def test_suite_measures_every_sensor_and_reports_each() -> None:
    cases = _cases({"clipped_final_phoneme": 40, "cut_breath": 40}, passes=40)
    suite = evaluate_suite(
        [SILENCE, TRANSCRIPTION, MOS],
        cases,
        {
            SILENCE.name: _readings(
                cases, false_pass_modes={"clipped_final_phoneme": 32}
            ),
            TRANSCRIPTION.name: _readings(cases, false_fails=1),
            MOS.name: _readings(cases, abstain_failures=80),
        },
    )
    by_name = {report.sensor: report for report in suite.reports}
    assert by_name[SILENCE.name].status is SensorStatus.NOT_GATEABLE
    assert by_name[TRANSCRIPTION.name].status is SensorStatus.GATEABLE
    assert by_name[MOS.name].status is SensorStatus.NOT_GATEABLE
    assert suite.gateable_sensors == (TRANSCRIPTION.name,)
    assert suite.unknown_sensors == ()
    summary = render_suite_summary(suite)
    assert "may_replace_human_labels=False" in summary
    assert suite.to_dict()["sensors"]


def test_suite_refuses_a_missing_sensor() -> None:
    cases = _cases({"clipped_final_phoneme": 40}, passes=40)
    with pytest.raises(ValueError, match="missing"):
        evaluate_suite([SILENCE, MOS], cases, {SILENCE.name: _readings(cases)})


def test_suite_refuses_undeclared_sensor_readings() -> None:
    cases = _cases({"clipped_final_phoneme": 40}, passes=40)
    with pytest.raises(ValueError, match="undeclared"):
        evaluate_suite(
            [SILENCE],
            cases,
            {SILENCE.name: _readings(cases), "ghost": _readings(cases)},
        )


def test_suite_refuses_duplicate_sensors_and_empty_suite() -> None:
    cases = _cases({"clipped_final_phoneme": 40}, passes=40)
    with pytest.raises(ValueError, match="duplicate"):
        evaluate_suite([SILENCE, SILENCE], cases, {SILENCE.name: _readings(cases)})
    with pytest.raises(ValueError, match="at least one sensor"):
        evaluate_suite([], cases, {})


def test_readings_must_cover_every_case_exactly_once() -> None:
    cases = _cases({"clipped_final_phoneme": 40}, passes=40)
    readings = _readings(cases)
    with pytest.raises(ValueError, match="missing"):
        evaluate_sensor(SILENCE, cases, readings[:-1])
    with pytest.raises(ValueError, match="duplicate"):
        evaluate_sensor(SILENCE, cases, [*readings, readings[0]])
    with pytest.raises(ValueError, match="unknown"):
        evaluate_sensor(
            SILENCE, cases, [*readings, SensorReading("ghost", SensorVerdict.PASS)]
        )


def test_duplicate_case_ids_refused() -> None:
    cases = _cases({"clipped_final_phoneme": 40}, passes=40)
    with pytest.raises(ValueError, match="duplicate case_id"):
        evaluate_sensor(SILENCE, [*cases, cases[0]], _readings(cases))


# ------------------------------------------------------- forged records


def test_forged_gateable_report_is_refused_at_construction() -> None:
    # Claiming GATEABLE on counts that earn UNKNOWN must raise before
    # the record can reach the gate.
    with pytest.raises(ValueError, match="does not match its evidence"):
        SensorReport(
            sensor="forged",
            kind=SensorKind.GENERIC_PROXY,
            phenomenon="p",
            measures="m",
            blind_spots=(),
            status=SensorStatus.GATEABLE,
            failure_cases=5,
            false_passes=0,
            abstains_on_failure=0,
            pass_cases=40,
            false_fails=0,
            abstains_on_pass=0,
            excluded_non_human_cases=0,
            modes=(FailureModeReport("mode", 5, 0),),
            reasons=("trust me",),
            policy=default_proxy_validity_policy(),
        )


def test_report_mode_counts_must_sum_to_totals() -> None:
    with pytest.raises(ValueError, match="do not sum"):
        SensorReport(
            sensor="forged",
            kind=SensorKind.GENERIC_PROXY,
            phenomenon="p",
            measures="m",
            blind_spots=(),
            status=SensorStatus.UNKNOWN,
            failure_cases=80,
            false_passes=0,
            abstains_on_failure=0,
            pass_cases=40,
            false_fails=0,
            abstains_on_pass=0,
            excluded_non_human_cases=0,
            modes=(FailureModeReport("mode", 40, 0),),
            reasons=("half the modes",),
            policy=default_proxy_validity_policy(),
        )


# ------------------------------------------------------- boundary types


def test_mos_predictor_must_declare_blind_spots() -> None:
    with pytest.raises(ValueError, match="blind spots"):
        SensorSpec(
            name="bare-mos",
            kind=SensorKind.MOS_PREDICTOR,
            phenomenon="human perceptual quality",
            measures="predicted score",
        )


def test_failure_case_needs_a_mode_and_pass_case_forbids_one() -> None:
    with pytest.raises(ValueError, match="failure_mode"):
        LabeledCase("c1", HumanLabel.FAIL, "heard it")
    with pytest.raises(ValueError, match="no failure_mode"):
        LabeledCase("c2", HumanLabel.PASS, "fine", failure_mode="mode")


def test_stringly_typed_verdicts_and_labels_refused() -> None:
    with pytest.raises(TypeError, match="SensorVerdict"):
        SensorReading("c1", "pass")  # type: ignore[arg-type]
    with pytest.raises(TypeError, match="HumanLabel"):
        LabeledCase("c1", "fail", "heard it", failure_mode="mode")  # type: ignore[arg-type]


def test_bool_is_not_a_policy_number() -> None:
    with pytest.raises(TypeError, match="must be a number"):
        ProxyValidityPolicy(max_false_pass_upper=True)  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="int >= 1"):
        ProxyValidityPolicy(min_failure_cases=True)  # type: ignore[arg-type]


# ------------------------------------------------------------- properties


@settings(max_examples=60, deadline=None)
@given(
    failures=st.integers(min_value=0, max_value=120),
    false_passes=st.integers(min_value=0, max_value=120),
    passes=st.integers(min_value=0, max_value=120),
)
def test_false_pass_rate_and_interval_are_coherent(
    failures: int, false_passes: int, passes: int
) -> None:
    false_passes = min(false_passes, failures)
    cases = _cases({"mode": failures} if failures else {}, passes=passes)
    readings = _readings(cases, false_pass_modes={"mode": false_passes})
    report = evaluate_sensor(SILENCE, cases, readings)
    if failures == 0:
        assert report.false_pass_rate is None
        assert report.status is SensorStatus.UNKNOWN
        return
    assert report.false_pass_rate == pytest.approx(false_passes / failures)
    interval = report.false_pass_interval
    assert interval is not None
    assert interval[0] - 1e-9 <= report.false_pass_rate <= interval[1] + 1e-9
    if report.may_gate:
        assert interval[1] <= report.policy.max_false_pass_upper


@settings(max_examples=40, deadline=None)
@given(extra_false_passes=st.integers(min_value=0, max_value=80))
def test_more_false_passes_never_earns_the_gate(extra_false_passes: int) -> None:
    # Monotonicity: flipping failure verdicts from FAIL to PASS can
    # only move a sensor away from gateable, never toward it.
    cases = _cases({"clipped_final_phoneme": 80}, passes=40)
    base = evaluate_sensor(SILENCE, cases, _readings(cases))
    worse = evaluate_sensor(
        SILENCE,
        cases,
        _readings(
            cases, false_pass_modes={"clipped_final_phoneme": extra_false_passes}
        ),
    )
    assert base.may_gate is True
    assert worse.false_passes == extra_false_passes
    if extra_false_passes >= 10:
        assert worse.may_gate is False
    if extra_false_passes > 0:
        assert worse.false_pass_rate is not None
        assert base.false_pass_rate is not None
        assert worse.false_pass_rate > base.false_pass_rate


def test_lax_policy_is_refused_at_construction() -> None:
    # The gate cannot be laundered through a caller-chosen policy:
    # stricter is allowed, laxer than the canonical floor is not.
    with pytest.raises(ValueError, match="canonical floor"):
        ProxyValidityPolicy(max_false_pass_upper=1.0)
    with pytest.raises(ValueError, match="canonical floor"):
        ProxyValidityPolicy(min_failure_cases=1)
    with pytest.raises(ValueError, match="canonical floor"):
        ProxyValidityPolicy(min_cases_per_failure_mode=10)
    ProxyValidityPolicy(max_false_pass_upper=0.01, min_failure_cases=200)


def test_abstain_on_every_pass_case_never_passes_anything() -> None:
    cases = _cases({"clipped_final_phoneme": 80}, passes=40)
    readings = _readings(cases, default_pass=SensorVerdict.ABSTAIN)
    report = evaluate_sensor(SILENCE, cases, readings)
    assert report.false_pass_rate == 0.0
    assert report.status is SensorStatus.NOT_GATEABLE
    assert sensor_may_gate(report) is False


def test_declared_blind_spot_without_failure_cases_is_unknown() -> None:
    # A sensor measured everywhere except where it declares blindness
    # is unmeasured exactly where it matters.
    spec = SensorSpec(
        name="warmth-blind",
        kind=SensorKind.TRANSCRIPTION_CHECK,
        phenomenon="the utterance sounds right",
        measures="transcript text equality",
        blind_spots=("emphasis", "warmth", "breathiness"),
    )
    cases = _cases({"clipped_final_phoneme": 80}, passes=40)
    report = evaluate_sensor(spec, cases, _readings(cases))
    assert report.status is SensorStatus.UNKNOWN
    assert any("blind spot" in reason for reason in report.reasons)


def test_serialized_report_carries_policy_and_spec() -> None:
    payload = _clean_report().to_dict()
    assert payload["policy"]["max_false_pass_upper"] == 0.10
    assert payload["phenomenon"]
    assert payload["measures"]
    assert payload["blind_spots"] == ["clipped final phoneme"]


def test_mixed_human_and_model_labels_count_human_only() -> None:
    human = _cases({"clipped_final_phoneme": 80}, passes=40)
    model = _cases(
        {"clipped_final_phoneme": 10}, passes=0, origin=LabelOrigin.MODEL
    )
    model = [
        LabeledCase(
            case_id=f"model-{case.case_id}",
            human_label=case.human_label,
            label_reason=case.label_reason,
            failure_mode=case.failure_mode,
            label_origin=case.label_origin,
        )
        for case in model
    ]
    cases = [*human, *model]
    report = evaluate_sensor(SILENCE, cases, _readings(cases))
    assert report.failure_cases == 80
    assert report.excluded_non_human_cases == 10
    assert report.status is SensorStatus.GATEABLE
