"""Seeded demo of the proxy-validity suite (arena#70).

Three candidate sensors against the same human-labeled cases:

- a trailing-silence detector that cannot see a clipped final
  phoneme: measured, false-passes most clipped cases, NOT_GATEABLE;
- a transcription check measured clean on both failure modes:
  GATEABLE, and still never a replacement for human labels;
- an MOS predictor with no human-labeled failure cases supplied:
  false-pass rate UNKNOWN, and the gate refuses it by name.

Plus the agreement trap: a sensor that passes everything agrees 95%
on a pass-heavy set and false-passes 100% of failures.

The labels and readings here are recorded literals showing what the
mechanism does; a real suite supplies human labels and recorded
sensor verdicts from its own evaluation runs.
"""

from __future__ import annotations

from agenteval_bench.proxy_validity import (
    HumanLabel,
    LabeledCase,
    SensorKind,
    SensorNotGateableError,
    SensorReading,
    SensorSpec,
    SensorStatus,
    SensorVerdict,
    evaluate_sensor,
    evaluate_suite,
    render_suite_summary,
    require_sensor_may_gate,
)


def _cases() -> list[LabeledCase]:
    cases: list[LabeledCase] = []
    for mode in ("clipped_final_phoneme", "cut_breath"):
        for index in range(40):
            cases.append(
                LabeledCase(
                    case_id=f"fail-{mode}-{index}",
                    human_label=HumanLabel.FAIL,
                    label_reason="human listener heard the failure",
                    failure_mode=mode,
                )
            )
    for index in range(40):
        cases.append(
            LabeledCase(
                case_id=f"pass-{index}",
                human_label=HumanLabel.PASS,
                label_reason="human listener accepted the case",
            )
        )
    return cases


def _readings(
    cases: list[LabeledCase], false_pass_modes: dict[str, int]
) -> list[SensorReading]:
    remaining = dict(false_pass_modes)
    readings: list[SensorReading] = []
    for case in cases:
        if case.human_label is HumanLabel.FAIL:
            mode = case.failure_mode or ""
            if remaining.get(mode, 0) > 0:
                remaining[mode] -= 1
                verdict = SensorVerdict.PASS
            else:
                verdict = SensorVerdict.FAIL
        else:
            verdict = SensorVerdict.PASS
        readings.append(SensorReading(case.case_id, verdict))
    return readings


def main() -> None:
    cases = _cases()
    silence = SensorSpec(
        name="trailing-silence",
        kind=SensorKind.SILENCE_DETECTOR,
        phenomenon="the final phoneme survived",
        measures="trailing silence duration after the word",
        blind_spots=("clipped final phoneme",),
    )
    transcription = SensorSpec(
        name="transcription-check",
        kind=SensorKind.TRANSCRIPTION_CHECK,
        phenomenon="the utterance sounds right to a human listener",
        measures="transcript text equality",
        blind_spots=("clipped_final_phoneme", "cut_breath"),
    )
    mos = SensorSpec(
        name="mos-predictor",
        kind=SensorKind.MOS_PREDICTOR,
        phenomenon="human perceptual quality",
        measures="predicted mean opinion score",
        blind_spots=("clipped_final_phoneme", "cut_breath"),
    )
    suite = evaluate_suite(
        [silence, transcription],
        cases,
        {
            silence.name: _readings(cases, {"clipped_final_phoneme": 32}),
            transcription.name: _readings(cases, {}),
        },
    )
    print(render_suite_summary(suite))
    by_name = {report.sensor: report for report in suite.reports}
    assert by_name[silence.name].status is SensorStatus.NOT_GATEABLE
    assert by_name[transcription.name].status is SensorStatus.GATEABLE
    assert by_name[transcription.name].may_replace_human_labels is False

    # The MOS predictor arrives with vendor claims and pass cases only:
    # no human-labeled failure cases, so its rate is unknown and the
    # gate refuses it. A proxy is a candidate, never proof.
    pass_only = [case for case in cases if case.human_label is HumanLabel.PASS]
    mos_report = evaluate_sensor(mos, pass_only, _readings(pass_only, {}))
    print(
        f"{mos.name}: status={mos_report.status.value} "
        f"false_pass_rate={mos_report.false_pass_rate}"
    )
    assert mos_report.status is SensorStatus.UNKNOWN
    assert mos_report.false_pass_rate is None
    try:
        require_sensor_may_gate(mos_report)
    except SensorNotGateableError as error:
        print(f"gate refused as required: {error}")
    else:  # pragma: no cover - the demo must fail loudly if this flips
        raise AssertionError("an unknown false-pass rate gated a verdict")

    # The agreement trap: pass everything on a pass-heavy set.
    trap_cases = [
        LabeledCase(
            case_id=f"trap-fail-{index}",
            human_label=HumanLabel.FAIL,
            label_reason="human listener heard the failure",
            failure_mode="clipped_final_phoneme",
        )
        for index in range(50)
    ] + [
        LabeledCase(
            case_id=f"trap-pass-{index}",
            human_label=HumanLabel.PASS,
            label_reason="human listener accepted the case",
        )
        for index in range(950)
    ]
    trap = evaluate_sensor(
        silence, trap_cases, _readings(trap_cases, {"clipped_final_phoneme": 50})
    )
    print(
        f"agreement trap: agreement=0.950 false_pass_rate="
        f"{trap.false_pass_rate} status={trap.status.value}"
    )
    assert trap.false_pass_rate == 1.0
    assert trap.status is SensorStatus.NOT_GATEABLE
    print("proxy-validity demo ok")


if __name__ == "__main__":
    main()
