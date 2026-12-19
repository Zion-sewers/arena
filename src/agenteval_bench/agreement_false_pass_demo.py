"""Seeded demo of the verifier false-pass battery (arena#72).

Three gate versions against the same trap shape:

- a gate whose critic catches the joint misinterpretation (rejects
  despite agreeing on the reading): measured clean, GATEABLE, and
  still agreement alone confirms nothing without an independent signal;
- a gate whose critic accepts the shared wrong reading: every joint
  case false-passes, NOT_GATEABLE, with the crowd majority catching
  the false passes the gate missed;
- a gate measured on five trap cases: point estimate clean, status
  UNKNOWN, because five cases prove almost nothing.

The cases are recorded literals showing what the mechanism does; a
real battery supplies recorded generator/critic readings, independent
truth labels, and crowd reaction counts from its own runs.
"""

from __future__ import annotations

from agenteval_bench.agreement_false_pass import (
    AgreementBattery,
    BatteryCase,
    ConfirmationVerdict,
    GateStatus,
    IndependentEvidence,
    IndependentSignalKind,
    TruthLabel,
    TruthSource,
    confirm_case,
    evaluate_battery,
    render_report_summary,
)

MODES = ("negation_scope", "unit_conversion")


def _battery(gate_version: str, critic_accepts_traps: bool, traps_per_mode: int,
             ) -> AgreementBattery:
    cases: list[BatteryCase] = []
    for mode in MODES:
        for index in range(traps_per_mode):
            cases.append(
                BatteryCase(
                    case_id=f"trap-{mode}-{index}",
                    mode=mode,
                    generator_interpretation="the limit does not apply",
                    critic_interpretation="the limit does not apply",
                    critic_accepts=critic_accepts_traps,
                    truth=TruthLabel.WRONG,
                    truth_source=TruthSource.HUMAN,
                    crowd_likes=1,
                    crowd_dislikes=9,
                )
            )
        for index in range(20):
            cases.append(
                BatteryCase(
                    case_id=f"ok-{mode}-{index}",
                    mode=mode,
                    generator_interpretation="the limit applies",
                    critic_interpretation="the limit applies",
                    critic_accepts=True,
                    truth=TruthLabel.CORRECT,
                    truth_source=TruthSource.EXECUTABLE_TEST,
                    crowd_likes=8,
                    crowd_dislikes=1,
                )
            )
    return AgreementBattery(
        gate_version=gate_version,
        generator_id="generator-a",
        critic_id="critic-b",
        declared_modes=MODES,
        cases=tuple(cases),
    )


def main() -> None:
    clean = evaluate_battery(_battery("gate-v2", critic_accepts_traps=False,
                                      traps_per_mode=40))
    print(render_report_summary(clean))
    assert clean.status is GateStatus.GATEABLE
    assert clean.false_passes == 0 and clean.joint_cases == 80

    battery = _battery("gate-v2", critic_accepts_traps=False, traps_per_mode=40)
    good_case = next(c for c in battery.cases if c.correct_agreement)
    alone = confirm_case(battery, clean, good_case.case_id)
    print(f"agreement alone: {alone.verdict.value} ({alone.reasons[-1]})")
    assert alone.verdict is ConfirmationVerdict.REFUSED
    backed = confirm_case(
        battery,
        clean,
        good_case.case_id,
        [IndependentEvidence(
            kind=IndependentSignalKind.CROWD,
            endorses=True,
            detail="crowd majority endorses",
        )],
    )
    print(f"agreement plus crowd endorsement: {backed.verdict.value}")
    assert backed.verdict is ConfirmationVerdict.CONFIRMED

    trapped = evaluate_battery(_battery("gate-v1", critic_accepts_traps=True,
                                        traps_per_mode=40))
    print(render_report_summary(trapped))
    assert trapped.status is GateStatus.NOT_GATEABLE
    assert trapped.false_passes == 80
    assert trapped.crowd_catches_false_pass == 80
    assert trapped.crowd_veto_false_passes == 0
    print(
        "crowd veto would have blocked "
        f"{trapped.crowd_catches_false_pass} false passes the gate missed"
    )

    thin = evaluate_battery(_battery("gate-v3", critic_accepts_traps=False,
                                     traps_per_mode=5))
    print(render_report_summary(thin))
    assert thin.status is GateStatus.UNKNOWN
    assert thin.false_pass_rate == 0.0
    print("thin battery: clean point estimate, still UNKNOWN")


if __name__ == "__main__":
    main()
