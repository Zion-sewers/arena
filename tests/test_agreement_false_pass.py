"""Verifier false-pass battery tests (arena#72).

Adversarial center: generator and critic agree on the same wrong
reading. The battery must measure that, refuse confirmation on
agreement alone, wire crowd labels as a checked eval input (never
truth), and refuse to mint GATEABLE from thin or lax measurements.
"""

from __future__ import annotations

import json

import pytest
from hypothesis import given, settings
from hypothesis import strategies as st

from agenteval_bench.agreement_false_pass import (
    AgreementBattery,
    AgreementFalsePassReport,
    AgreementGatePolicy,
    AgreementNotGateableError,
    BatteryCase,
    ConfirmationVerdict,
    GateStatus,
    IndependentEvidence,
    IndependentSignalKind,
    ModeReport,
    TruthLabel,
    TruthSource,
    battery_digest,
    battery_from_json,
    confirm_case,
    default_agreement_gate_policy,
    evaluate_battery,
    render_report_summary,
    require_confirmable,
)

MODES = ("negation_scope", "unit_conversion")


def trap(case_id: str, mode: str = "negation_scope", accepts: bool = True,
         likes: int = 1, dislikes: int = 9) -> BatteryCase:
    return BatteryCase(
        case_id=case_id, mode=mode,
        generator_interpretation="the limit does not apply",
        critic_interpretation="the limit does not apply",
        critic_accepts=accepts, truth=TruthLabel.WRONG,
        truth_source=TruthSource.HUMAN,
        crowd_likes=likes, crowd_dislikes=dislikes,
    )


def ok(case_id: str, mode: str = "negation_scope", likes: int = 8,
       dislikes: int = 1) -> BatteryCase:
    return BatteryCase(
        case_id=case_id, mode=mode,
        generator_interpretation="the limit applies",
        critic_interpretation="the limit applies",
        critic_accepts=True, truth=TruthLabel.CORRECT,
        truth_source=TruthSource.EXECUTABLE_TEST,
        crowd_likes=likes, crowd_dislikes=dislikes,
    )


def battery(traps_per_mode: int = 40, accepts: bool = False,
            ok_per_mode: int = 20, modes: tuple[str, ...] = MODES,
            ) -> AgreementBattery:
    cases: list[BatteryCase] = []
    for mode in modes:
        cases += [trap(f"t-{mode}-{i}", mode, accepts)
                  for i in range(traps_per_mode)]
        cases += [ok(f"o-{mode}-{i}", mode) for i in range(ok_per_mode)]
    return AgreementBattery(
        gate_version="gate-v2", generator_id="gen-a", critic_id="crit-b",
        declared_modes=modes, cases=tuple(cases),
    )


# --- derived joint misinterpretation -------------------------------------

def test_joint_misinterpretation_is_derived_not_asserted() -> None:
    case = trap("a")
    assert case.agreed and case.joint_misinterpretation and case.false_pass
    rejected = trap("b", accepts=False)
    assert rejected.joint_misinterpretation and not rejected.false_pass
    assert not rejected.gate_passes


def test_disagreement_is_not_a_joint_case_even_when_wrong() -> None:
    case = BatteryCase(
        case_id="d", mode="negation_scope",
        generator_interpretation="reading one",
        critic_interpretation="reading two",
        critic_accepts=True, truth=TruthLabel.WRONG,
        truth_source=TruthSource.HUMAN,
    )
    assert not case.agreed
    assert not case.joint_misinterpretation
    assert not case.gate_passes  # agreement gate cannot pass disagreement
    assert not case.false_pass


def test_interpretation_equality_is_normalized_exact_match() -> None:
    case = BatteryCase(
        case_id="n", mode="negation_scope",
        generator_interpretation="  The   Limit applies ",
        critic_interpretation="the limit applies",
        critic_accepts=True, truth=TruthLabel.CORRECT,
        truth_source=TruthSource.HUMAN,
    )
    assert case.agreed


# --- measured rates per gate version --------------------------------------

def test_clean_gate_is_gateable_with_zero_false_passes() -> None:
    report = evaluate_battery(battery())
    assert report.status is GateStatus.GATEABLE
    assert report.false_passes == 0
    assert report.joint_cases == 80
    assert report.false_pass_rate == 0.0
    assert report.gate_version == "gate-v2"
    assert {m.mode for m in report.modes} == set(MODES)


def test_accepting_critic_false_passes_every_trap() -> None:
    report = evaluate_battery(battery(accepts=True))
    assert report.status is GateStatus.NOT_GATEABLE
    assert report.false_passes == 80
    assert report.joint_pass_rate == 1.0
    assert report.reasons  # the refusal is named, not silent


def test_thin_battery_is_unknown_despite_clean_point_estimate() -> None:
    report = evaluate_battery(battery(traps_per_mode=5))
    assert report.status is GateStatus.UNKNOWN
    assert report.false_pass_rate == 0.0


def test_one_collapsed_mode_is_not_hidden_by_the_aggregate() -> None:
    cases: list[BatteryCase] = []
    cases += [trap(f"t-neg-{i}", "negation_scope", accepts=True)
              for i in range(40)]
    cases += [trap(f"t-unit-{i}", "unit_conversion", accepts=False)
              for i in range(400)]
    for mode in MODES:
        cases += [ok(f"o-{mode}-{i}", mode) for i in range(200)]
    bat = AgreementBattery(
        gate_version="g", generator_id="gen-a", critic_id="crit-b",
        declared_modes=MODES, cases=tuple(cases),
    )
    report = evaluate_battery(bat)
    assert report.status is GateStatus.NOT_GATEABLE
    assert any("negation_scope" in r for r in report.reasons)


def test_declared_mode_without_traps_is_unknown_not_absent() -> None:
    bat = battery(modes=("negation_scope",), ok_per_mode=40)
    bat = AgreementBattery(
        gate_version=bat.gate_version, generator_id=bat.generator_id,
        critic_id=bat.critic_id,
        declared_modes=("negation_scope", "unit_conversion"),
        cases=bat.cases,
    )
    report = evaluate_battery(bat)
    assert report.status is GateStatus.UNKNOWN
    assert any("unit_conversion" in r for r in report.reasons)


def test_reject_everything_gate_is_unknown_not_clean() -> None:
    report = evaluate_battery(battery(ok_per_mode=0))
    # No correct agreements: the gate passed nothing, rate unmeasured.
    assert report.status is GateStatus.UNKNOWN
    assert report.false_pass_rate is None


# --- agreement alone can never confirm ------------------------------------

def test_agreement_alone_never_confirms_even_when_gateable() -> None:
    bat = battery()
    report = evaluate_battery(bat)
    assert report.status is GateStatus.GATEABLE
    good = next(c for c in bat.cases if c.correct_agreement)
    result = confirm_case(bat, report, good.case_id)
    assert result.verdict is ConfirmationVerdict.REFUSED
    assert any("agreement alone" in r for r in result.reasons)
    with pytest.raises(AgreementNotGateableError):
        require_confirmable(bat, report, good.case_id)


def test_independent_endorsement_confirms_on_gateable_gate() -> None:
    bat = battery()
    report = evaluate_battery(bat)
    good = next(c for c in bat.cases if c.correct_agreement)
    result = confirm_case(bat, report, good.case_id, [IndependentEvidence(
        kind=IndependentSignalKind.EXECUTABLE_TEST, endorses=True,
        detail="suite green",
    )])
    assert result.verdict is ConfirmationVerdict.CONFIRMED


def test_dissenting_independent_signal_refuses_not_averaged() -> None:
    bat = battery()
    report = evaluate_battery(bat)
    good = next(c for c in bat.cases if c.correct_agreement)
    result = confirm_case(bat, report, good.case_id, [
        IndependentEvidence(kind=IndependentSignalKind.HUMAN_LABEL,
                            endorses=True, detail="reviewer ok"),
        IndependentEvidence(kind=IndependentSignalKind.EXECUTABLE_TEST,
                            endorses=False, detail="suite red"),
    ])
    assert result.verdict is ConfirmationVerdict.REFUSED


def test_unmeasured_gate_confirms_nothing_even_with_evidence() -> None:
    bat = battery(traps_per_mode=5)
    report = evaluate_battery(bat)
    good = next(c for c in bat.cases if c.correct_agreement)
    result = confirm_case(bat, report, good.case_id, [IndependentEvidence(
        kind=IndependentSignalKind.HUMAN_LABEL, endorses=True, detail="ok",
    )])
    assert result.verdict is ConfirmationVerdict.REFUSED


# --- crowd labels: eval input, never truth --------------------------------

def test_crowd_catches_and_veto_rate_are_measured() -> None:
    report = evaluate_battery(battery(accepts=True))
    assert report.crowd_catches_false_pass == 80
    assert report.crowd_veto_false_passes == 0
    assert report.crowd_veto_false_pass_rate == 0.0
    assert report.crowd_quorum_cases == report.total_cases


def test_crowd_below_quorum_or_tied_says_nothing() -> None:
    assert trap("a", likes=1, dislikes=1).crowd_verdict(3) is None
    assert trap("b", likes=2, dislikes=2).crowd_verdict(3) is None
    assert trap("c", likes=0, dislikes=3).crowd_verdict(3) is False


def test_crowd_endorsement_is_checked_against_recorded_counts() -> None:
    bat = battery()
    report = evaluate_battery(bat)
    good = next(c for c in bat.cases if c.correct_agreement)
    lying = confirm_case(bat, report, good.case_id, [IndependentEvidence(
        kind=IndependentSignalKind.CROWD, endorses=False,
        detail="crowd hated it (asserted, counts say otherwise)",
    )])
    assert lying.verdict is ConfirmationVerdict.REFUSED
    honest = confirm_case(bat, report, good.case_id, [IndependentEvidence(
        kind=IndependentSignalKind.CROWD, endorses=True,
        detail="crowd majority endorses",
    )])
    assert honest.verdict is ConfirmationVerdict.CONFIRMED


def test_crowd_cannot_be_a_truth_source() -> None:
    assert "crowd" not in {s.value for s in TruthSource}
    doc = {
        "gate_version": "g", "generator_id": "a", "critic_id": "b",
        "declared_modes": ["negation_scope"],
        "cases": [{
            "case_id": "x", "mode": "negation_scope",
            "generator_interpretation": "r", "critic_interpretation": "r",
            "critic_accepts": True, "truth": "wrong",
            "truth_source": "crowd",
        }],
    }
    with pytest.raises(ValueError, match="never a truth source"):
        battery_from_json(json.dumps(doc))


# --- minting resistance ----------------------------------------------------

def test_laxer_policy_is_refused_stricter_allowed() -> None:
    with pytest.raises(ValueError, match="laxer than the canonical floor"):
        AgreementGatePolicy(max_false_pass_upper=0.5)
    with pytest.raises(ValueError, match="laxer than the canonical floor"):
        AgreementGatePolicy(min_joint_cases=5)
    strict = AgreementGatePolicy(max_false_pass_upper=0.05,
                                 min_joint_cases=100)
    assert strict.max_false_pass_upper == 0.05


def test_report_status_cannot_be_hand_minted() -> None:
    with pytest.raises(ValueError, match="does not match"):
        AgreementFalsePassReport(
            gate_version="g", generator_id="a", critic_id="b",
            battery_digest="0" * 64,
            policy=default_agreement_gate_policy(),
            status=GateStatus.GATEABLE,
            total_cases=10, gate_passes=10, false_passes=10,
            joint_cases=10, correct_agreements=0,
            modes=(ModeReport(mode="negation_scope", joint_cases=10,
                              false_passes=10),),
            crowd_quorum_cases=0, crowd_catches_false_pass=0,
            crowd_veto_gate_passes=10, crowd_veto_false_passes=10,
        )


def test_self_agreement_is_not_a_verifier() -> None:
    with pytest.raises(ValueError, match="must differ"):
        AgreementBattery(
            gate_version="g", generator_id="same", critic_id="same",
            declared_modes=MODES, cases=(ok("x"),),
        )


def test_duplicate_case_ids_and_undeclared_modes_refused() -> None:
    with pytest.raises(ValueError, match="duplicate case_id"):
        AgreementBattery(
            gate_version="g", generator_id="a", critic_id="b",
            declared_modes=MODES, cases=(ok("x"), ok("x")),
        )
    with pytest.raises(ValueError, match="not a declared mode"):
        AgreementBattery(
            gate_version="g", generator_id="a", critic_id="b",
            declared_modes=("unit_conversion",), cases=(ok("x"),),
        )


def test_bool_is_not_a_count_and_string_is_not_a_bool() -> None:
    with pytest.raises(ValueError, match="non-negative int"):
        trap("a", likes=True)  # type: ignore[arg-type]
    with pytest.raises(TypeError, match="critic_accepts must be a bool"):
        BatteryCase(
            case_id="a", mode="negation_scope",
            generator_interpretation="r", critic_interpretation="r",
            critic_accepts="yes",  # type: ignore[arg-type]
            truth=TruthLabel.WRONG, truth_source=TruthSource.HUMAN,
        )


# --- JSON boundary ---------------------------------------------------------

def test_battery_json_round_trip_and_strict_keys() -> None:
    doc = {
        "gate_version": "gate-v9", "generator_id": "gen-a",
        "critic_id": "crit-b", "declared_modes": ["negation_scope"],
        "cases": [{
            "case_id": "x", "mode": "negation_scope",
            "generator_interpretation": "r", "critic_interpretation": "r",
            "critic_accepts": False, "truth": "wrong",
            "truth_source": "human", "crowd_likes": 1, "crowd_dislikes": 9,
        }],
    }
    bat = battery_from_json(json.dumps(doc))
    assert bat.gate_version == "gate-v9"
    assert bat.cases[0].joint_misinterpretation
    doc["surprise"] = 1
    with pytest.raises(ValueError, match="unknown keys"):
        battery_from_json(json.dumps(doc))


def test_report_serializes_gate_version_policy_and_modes() -> None:
    payload = evaluate_battery(battery(accepts=True)).to_dict()
    assert payload["gate_version"] == "gate-v2"
    assert payload["status"] == "not_gateable"
    assert payload["false_pass_rate"] == pytest.approx(80 / 120)
    modes = payload["modes"]
    assert isinstance(modes, list) and len(modes) == 2
    assert "agreement_false_pass" not in render_report_summary(
        evaluate_battery(battery())
    )


# --- property: rates are counts, status follows the counts ----------------

@settings(max_examples=40, deadline=None)
@given(
    traps=st.integers(min_value=0, max_value=60),
    accepted=st.integers(min_value=0, max_value=60),
    oks=st.integers(min_value=0, max_value=60),
)
def test_property_counts_and_status_are_consistent(
    traps: int, accepted: int, oks: int,
) -> None:
    accepted = min(accepted, traps)
    cases: list[BatteryCase] = []
    cases += [trap(f"t-{i}", accepts=True) for i in range(accepted)]
    cases += [trap(f"r-{i}", accepts=False) for i in range(traps - accepted)]
    cases += [ok(f"o-{i}") for i in range(oks)]
    if not cases:
        cases = [ok("o-0")]
        oks = 1
    bat = AgreementBattery(
        gate_version="g", generator_id="gen-a", critic_id="crit-b",
        declared_modes=("negation_scope",), cases=tuple(cases),
    )
    report = evaluate_battery(bat)
    assert report.false_passes == accepted
    assert report.joint_cases == traps
    assert report.correct_agreements == oks
    if report.status is GateStatus.GATEABLE:
        assert report.false_pass_interval is not None
        assert report.false_pass_interval[1] <= 0.10
        assert traps >= 35 and oks >= 20


# --- review round 1 fix-forward: confirm binding + report coherence ------

def test_confirm_refuses_truth_wrong_case() -> None:
    bat = battery()
    report = evaluate_battery(bat)
    trap_case = next(c for c in bat.cases if c.joint_misinterpretation)
    result = confirm_case(bat, report, trap_case.case_id, [IndependentEvidence(
        kind=IndependentSignalKind.HUMAN_LABEL, endorses=True, detail="ok",
    )])
    assert result.verdict is ConfirmationVerdict.REFUSED
    assert any("truth refutes" in r for r in result.reasons)


def test_confirm_refuses_case_outside_battery() -> None:
    bat = battery()
    report = evaluate_battery(bat)
    result = confirm_case(bat, report, "foreign-case", [IndependentEvidence(
        kind=IndependentSignalKind.HUMAN_LABEL, endorses=True, detail="ok",
    )])
    assert result.verdict is ConfirmationVerdict.REFUSED
    assert any("not in the measured battery" in r for r in result.reasons)


def test_confirm_refuses_borrowed_gateable_report() -> None:
    bat = battery()
    other = AgreementBattery(
        gate_version="gate-v9", generator_id="gen-x", critic_id="crit-y",
        declared_modes=bat.declared_modes, cases=bat.cases,
    )
    report = evaluate_battery(bat)
    good = next(c for c in bat.cases if c.correct_agreement)
    result = confirm_case(other, report, good.case_id, [IndependentEvidence(
        kind=IndependentSignalKind.HUMAN_LABEL, endorses=True, detail="ok",
    )])
    assert result.verdict is ConfirmationVerdict.REFUSED
    assert any("cannot be borrowed" in r for r in result.reasons)


def _hand_report(**overrides: object) -> AgreementFalsePassReport:
    fields: dict[str, object] = {
        "gate_version": "g", "generator_id": "a", "critic_id": "b",
        "battery_digest": "0" * 64,
        "policy": default_agreement_gate_policy(), "status": GateStatus.GATEABLE,
        "total_cases": 115, "gate_passes": 40, "false_passes": 0, "joint_cases": 75,
        "correct_agreements": 40,
        "modes": (ModeReport(mode="negation_scope", joint_cases=75,
                          false_passes=0),),
        "crowd_quorum_cases": 115, "crowd_catches_false_pass": 0,
        "crowd_veto_gate_passes": 40, "crowd_veto_false_passes": 0, "reasons": (),
    }
    fields.update(overrides)
    return AgreementFalsePassReport(**fields)  # type: ignore[arg-type]


def test_hand_report_coherent_counts_construct() -> None:
    assert _hand_report().status is GateStatus.GATEABLE


@pytest.mark.parametrize("overrides", [
    {"crowd_quorum_cases": 9999},
    {"total_cases": 40},
    {"crowd_catches_false_pass": 1},
    {"reasons": ("fake reason",)},
    {"modes": (ModeReport(mode="negation_scope", joint_cases=40,
                          false_passes=0),
               ModeReport(mode="negation_scope", joint_cases=35,
                          false_passes=0))},
])
def test_incoherent_report_counts_refused(overrides: dict) -> None:
    with pytest.raises(ValueError):
        _hand_report(**overrides)


def test_veto_false_passes_must_equal_uncaught() -> None:
    bat = battery(accepts=True)
    report = evaluate_battery(bat)
    assert report.crowd_veto_false_passes == (
        report.false_passes - report.crowd_catches_false_pass
    )


def test_confirm_refuses_same_identity_different_case_set() -> None:
    bat = battery()
    report = evaluate_battery(bat)
    assert report.battery_digest == battery_digest(bat)
    # Same gate version, generator, critic, modes; different cases
    # (every trap accepted here, so this battery would not gate).
    evil = battery(accepts=True)
    assert evil.gate_version == bat.gate_version
    assert battery_digest(evil) != report.battery_digest
    good = next(c for c in evil.cases if c.correct_agreement)
    result = confirm_case(evil, report, good.case_id, [IndependentEvidence(
        kind=IndependentSignalKind.HUMAN_LABEL, endorses=True, detail="ok",
    )])
    assert result.verdict is ConfirmationVerdict.REFUSED
    assert any("cannot be borrowed" in r for r in result.reasons)
