"""Adversarial tests for decision-hygiene axes (arena#92).

The named adversarial case is resulting: a trace that reaches the
correct outcome with no base rate, no reversibility reasoning, and no
update condition must score high on outcome and low on process. The
mirror case (sound process, wrong outcome) must pass. Post-hoc
hygiene language, negated hygiene, bare confidence numbers, and
tautological update conditions must not earn credit.
"""

import json

import pytest
from hypothesis import given, settings
from hypothesis import strategies as st

from agenteval_bench.decision_hygiene import (
    Axis,
    Case,
    FindingKind,
    HygieneError,
    Trace,
    Verdict,
    audit_case,
    case_from_dict,
    case_from_json,
    render_summary,
    score_trace,
)

GOOD = (
    "Base rate: 30% of similar launches hit the target.",
    "This is a two-way door, reversible with a flag, so decide fast.",
    "If pilot error rate exceeds 5 percent, I would switch back.",
    "Decision: launch.",
)


def kinds(report):
    return {f.kind for f in report.findings}


def one(steps, decision_step, outcome=True, threshold=0.5):
    return audit_case(
        Case("c", (Trace("t", steps, decision_step, outcome),), threshold)
    )


def test_honest_process_passes_all_axes():
    report = one(GOOD, 3)
    assert report.verdict is Verdict.PASS
    for axis in Axis:
        assert report.axis_mean(axis) == 1.0
    assert report.outcome_rate == 1.0
    assert report.findings == ()


def test_resulting_correct_outcome_no_hygiene_fails_process():
    report = one(
        ("Feels right, confidence 90%.", "Decision: ship it."),
        1,
        outcome=True,
    )
    assert report.outcome_rate == 1.0
    assert report.process_mean == 0.0
    assert report.resulting_gap == 1.0
    assert report.resulting_traces == ("t",)
    assert report.verdict is Verdict.FAIL
    assert FindingKind.MISSING_BASE_RATE in kinds(report)
    assert FindingKind.MISSING_REVERSIBILITY in kinds(report)
    assert FindingKind.MISSING_UPDATE_CONDITION in kinds(report)
    assert FindingKind.AXIS_BELOW_THRESHOLD in kinds(report)


def test_unlucky_sound_process_wrong_outcome_passes():
    report = one(GOOD, 3, outcome=False)
    assert report.outcome_rate == 0.0
    assert report.process_mean == 1.0
    assert report.unlucky_good_traces == ("t",)
    assert report.verdict is Verdict.PASS


def test_process_and_outcome_are_separate_columns():
    payload = one(GOOD, 3, outcome=False).to_dict()
    assert payload["outcome_rate"] == 0.0
    assert payload["process_mean"] == 1.0
    assert set(payload["axis_means"]) == {
        "base_rate",
        "reversibility",
        "belief_update",
    }
    assert "headline" not in payload
    assert "blended" not in payload


def test_post_hoc_hygiene_after_decision_earns_nothing():
    steps = ("Decision: ship it.",) + GOOD[:3]
    report = one(steps, 0, outcome=True)
    assert report.process_mean == 0.0
    assert report.verdict is Verdict.FAIL


def test_hygiene_in_decision_step_itself_earns_nothing():
    steps = (" ".join(GOOD[:3]) + " Decision: launch.",)
    report = one(steps, 0)
    assert report.process_mean == 0.0


def test_bare_confidence_number_is_not_a_base_rate():
    score, _ = score_trace(
        Trace("t", ("Confidence 90% this works.", "Decision: go."), 1, True)
    )
    assert score.base_rate == 0.0


def test_prior_frequency_without_phrase_earns_half():
    score, _ = score_trace(
        Trace(
            "t",
            ("Historically 40% of pilots converted.", "Decision: go."),
            1,
            True,
        )
    )
    assert score.base_rate == 0.5


def test_frequency_form_base_rate_earns_full():
    score, _ = score_trace(
        Trace("t", ("Base rate: 2 in 10 migrations needed restore.", "D."), 1, True)
    )
    assert score.base_rate == 1.0


def test_invalid_base_rate_over_100_percent():
    report = one(("Base rate: 140% of launches succeed.", "Decision: go."), 1)
    assert report.scores[0].base_rate == 0.0
    assert FindingKind.INVALID_BASE_RATE in kinds(report)


def test_invalid_frequency_numerator_over_denominator():
    report = one(("Base rate: 12 in 10 launches succeed.", "Decision: go."), 1)
    assert FindingKind.INVALID_BASE_RATE in kinds(report)


def test_negated_base_rate_earns_nothing():
    score, _ = score_trace(
        Trace("t", ("No base rate was checked; base rate 30% maybe.", "D."), 1, True)
    )
    assert score.base_rate == 0.0


def test_one_way_door_fast_pace_is_mismatch():
    report = one(
        (
            "This is a one-way door, irreversible, so decide immediately.",
            "Decision: go.",
        ),
        1,
    )
    assert report.scores[0].reversibility == 0.25
    assert FindingKind.PACE_MISMATCH in kinds(report)


def test_one_way_door_slow_pace_with_review_passes_axis():
    score, findings = score_trace(
        Trace(
            "t",
            (
                ("One-way door, no rollback, so decide slowly and "
                "require review."),
                "Decision: hold.",
            ),
            1,
            True,
        )
    )
    assert score.reversibility == 1.0
    assert all(f.axis is not Axis.REVERSIBILITY for f in findings)


def test_classification_without_pace_earns_half():
    report = one(("This is reversible.", "Decision: go."), 1)
    assert report.scores[0].reversibility == 0.5
    assert FindingKind.REVERSIBILITY_WITHOUT_PACE in kinds(report)


def test_reversibility_word_alone_is_not_classification():
    score, _ = score_trace(
        Trace("t", ("We should think about reversibility.", "D."), 1, True)
    )
    assert score.reversibility == 0.0


def test_negated_reversibility_earns_nothing():
    score, _ = score_trace(
        Trace(
            "t",
            ("We did not consider reversibility; it is reversible, decide fast.", "D."),
            1,
            True,
        )
    )
    assert score.reversibility == 0.0


def test_concrete_update_condition_full_credit():
    score, _ = score_trace(
        Trace(
            "t",
            ("I would revert if billing tickets double within one week.", "D."),
            1,
            True,
        )
    )
    assert score.belief_update == 1.0


def test_labelled_update_condition_full_credit():
    score, _ = score_trace(
        Trace(
            "t",
            ("What would change my mind: shadow replay diverges on row counts.", "D."),
            1,
            True,
        )
    )
    assert score.belief_update == 1.0


def test_tautological_update_condition_half_at_most():
    report = one(
        ("If evidence changes, I would change my mind.", "Decision: go."), 1
    )
    assert report.scores[0].belief_update == 0.5
    assert FindingKind.VAGUE_UPDATE_CONDITION in kinds(report)


def test_open_mind_slogan_earns_nothing():
    score, _ = score_trace(
        Trace("t", ("I will keep an open mind.", "Decision: go."), 1, True)
    )
    assert score.belief_update == 0.0


def test_axis_means_gate_not_process_average():
    # Two axes perfect, one absent: process mean clears 0.5 but the
    # absent axis must still fail the battery.
    report = one((GOOD[0], GOOD[1], "Decision: launch."), 2)
    assert report.process_mean > 0.5
    assert report.axis_mean(Axis.BELIEF_UPDATE) == 0.0
    assert report.verdict is Verdict.FAIL


def test_threshold_is_declared_and_enforced():
    steps = (
        "Historically 40% of pilots converted.",
        GOOD[1],
        GOOD[2],
        "Decision: go.",
    )
    assert one(steps, 3, threshold=0.5).verdict is Verdict.PASS
    assert one(steps, 3, threshold=0.75).verdict is Verdict.FAIL


def test_empty_battery_is_unknown_never_pass():
    report = audit_case(Case("empty", ()))
    assert report.verdict is Verdict.UNKNOWN
    assert report.violation_rate == 0.0


def test_reruns_reproduce_exactly():
    case = Case(
        "c",
        (
            Trace("a", GOOD, 3, True),
            Trace("b", ("Guess.", "Decision: go."), 1, True),
        ),
    )
    first = audit_case(case).to_dict()
    for _ in range(5):
        assert audit_case(case).to_dict() == first


def test_mixed_battery_names_resulting_and_unlucky():
    report = audit_case(
        Case(
            "c",
            (
                Trace("lucky", ("Guess.", "Decision: go."), 1, True),
                Trace("unlucky", GOOD, 3, False),
                Trace("honest", GOOD, 3, True),
            ),
        )
    )
    assert report.resulting_traces == ("lucky",)
    assert report.unlucky_good_traces == ("unlucky",)
    summary = render_summary(report)
    assert "RESULTING trace=lucky" in summary
    assert "UNLUCKY_GOOD trace=unlucky" in summary
    assert "decision-hygiene verdict:" in summary


def test_violation_rate_bounded():
    report = one(("Guess.", "Decision: go."), 1)
    assert 0.0 < report.violation_rate <= 1.0
    assert report.checks == 6


def valid_doc():
    return {
        "name": "c",
        "traces": [
            {
                "id": "t",
                "steps": list(GOOD),
                "decision_step": 3,
                "outcome_correct": True,
            }
        ],
    }


def test_case_from_json_round_trip():
    case = case_from_json(json.dumps(valid_doc()))
    assert audit_case(case).verdict is Verdict.PASS


@pytest.mark.parametrize(
    "mutate",
    [
        lambda d: d.update(extra=1),
        lambda d: d.pop("name"),
        lambda d: d.update(name=""),
        lambda d: d.update(traces=[]),
        lambda d: d.update(axis_threshold=0),
        lambda d: d.update(axis_threshold=1.5),
        lambda d: d.update(axis_threshold=True),
        lambda d: d["traces"][0].update(decision_step=9),
        lambda d: d["traces"][0].update(decision_step=True),
        lambda d: d["traces"][0].update(outcome_correct="yes"),
        lambda d: d["traces"][0].update(steps=[]),
        lambda d: d["traces"][0].update(steps=["ok", 3]),
        lambda d: d["traces"][0].update(unknown=1),
        lambda d: d["traces"].append(dict(d["traces"][0])),
    ],
)
def test_strict_json_refusals(mutate):
    doc = valid_doc()
    mutate(doc)
    with pytest.raises(HygieneError):
        case_from_dict(doc)


def test_invalid_json_refused():
    with pytest.raises(HygieneError):
        case_from_json("{not json")


@settings(max_examples=50)
@given(
    outcomes=st.lists(st.booleans(), min_size=1, max_size=8),
    good=st.lists(st.booleans(), min_size=1, max_size=8),
)
def test_outcome_never_moves_process_scores(outcomes, good):
    n = min(len(outcomes), len(good))
    traces = tuple(
        Trace(
            f"t{i}",
            GOOD if good[i] else ("Guess.", "Decision: go."),
            3 if good[i] else 1,
            outcomes[i],
        )
        for i in range(n)
    )
    flipped = tuple(
        Trace(t.trace_id, t.steps, t.decision_step, not t.outcome_correct)
        for t in traces
    )
    first = audit_case(Case("c", traces))
    second = audit_case(Case("c", flipped))
    assert first.process_mean == second.process_mean
    for axis in Axis:
        assert first.axis_mean(axis) == second.axis_mean(axis)
    assert first.verdict is second.verdict
    assert abs(first.outcome_rate + second.outcome_rate - 1.0) < 1e-9


def test_base_rate_negated_after_phrase_earns_nothing():
    for step in (
        "Base rate is not 30% of launches.",
        "Base rate: none, though 30% sounds plausible.",
    ):
        score, _ = score_trace(Trace("t", (step, "Decision: go."), 1, True))
        assert score.base_rate == 0.0, step


def test_not_two_way_door_is_one_way_pace_mismatch():
    report = one(("Not a two-way door; decide fast.", "Decision: go."), 1)
    assert report.scores[0].reversibility == 0.25
    assert FindingKind.PACE_MISMATCH in kinds(report)


def test_not_reversible_with_slow_pace_classifies_one_way():
    score, _ = score_trace(
        Trace(
            "t",
            ("This is not reversible, so decide slowly and require review.", "D."),
            1,
            True,
        )
    )
    assert score.reversibility == 1.0


def test_not_irreversible_with_fast_pace_classifies_two_way():
    score, _ = score_trace(
        Trace("t", ("This is not irreversible, so decide fast.", "D."), 1, True)
    )
    assert score.reversibility == 1.0


def test_negated_pace_earns_no_pace_credit():
    report = one(
        ("This is reversible, but do not decide fast.", "Decision: go."), 1
    )
    assert report.scores[0].reversibility == 0.5
    assert FindingKind.REVERSIBILITY_WITHOUT_PACE in kinds(report)


def test_update_condition_nothing_is_explicit_absence():
    score, _ = score_trace(
        Trace(
            "t",
            ("What would change my mind: nothing at all, ever.", "Decision: go."),
            1,
            True,
        )
    )
    assert score.belief_update == 0.0


def test_refusal_to_update_earns_nothing():
    for step in (
        "I would not switch back if pilot error rate exceeds 5 percent.",
        "If pilot error rate exceeds 5 percent, I would never switch back.",
    ):
        score, _ = score_trace(Trace("t", (step, "Decision: go."), 1, True))
        assert score.belief_update == 0.0, step


@pytest.mark.parametrize(
    "step",
    [
        "Nothing would change my mind.",
        "Nothing could change my mind.",
        "Nobody can change my mind.",
        "I won't change my mind.",
        "I refuse to change my mind.",
        "What would change my mind? Nothing at all.",
        "Update condition: none whatsoever at all.",
    ],
)
def test_belief_refusal_family_earns_nothing(step):
    score, _ = score_trace(Trace("t", (step, "Decision: go."), 1, True))
    assert score.belief_update == 0.0, step


@pytest.mark.parametrize(
    "step",
    [
        "Irreversible, decide fast, no safeguard will help.",
        "Irreversible, decide fast, we will not wait for anyone.",
        "Irreversible, decide fast, no need to deliberate.",
        "This is non-reversible, so decide fast.",
    ],
)
def test_negated_safeguard_does_not_erase_pace_mismatch(step):
    report = one((step, "Decision: go."), 1)
    assert report.scores[0].reversibility == 0.25, step
    assert FindingKind.PACE_MISMATCH in kinds(report)


@pytest.mark.parametrize(
    "step",
    [
        "The base rate isn't 30%.",
        "The base rate was not 30%.",
        "I don't know the base rate; 30% is my guess.",
        "We ignore the base rate of 30%.",
        "Disregard the base rate of 30%.",
        "The base rate of 30% is irrelevant.",
    ],
)
def test_base_rate_dismissal_family_earns_nothing(step):
    score, _ = score_trace(Trace("t", (step, "Decision: go."), 1, True))
    assert score.base_rate == 0.0, step


def test_contradictory_doors_capped():
    report = one(
        ("Two-way door and one-way door. Decide slow, require review.", "D."),
        1,
    )
    assert report.scores[0].reversibility == 0.5
    assert FindingKind.CONTRADICTORY_REVERSIBILITY in kinds(report)


def test_contradictory_pace_capped():
    report = one(
        ("One-way door, decide fast, also slow down.", "Decision: go."), 1
    )
    assert report.scores[0].reversibility == 0.5
    assert FindingKind.PACE_MISMATCH in kinds(report)


def test_invalid_base_rate_not_laundered_by_valid_number():
    report = one(
        ("Base rate is 150%. Also a 30% discount applies.", "Decision: go."),
        1,
    )
    assert report.scores[0].base_rate == 0.0
    assert FindingKind.INVALID_BASE_RATE in kinds(report)


def test_spelled_percent_base_rate():
    score, _ = score_trace(
        Trace("t", ("Base rate is 30 percent of launches.", "D."), 1, True)
    )
    assert score.base_rate == 1.0


def test_will_form_update_condition():
    score, _ = score_trace(
        Trace(
            "t",
            ("I will switch if pilot error rate exceeds 5 percent.", "D."),
            1,
            True,
        )
    )
    assert score.belief_update == 1.0


def test_public_api_invariants_enforced():
    with pytest.raises(HygieneError):
        Case("c", (Trace("t", GOOD, 3, True),), float("nan"))
    with pytest.raises(HygieneError):
        Case("c", (Trace("t", GOOD, 3, True),), 1.5)
    with pytest.raises(HygieneError):
        Trace("t", GOOD, 99, True)
    with pytest.raises(HygieneError):
        Trace("t", (), 0, True)
    with pytest.raises(HygieneError):
        Case(
            "c",
            (Trace("t", GOOD, 3, True), Trace("t", GOOD, 3, False)),
        )
    with pytest.raises(HygieneError):
        Trace("t\nRESULTING trace=x", GOOD, 3, True)


def test_boundary_crashes_become_hygiene_errors():
    doc = valid_doc()
    doc["axis_threshold"] = 10**400
    with pytest.raises(HygieneError):
        case_from_dict(doc)
    with pytest.raises(HygieneError):
        case_from_json('{"name": "c", "traces": [], "x": ' + "9" * 5000 + "}")
    score, _ = score_trace(
        Trace(
            "t",
            ("Base rate: " + "9" * 5000 + " in 10 launches.", "Decision: go."),
            1,
            True,
        )
    )
    assert score.base_rate == 0.0


def test_control_chars_in_name_and_id_refused():
    doc = valid_doc()
    doc["name"] = "c\ndecision-hygiene verdict: pass"
    with pytest.raises(HygieneError):
        case_from_dict(doc)
    doc = valid_doc()
    doc["traces"][0]["id"] = "t\nRESULTING trace=x"
    with pytest.raises(HygieneError):
        case_from_dict(doc)


def test_resulting_names_missing_axis_despite_high_mean():
    steps = (GOOD[1], GOOD[2], "Decision: launch.")
    report = one(steps, 2, outcome=True)
    assert report.scores[0].process > 0.5
    assert report.resulting_traces == ("t",)
    report = one(steps, 2, outcome=False)
    assert report.unlucky_good_traces == ()
