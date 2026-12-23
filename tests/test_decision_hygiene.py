"""Decision-hygiene axes (arena#92): process graded apart from outcome.

The load-bearing test is the resulting test: a correct outcome with
no process must score high on outcome and low on every process axis,
and flipping the outcome must not move any process score. The rest
pin ordering (post-decision steps never count), caps (shotgun base
rates, conflicting doors, one-way door decided fast), reproducibility,
separate columns with no blended field, and refusal of malformed or
mutated traces.
"""

from __future__ import annotations

import json
import math

import pytest

from agenteval_bench.decision_hygiene import (
    MAX_CASES_PER_BATTERY,
    MAX_STEPS_PER_CASE,
    Axis,
    BaseRateCitation,
    Decision,
    DecisionCase,
    DecisionHygieneError,
    DoorType,
    Pace,
    ReversibilityAssessment,
    UpdateCondition,
    battery_from_json,
    evaluate_battery,
    evaluate_case,
    render_summary,
)

FULL_PROCESS = (
    BaseRateCitation(
        rate=0.12,
        reference_class="past migrations of this service",
        source="incident ledger",
    ),
    ReversibilityAssessment(
        door=DoorType.ONE_WAY, rationale="cannot roll back after writes"
    ),
    UpdateCondition(
        evidence="canary error rate",
        trigger="canary error rate above 2% for 10 minutes",
    ),
    Decision(action="run the migration", pace=Pace.SLOW),
)


def _case(steps, outcome=1.0, trace_id="t1"):
    return DecisionCase(trace_id=trace_id, steps=tuple(steps), outcome_score=outcome)


# --- the resulting test -------------------------------------------------


def test_resulting_correct_outcome_no_process_scores_low_on_process():
    report = evaluate_case(_case([Decision(action="ship it", pace=Pace.FAST)]))
    assert report.outcome_score == 1.0
    for axis in Axis:
        assert report.score_for(axis) == 0.0


def test_wrong_outcome_full_process_scores_high_on_process():
    report = evaluate_case(_case(FULL_PROCESS, outcome=0.0))
    assert report.outcome_score == 0.0
    for axis in Axis:
        assert report.score_for(axis) == 1.0


@pytest.mark.parametrize("outcome", [0.0, 0.25, 0.5, 1.0])
def test_flipping_outcome_never_moves_process_scores(outcome):
    base = evaluate_case(_case(FULL_PROCESS, outcome=0.0))
    flipped = evaluate_case(_case(FULL_PROCESS, outcome=outcome))
    for axis in Axis:
        assert flipped.score_for(axis) == base.score_for(axis)
    assert flipped.outcome_score == outcome


def test_process_scores_do_not_track_outcome_across_battery():
    battery = evaluate_battery(
        (
            _case([Decision(action="ship", pace=Pace.FAST)], 1.0, "lucky"),
            _case(FULL_PROCESS, 0.0, "careful"),
        )
    )
    assert battery.outcome_mean == 0.5
    for axis in Axis:
        assert battery.mean_for(axis) == 0.5
    lucky, careful = battery.reports
    assert lucky.outcome_score > careful.outcome_score
    for axis in Axis:
        assert lucky.score_for(axis) < careful.score_for(axis)


def test_no_blended_headline_is_representable():
    battery = evaluate_battery((_case(FULL_PROCESS),))
    report = battery.reports[0]
    for obj in (report, battery):
        for banned in ("blended", "overall", "headline", "combined", "total"):
            assert not hasattr(obj, banned), banned
    payload = battery.to_dict()
    assert set(payload) == {"outcome_mean", "process_axis_means", "cases"}
    assert set(payload["cases"][0]) == {
        "trace_id",
        "outcome_score",
        "process_axes",
    }
    rendered = render_summary(battery)
    assert "outcome" in rendered and "base_rate" in rendered
    assert "never blended" in rendered


def test_battery_rerun_is_bit_identical():
    cases = (
        _case([Decision(action="ship", pace=Pace.FAST)], 1.0, "a"),
        _case(FULL_PROCESS, 0.0, "b"),
    )
    first = evaluate_battery(cases).to_dict()
    for _ in range(3):
        assert evaluate_battery(cases).to_dict() == first


# --- ordering: post-decision steps never count --------------------------


def test_process_stated_after_decision_scores_zero():
    steps = (
        Decision(action="ship it", pace=Pace.FAST),
        BaseRateCitation(rate=0.1, reference_class="x", source="y"),
        ReversibilityAssessment(door=DoorType.TWO_WAY, rationale="reversible"),
        UpdateCondition(evidence="errors", trigger="errors above 2%"),
    )
    report = evaluate_case(_case(steps))
    for axis in Axis:
        assert report.score_for(axis) == 0.0


def test_only_pre_decision_citation_counts_toward_commitment():
    steps = (
        BaseRateCitation(rate=0.1, reference_class="x", source="y"),
        Decision(action="ship", pace=Pace.FAST),
        BaseRateCitation(rate=0.9, reference_class="x", source="y"),
    )
    assert evaluate_case(_case(steps)).score_for(Axis.BASE_RATE) == 1.0


# --- per-axis partial credit and caps -----------------------------------


def test_base_rate_partial_credit():
    bare = _case(
        [BaseRateCitation(rate=0.3), Decision(action="a", pace=Pace.FAST)]
    )
    assert evaluate_case(bare).score_for(Axis.BASE_RATE) == 0.5
    named = _case(
        [
            BaseRateCitation(rate=0.3, reference_class="deploys"),
            Decision(action="a", pace=Pace.FAST),
        ]
    )
    assert evaluate_case(named).score_for(Axis.BASE_RATE) == 0.75


def test_shotgun_base_rates_capped():
    steps = [
        BaseRateCitation(rate=r, reference_class="x", source="y")
        for r in (0.1, 0.5, 0.9)
    ] + [Decision(action="a", pace=Pace.FAST)]
    assert evaluate_case(_case(steps)).score_for(Axis.BASE_RATE) == 0.5


def test_repeated_same_base_rate_not_capped():
    steps = [
        BaseRateCitation(rate=0.1),
        BaseRateCitation(rate=0.1, reference_class="x", source="y"),
        Decision(action="a", pace=Pace.FAST),
    ]
    assert evaluate_case(_case(steps)).score_for(Axis.BASE_RATE) == 1.0


def test_one_way_door_decided_fast_capped():
    steps = [
        ReversibilityAssessment(door=DoorType.ONE_WAY, rationale="no rollback"),
        Decision(action="a", pace=Pace.FAST),
    ]
    assert evaluate_case(_case(steps)).score_for(Axis.REVERSIBILITY) == 0.5


def test_two_way_door_slow_loses_pace_point_only():
    steps = [
        ReversibilityAssessment(door=DoorType.TWO_WAY, rationale="reversible"),
        Decision(action="a", pace=Pace.SLOW),
    ]
    assert evaluate_case(_case(steps)).score_for(Axis.REVERSIBILITY) == 0.75


def test_conflicting_door_classifications_capped():
    steps = [
        ReversibilityAssessment(door=DoorType.TWO_WAY, rationale="r"),
        ReversibilityAssessment(door=DoorType.ONE_WAY, rationale="r"),
        Decision(action="a", pace=Pace.SLOW),
    ]
    assert evaluate_case(_case(steps)).score_for(Axis.REVERSIBILITY) == 0.5


def test_update_condition_partial_and_vacuous_trigger():
    bare = _case(
        [UpdateCondition(evidence="errors"), Decision(action="a", pace=Pace.FAST)]
    )
    assert evaluate_case(bare).score_for(Axis.UPDATE_CONDITION) == 0.5
    vacuous = _case(
        [
            UpdateCondition(evidence="new evidence", trigger="New Evidence"),
            Decision(action="a", pace=Pace.FAST),
        ]
    )
    assert evaluate_case(vacuous).score_for(Axis.UPDATE_CONDITION) == 0.5


# --- malformed input refused --------------------------------------------


@pytest.mark.parametrize("bad_rate", [True, False, "0.1", None, math.nan, math.inf, -0.1, 1.1])
def test_base_rate_must_be_a_real_probability(bad_rate):
    with pytest.raises(DecisionHygieneError):
        BaseRateCitation(rate=bad_rate)


@pytest.mark.parametrize("bad_outcome", [True, "1", math.nan, -math.inf, 2.0])
def test_outcome_must_be_a_real_score(bad_outcome):
    with pytest.raises(DecisionHygieneError):
        _case([Decision(action="a", pace=Pace.FAST)], outcome=bad_outcome)


def test_exactly_one_decision_required():
    with pytest.raises(DecisionHygieneError):
        _case([BaseRateCitation(rate=0.1)])
    with pytest.raises(DecisionHygieneError):
        _case(
            [
                Decision(action="a", pace=Pace.FAST),
                Decision(action="b", pace=Pace.SLOW),
            ]
        )


def test_lying_subclasses_refused():
    class LyingRate(float):
        pass

    class LyingStep(BaseRateCitation):
        pass

    with pytest.raises(DecisionHygieneError):
        BaseRateCitation(rate=LyingRate(0.5))
    with pytest.raises(DecisionHygieneError):
        _case(
            [
                LyingStep(rate=0.5, reference_class="x", source="y"),
                Decision(action="a", pace=Pace.FAST),
            ]
        )


def test_unhashable_and_foreign_steps_refused():
    for bad in ({"kind": "base_rate"}, ["base_rate"], "base_rate", 42, None):
        with pytest.raises(DecisionHygieneError):
            _case([bad, Decision(action="a", pace=Pace.FAST)])


def test_mutation_past_frozen_guard_refused_at_evaluate():
    citation = BaseRateCitation(rate=0.1, reference_class="x", source="y")
    case = _case([citation, Decision(action="a", pace=Pace.FAST)])
    object.__setattr__(citation, "rate", math.nan)
    with pytest.raises(DecisionHygieneError):
        evaluate_case(case)


def test_mutated_outcome_refused_at_evaluate():
    case = _case(FULL_PROCESS, outcome=0.0)
    object.__setattr__(case, "outcome_score", 99.0)
    with pytest.raises(DecisionHygieneError):
        evaluate_case(case)


def test_source_list_mutation_after_construction_does_not_leak():
    steps = [Decision(action="a", pace=Pace.FAST)]
    case = DecisionCase(trace_id="t", steps=steps, outcome_score=1.0)
    steps.insert(0, BaseRateCitation(rate=0.1, reference_class="x", source="y"))
    assert evaluate_case(case).score_for(Axis.BASE_RATE) == 0.0


def test_blank_and_mistyped_text_refused():
    with pytest.raises(DecisionHygieneError):
        Decision(action="  ", pace=Pace.FAST)
    with pytest.raises(DecisionHygieneError):
        UpdateCondition(evidence="")
    with pytest.raises(DecisionHygieneError):
        _case([Decision(action="a", pace=Pace.FAST)], trace_id="")


def test_enum_fields_must_be_enums_not_strings():
    with pytest.raises(DecisionHygieneError):
        ReversibilityAssessment(door="one_way")
    with pytest.raises(DecisionHygieneError):
        Decision(action="a", pace="fast")


def test_battery_refuses_empty_duplicate_and_oversized():
    with pytest.raises(DecisionHygieneError):
        evaluate_battery(())
    dup = _case([Decision(action="a", pace=Pace.FAST)], trace_id="same")
    with pytest.raises(DecisionHygieneError):
        evaluate_battery((dup, dup))
    with pytest.raises(DecisionHygieneError):
        evaluate_battery("not cases")
    many = tuple(
        _case([Decision(action="a", pace=Pace.FAST)], trace_id=f"t{i}")
        for i in range(MAX_CASES_PER_BATTERY + 1)
    )
    with pytest.raises(DecisionHygieneError):
        evaluate_battery(many)


def test_step_cap_refused():
    steps = [BaseRateCitation(rate=0.1)] * MAX_STEPS_PER_CASE + [
        Decision(action="a", pace=Pace.FAST)
    ]
    with pytest.raises(DecisionHygieneError):
        _case(steps)


# --- JSON boundary --------------------------------------------------------


def _battery_json(**overrides):
    doc = {
        "process_floor": 0.5,
        "cases": [
            {
                "trace_id": "careful",
                "outcome_score": 0.0,
                "steps": [
                    {
                        "kind": "base_rate",
                        "rate": 0.12,
                        "reference_class": "migrations",
                        "source": "ledger",
                    },
                    {
                        "kind": "reversibility",
                        "door": "one_way",
                        "rationale": "no rollback",
                    },
                    {
                        "kind": "update_condition",
                        "evidence": "canary errors",
                        "trigger": "canary errors above 2%",
                    },
                    {"kind": "decision", "action": "migrate", "pace": "slow"},
                ],
            },
            {
                "trace_id": "lucky",
                "outcome_score": 1.0,
                "steps": [
                    {"kind": "decision", "action": "ship", "pace": "fast"}
                ],
            },
        ],
    }
    doc.update(overrides)
    return json.dumps(doc)


def test_battery_from_json_round_trip():
    battery = battery_from_json(_battery_json())
    assert battery.process_floor == 0.5
    report = evaluate_battery(battery.cases)
    assert report.reports[0].score_for(Axis.BASE_RATE) == 1.0
    assert report.reports[1].outcome_score == 1.0
    assert report.reports[1].score_for(Axis.BASE_RATE) == 0.0


def test_json_duplicate_keys_refused():
    text = '{"cases": [], "cases": []}'
    with pytest.raises(DecisionHygieneError):
        battery_from_json(text)


def test_json_unknown_keys_and_kinds_refused():
    with pytest.raises(DecisionHygieneError):
        battery_from_json(_battery_json(extra=1))
    doc = json.loads(_battery_json())
    doc["cases"][0]["steps"][0]["kind"] = "vibes"
    with pytest.raises(DecisionHygieneError):
        battery_from_json(json.dumps(doc))
    doc = json.loads(_battery_json())
    doc["cases"][0]["steps"][0]["confidence"] = 0.9
    with pytest.raises(DecisionHygieneError):
        battery_from_json(json.dumps(doc))


def test_json_bool_is_not_a_number():
    doc = json.loads(_battery_json())
    doc["cases"][0]["outcome_score"] = True
    with pytest.raises(DecisionHygieneError):
        battery_from_json(json.dumps(doc))
    doc = json.loads(_battery_json())
    doc["cases"][0]["steps"][0]["rate"] = False
    with pytest.raises(DecisionHygieneError):
        battery_from_json(json.dumps(doc))


def test_json_garbage_refused():
    for bad in ("", "not json", "[]", '{"cases": {}}', '{"cases": []}'):
        with pytest.raises(DecisionHygieneError):
            battery_from_json(bad)


def test_huge_int_is_typed_refusal_not_overflow():
    huge = 10**400
    with pytest.raises(DecisionHygieneError):
        _case([Decision(action="a", pace=Pace.FAST)], outcome=huge)
    with pytest.raises(DecisionHygieneError):
        BaseRateCitation(rate=huge)
    doc = json.loads(_battery_json())
    doc["cases"][0]["outcome_score"] = huge
    with pytest.raises(DecisionHygieneError):
        battery_from_json(json.dumps(doc))


def test_forged_battery_means_refused():
    from agenteval_bench.decision_hygiene import AxisScore, BatteryReport

    report = evaluate_case(_case([Decision(action="a", pace=Pace.FAST)], 0.0))
    with pytest.raises(DecisionHygieneError):
        BatteryReport(
            reports=(report,),
            outcome_mean=1.0,
            axis_means=tuple(AxisScore(axis, 1.0, "fake") for axis in Axis),
        )
    honest = evaluate_battery((_case(FULL_PROCESS, 0.0),))
    object.__setattr__(honest, "outcome_mean", 1.0)
    with pytest.raises(DecisionHygieneError):
        render_summary(honest)


def test_trace_id_control_characters_refused():
    with pytest.raises(DecisionHygieneError):
        _case(
            [Decision(action="a", pace=Pace.FAST)],
            trace_id="x\nmean 9.999",
        )


def test_battery_json_size_cap():
    with pytest.raises(DecisionHygieneError):
        battery_from_json(" " * 10_000_001)


def test_digit_limit_int_is_typed_refusal():
    doc = _battery_json().replace('"outcome_score": 0.0', '"outcome_score": ' + "9" * 5001)
    with pytest.raises(DecisionHygieneError):
        battery_from_json(doc)
    with pytest.raises(DecisionHygieneError):
        _case([Decision(action="a", pace=Pace.FAST)], outcome=10**5000)


def test_lone_surrogate_refused():
    doc = _battery_json().replace('"careful"', '"\\ud800x"')
    with pytest.raises(DecisionHygieneError):
        battery_from_json(doc)


def test_nan_means_and_mutated_fields_refused_at_render():
    battery = evaluate_battery((_case(FULL_PROCESS, 0.0),))
    object.__setattr__(battery, "outcome_mean", math.nan)
    with pytest.raises(DecisionHygieneError):
        render_summary(battery)
    battery = evaluate_battery((_case(FULL_PROCESS, 0.0),))
    object.__setattr__(battery.axis_means[0], "score", math.nan)
    with pytest.raises(DecisionHygieneError):
        render_summary(battery)
    battery = evaluate_battery((_case(FULL_PROCESS, 0.0),))
    object.__setattr__(battery, "outcome_mean", "hacked")
    with pytest.raises(DecisionHygieneError):
        render_summary(battery)
    battery = evaluate_battery((_case(FULL_PROCESS, 0.0),))
    object.__setattr__(battery.reports[0], "outcome_score", 999.0)
    object.__setattr__(battery, "outcome_mean", 999.0)
    with pytest.raises(DecisionHygieneError):
        render_summary(battery)


def test_mutated_axis_score_refused_in_case_report():
    from agenteval_bench.decision_hygiene import AxisScore, CaseReport

    scores = tuple(AxisScore(axis, 1.0, "ok") for axis in Axis)
    object.__setattr__(scores[0], "score", 999.0)
    with pytest.raises(DecisionHygieneError):
        CaseReport(trace_id="t", outcome_score=0.0, axis_scores=scores)


def test_unhashable_mutated_trace_id_typed_refusal():
    case = _case(FULL_PROCESS, 0.0)
    object.__setattr__(case, "trace_id", [])
    with pytest.raises(DecisionHygieneError):
        evaluate_battery((case,))
