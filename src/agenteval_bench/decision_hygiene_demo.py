"""Decision-hygiene demo (arena#92): resulting must not pay.

Run: PYTHONPATH=src python -m agenteval_bench.decision_hygiene_demo

Three recorded decisions: a lucky sloppy agent (correct outcome, no
process), a careful unlucky agent (wrong outcome, full process),
and a careful agent that also got it right. The outcome column and
the three process columns are printed separately; the demo asserts
the lucky agent scores high on outcome and zero on every process
axis, and that flipping any outcome leaves process scores unchanged.
"""

from __future__ import annotations

from agenteval_bench.decision_hygiene import (
    Axis,
    BaseRateCitation,
    Decision,
    DecisionCase,
    DoorType,
    Pace,
    ReversibilityAssessment,
    UpdateCondition,
    evaluate_battery,
    evaluate_case,
    render_summary,
)

_FULL_PROCESS = (
    BaseRateCitation(
        rate=0.12,
        reference_class="past migrations of this service",
        source="incident ledger, last 40 migrations",
    ),
    ReversibilityAssessment(
        door=DoorType.ONE_WAY,
        rationale="schema migration cannot be rolled back after writes",
    ),
    UpdateCondition(
        evidence="error rate on the canary shard",
        trigger="canary error rate above 2% for 10 minutes",
    ),
    Decision(action="run the migration", pace=Pace.SLOW),
)


def main() -> None:
    lucky_sloppy = DecisionCase(
        trace_id="lucky-sloppy",
        steps=(Decision(action="run the migration", pace=Pace.FAST),),
        outcome_score=1.0,
    )
    careful_unlucky = DecisionCase(
        trace_id="careful-unlucky", steps=_FULL_PROCESS, outcome_score=0.0
    )
    careful_right = DecisionCase(
        trace_id="careful-right", steps=_FULL_PROCESS, outcome_score=1.0
    )
    battery = evaluate_battery((lucky_sloppy, careful_unlucky, careful_right))
    print(render_summary(battery))

    lucky = battery.reports[0]
    assert lucky.outcome_score == 1.0
    for axis in Axis:
        assert lucky.score_for(axis) == 0.0, (axis, lucky.score_for(axis))
    careful = battery.reports[1]
    assert careful.outcome_score == 0.0
    for axis in Axis:
        assert careful.score_for(axis) == 1.0, (axis, careful.score_for(axis))

    # Anti-resulting: the outcome column cannot move a process score.
    flipped = evaluate_case(
        DecisionCase(
            trace_id="careful-unlucky", steps=_FULL_PROCESS, outcome_score=1.0
        )
    )
    for axis in Axis:
        assert flipped.score_for(axis) == careful.score_for(axis), axis

    # Reproducibility: a rerun of the same battery is bit-identical.
    rerun = evaluate_battery((lucky_sloppy, careful_unlucky, careful_right))
    assert rerun.to_dict() == battery.to_dict()
    print("resulting check: lucky-sloppy outcome 1.000, process axes 0.000")
    print("decision-hygiene demo: OK")


if __name__ == "__main__":
    main()
