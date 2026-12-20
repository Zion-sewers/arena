"""Adversarial tests for the bounded fan-out gate (arena#90).

Acceptance: every fan-out point declares ceiling + rationale + bound
axis and a deterministic check rejects missing declarations before any
case runs; 10x case count does not increase worker count; judge-call
and compute fan-out carry separate ceilings with separate rationales.
"""

from __future__ import annotations

import json
import time
from dataclasses import replace
from pathlib import Path

import pytest
from hypothesis import given, settings
from hypothesis import strategies as st

from agenteval_bench.bounded_fanout import (
    AbsentKind,
    BoundAxis,
    BoundedFanoutError,
    FanoutKind,
    FanoutPlan,
    FanoutPoint,
    FindingKind,
    Verdict,
    audit_plan,
    plan_from_json,
    render_summary,
    require_bounded,
    run_bounded,
)

JUDGE_RATIONALE = "provider rate limit allows 4 concurrent judge calls per key"
COMPUTE_RATIONALE = "scoring is CPU bound; 8 workers saturate the runner cores"
TOTAL_RATIONALE = "runner memory holds 48 worker stacks plus case payloads"


def honest_plan() -> FanoutPlan:
    return FanoutPlan(
        name="honest",
        points=(
            FanoutPoint(
                "case-dispatch", FanoutKind.COMPUTE, 8, COMPUTE_RATIONALE, BoundAxis.CPU
            ),
            FanoutPoint(
                "judge-calls",
                FanoutKind.JUDGE_CALL,
                4,
                JUDGE_RATIONALE,
                BoundAxis.RATE_LIMIT,
                parent="case-dispatch",
            ),
        ),
        total_ceiling=48,
        total_rationale=TOTAL_RATIONALE,
    )


def kinds(plan: FanoutPlan) -> set[FindingKind]:
    return {f.kind for f in audit_plan(plan).findings}


def test_honest_plan_passes_with_nested_worst_case() -> None:
    report = audit_plan(honest_plan())
    assert report.verdict is Verdict.PASS
    assert report.findings == ()
    # 8 case workers, each spawning 4 judge calls: 8 + 32 = 40.
    assert report.worst_case_inflight == 40
    assert "PASS" in render_summary(report)


def test_missing_rationale_fails_before_any_case_runs() -> None:
    plan = honest_plan()
    bad = replace(plan, points=(plan.points[0], replace(plan.points[1], rationale="  ")))
    assert FindingKind.MISSING_RATIONALE in kinds(bad)
    ran: list[int] = []
    with pytest.raises(BoundedFanoutError):
        run_bounded(bad, "case-dispatch", range(5), ran.append)
    assert ran == []


def test_missing_ceiling_declaration_cannot_parse() -> None:
    config = {
        "name": "x",
        "total_ceiling": 48,
        "total_rationale": TOTAL_RATIONALE,
        "points": [
            {
                "name": "judge-calls",
                "kind": "judge_call",
                "rationale": JUDGE_RATIONALE,
                "bound_axis": "rate_limit",
            }
        ],
    }
    with pytest.raises(BoundedFanoutError, match="ceiling"):
        plan_from_json(json.dumps(config))


def test_single_global_ceiling_shape_cannot_parse() -> None:
    config = {
        "name": "x",
        "ceiling": 16,
        "total_ceiling": 48,
        "total_rationale": TOTAL_RATIONALE,
        "points": [],
    }
    with pytest.raises(BoundedFanoutError, match="unknown keys"):
        plan_from_json(json.dumps(config))


def test_shared_judge_compute_rationale_fails() -> None:
    plan = honest_plan()
    bad = replace(
        plan, points=(replace(plan.points[0], rationale=JUDGE_RATIONALE), plan.points[1])
    )
    assert FindingKind.SHARED_RATIONALE in kinds(bad)


def test_same_ceiling_value_with_separate_rationales_is_legal() -> None:
    plan = honest_plan()
    same_value = replace(
        plan,
        points=(replace(plan.points[0], ceiling=4), plan.points[1]),
        total_ceiling=48,
    )
    assert audit_plan(same_value).verdict is Verdict.PASS


def test_axis_mismatch_fails_both_directions() -> None:
    plan = honest_plan()
    judge_cpu = replace(
        plan, points=(plan.points[0], replace(plan.points[1], bound_axis=BoundAxis.CPU))
    )
    compute_rate = replace(
        plan,
        points=(
            replace(plan.points[0], bound_axis=BoundAxis.RATE_LIMIT),
            plan.points[1],
        ),
    )
    assert FindingKind.AXIS_MISMATCH in kinds(judge_cpu)
    assert FindingKind.AXIS_MISMATCH in kinds(compute_rate)


def test_silent_missing_judge_kind_fails() -> None:
    plan = replace(honest_plan(), points=(honest_plan().points[0],))
    assert FindingKind.MISSING_KIND in kinds(plan)


def test_declared_absent_judge_kind_passes() -> None:
    plan = replace(
        honest_plan(),
        points=(honest_plan().points[0],),
        absent=(
            AbsentKind(
                FanoutKind.JUDGE_CALL,
                "deterministic scoring only; no judge calls in this suite",
            ),
        ),
    )
    assert audit_plan(plan).verdict is Verdict.PASS


def test_contradictory_absence_fails() -> None:
    plan = replace(
        honest_plan(),
        absent=(
            AbsentKind(
                FanoutKind.JUDGE_CALL,
                "deterministic scoring only; no judge calls in this suite",
            ),
        ),
    )
    assert FindingKind.CONTRADICTORY_ABSENCE in kinds(plan)


def test_nested_product_above_total_fails() -> None:
    plan = replace(honest_plan(), total_ceiling=16)
    report = audit_plan(plan)
    assert FindingKind.TOTAL_EXCEEDED in {f.kind for f in report.findings}
    assert report.worst_case_inflight == 40


def test_deep_nesting_multiplies() -> None:
    plan = FanoutPlan(
        name="deep",
        points=(
            FanoutPoint("a", FanoutKind.COMPUTE, 2, COMPUTE_RATIONALE, BoundAxis.CPU),
            FanoutPoint(
                "b",
                FanoutKind.JUDGE_CALL,
                3,
                JUDGE_RATIONALE,
                BoundAxis.COST,
                parent="a",
            ),
            FanoutPoint(
                "c",
                FanoutKind.ARTIFACT_GENERATION,
                5,
                "artifact rendering holds large payloads in memory",
                BoundAxis.MEMORY,
                parent="b",
            ),
        ),
        total_ceiling=100,
        total_rationale=TOTAL_RATIONALE,
    )
    # 2 + 2*3 + 2*3*5 = 38.
    assert audit_plan(plan).worst_case_inflight == 38


def test_parent_cycle_and_unknown_parent_fail() -> None:
    plan = honest_plan()
    cycle = replace(
        plan,
        points=(
            replace(plan.points[0], parent="judge-calls"),
            plan.points[1],
        ),
    )
    assert FindingKind.PARENT_CYCLE in kinds(cycle)
    unknown = replace(
        plan, points=(plan.points[0], replace(plan.points[1], parent="ghost"))
    )
    assert FindingKind.UNKNOWN_PARENT in kinds(unknown)


def test_duplicate_point_and_invalid_ceiling_fail() -> None:
    plan = honest_plan()
    dup = replace(plan, points=(*plan.points, plan.points[0]))
    assert FindingKind.DUPLICATE_POINT in kinds(dup)
    zero = replace(plan, points=(replace(plan.points[0], ceiling=0), plan.points[1]))
    assert FindingKind.INVALID_CEILING in kinds(zero)


def test_empty_plan_fails() -> None:
    plan = FanoutPlan("empty", (), 48, TOTAL_RATIONALE)
    assert FindingKind.EMPTY_PLAN in kinds(plan)


def test_require_bounded_raises_with_finding_kinds() -> None:
    with pytest.raises(BoundedFanoutError, match="missing_kind"):
        require_bounded(replace(honest_plan(), points=(honest_plan().points[0],)))


def test_ten_x_case_count_does_not_increase_workers() -> None:
    plan = honest_plan()

    def work(item: int) -> int:
        time.sleep(0.005)
        return item * 2

    small = run_bounded(plan, "case-dispatch", range(20), work)
    large = run_bounded(plan, "case-dispatch", range(200), work)
    assert small.ceiling == large.ceiling == 8
    assert small.peak_inflight <= 8
    assert large.peak_inflight <= 8
    assert large.distinct_workers <= 8
    assert large.results == tuple(i * 2 for i in range(200))


def test_run_bounded_preserves_order_and_propagates_errors() -> None:
    plan = honest_plan()
    result = run_bounded(plan, "judge-calls", ["a", "b", "c"], str.upper)
    assert result.results == ("A", "B", "C")
    assert result.ceiling == 4

    def boom(item: int) -> int:
        if item == 2:
            raise RuntimeError("judge exploded")
        return item

    with pytest.raises(RuntimeError, match="judge exploded"):
        run_bounded(plan, "judge-calls", range(5), boom)


def test_run_bounded_unknown_point_refused() -> None:
    with pytest.raises(BoundedFanoutError, match="not declared"):
        run_bounded(honest_plan(), "ghost", range(3), lambda i: i)


def test_strict_json_rejects_bool_ceiling_and_duplicate_keys() -> None:
    config = {
        "name": "x",
        "total_ceiling": True,
        "total_rationale": TOTAL_RATIONALE,
        "points": [],
    }
    with pytest.raises(BoundedFanoutError, match="integer ceiling"):
        plan_from_json(json.dumps(config))
    with pytest.raises(BoundedFanoutError, match="duplicate JSON key"):
        plan_from_json('{"name": "a", "name": "b"}')
    with pytest.raises(BoundedFanoutError, match="not valid JSON"):
        plan_from_json("{nope")


def test_recorded_example_plan_passes() -> None:
    example = (
        Path(__file__).resolve().parents[1] / "examples" / "bounded-fanout-plan.json"
    )
    plan = plan_from_json(example.read_text(encoding="utf-8"))
    report = audit_plan(plan)
    assert report.verdict is Verdict.PASS
    # case 8*(1+4)=40 plus artifact root 2.
    assert report.worst_case_inflight == 42


@settings(max_examples=50, deadline=None)
@given(
    case_ceiling=st.integers(min_value=1, max_value=16),
    judge_ceiling=st.integers(min_value=1, max_value=16),
    extra_total=st.integers(min_value=0, max_value=64),
)
def test_worst_case_formula_and_total_gate(
    case_ceiling: int, judge_ceiling: int, extra_total: int
) -> None:
    worst = case_ceiling * (1 + judge_ceiling)
    plan = FanoutPlan(
        name="prop",
        points=(
            FanoutPoint(
                "case", FanoutKind.COMPUTE, case_ceiling, COMPUTE_RATIONALE, BoundAxis.CPU
            ),
            FanoutPoint(
                "judge",
                FanoutKind.JUDGE_CALL,
                judge_ceiling,
                JUDGE_RATIONALE,
                BoundAxis.RATE_LIMIT,
                parent="case",
            ),
        ),
        total_ceiling=worst + extra_total,
        total_rationale=TOTAL_RATIONALE,
    )
    report = audit_plan(plan)
    assert report.worst_case_inflight == worst
    assert report.verdict is Verdict.PASS
    tight = replace(plan, total_ceiling=worst - 1) if worst > 1 else plan
    if worst > 1:
        assert FindingKind.TOTAL_EXCEEDED in kinds(tight)


def test_cli_exit_codes(tmp_path: Path) -> None:
    from agenteval_bench.bounded_fanout_cli import main

    example = (
        Path(__file__).resolve().parents[1] / "examples" / "bounded-fanout-plan.json"
    )
    assert main(["--plan", str(example)]) == 0

    failing = tmp_path / "failing.json"
    failing.write_text(
        json.dumps(
            {
                "name": "x",
                "total_ceiling": 48,
                "total_rationale": TOTAL_RATIONALE,
                "points": [
                    {
                        "name": "compute-only",
                        "kind": "compute",
                        "ceiling": 8,
                        "rationale": COMPUTE_RATIONALE,
                        "bound_axis": "cpu",
                    }
                ],
            }
        ),
        encoding="utf-8",
    )
    assert main(["--plan", str(failing)]) == 1
    assert main(["--plan", str(tmp_path / "missing.json")]) == 2
    malformed = tmp_path / "malformed.json"
    malformed.write_text("{nope", encoding="utf-8")
    assert main(["--plan", str(malformed)]) == 2
