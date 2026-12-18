"""Expected-cost regression gate tests (arena#59).

Negative controls are the point: a cost-inflated agent with flat or
improved quality must FAIL the gate (an accuracy-only gate passes it),
a contradictory log must be refused instead of averaged, and the
decomposition must reproduce the measured net-call mean exactly.
"""

from __future__ import annotations

import json

import pytest
from hypothesis import given, settings
from hypothesis import strategies as st

from agenteval_bench.expected_cost import (
    CostBudget,
    CostGateVerdict,
    DeploymentTier,
    QualityCostPoint,
    StepEvent,
    account_cost,
    check_cost_budget,
    events_from_json,
    pareto_frontier,
)

API = DeploymentTier.MANAGED_API
SELF = DeploymentTier.SELF_HOSTED


def _retrieval_events() -> tuple[StepEvent, ...]:
    # 100 requests, retrieval triggered 80, 20 of those memoized:
    # 0.8 x 1 x (1 - 0.25) = 0.6 expected calls (Table 11-3 shape).
    return tuple(
        StepEvent(
            request=r,
            step="retrieval",
            triggered=r < 80,
            calls=1 if r < 80 else 0,
            memoized_calls=1 if r < 20 else 0,
            tier=API,
        )
        for r in range(100)
    )


def test_chapter_shape_measured_from_log() -> None:
    report = account_cost(_retrieval_events(), requests=100)
    (step,) = report.steps
    assert step.trigger_probability == pytest.approx(0.8)
    assert step.calls_when_triggered == pytest.approx(1.0)
    assert step.memoization_rate == pytest.approx(0.25)
    assert step.expected_calls == pytest.approx(0.6)
    assert report.expected_calls_per_request == pytest.approx(0.6)


def test_declared_denominator_counts_silent_requests() -> None:
    # Same log, 200 declared requests: half triggered nothing at all.
    # An inferred denominator would report 0.6; the declared one 0.3.
    report = account_cost(_retrieval_events(), requests=200)
    assert report.expected_calls_per_request == pytest.approx(0.3)


@settings(max_examples=60, deadline=None)
@given(
    rows=st.lists(
        st.tuples(
            st.booleans(),
            st.integers(min_value=1, max_value=5),
            st.floats(min_value=0.0, max_value=1.0),
        ),
        min_size=1,
        max_size=40,
    )
)
def test_decomposition_equals_measured_net_mean(
    rows: list[tuple[bool, int, float]],
) -> None:
    events = tuple(
        StepEvent(
            request=i,
            step="step",
            triggered=triggered,
            calls=calls if triggered else 0,
            memoized_calls=int(calls * frac) if triggered else 0,
            tier=API,
        )
        for i, (triggered, calls, frac) in enumerate(rows)
    )
    report = account_cost(events, requests=len(rows))
    measured = sum(e.net_calls for e in events) / len(rows)
    assert report.expected_calls_per_request == pytest.approx(measured)


def _agent(reflection_calls: int, reflection_always: bool) -> tuple[StepEvent, ...]:
    events: list[StepEvent] = []
    for r in range(50):
        events.append(StepEvent(r, "reasoning", True, 1, 0, SELF))
        triggered = reflection_always or r < 10
        events.append(
            StepEvent(
                r,
                "reflection",
                triggered,
                reflection_calls if triggered else 0,
                0,
                API,
            )
        )
    return tuple(events)


def test_cost_inflated_agent_trips_gate_with_flat_quality() -> None:
    budget = CostBudget(max_expected_calls_per_request=2.0)
    baseline = account_cost(_agent(2, False), requests=50)
    inflated = account_cost(_agent(3, True), requests=50)
    assert check_cost_budget(baseline, budget).verdict is CostGateVerdict.PASS
    flat = check_cost_budget(inflated, budget, quality=0.9, baseline_quality=0.9)
    assert flat.verdict is CostGateVerdict.FAIL
    assert flat.quality_delta == 0.0
    assert flat.over_by > 0


def test_quality_gain_does_not_buy_back_blown_budget() -> None:
    inflated = account_cost(_agent(3, True), requests=50)
    gate = check_cost_budget(
        inflated,
        CostBudget(max_expected_calls_per_request=2.0),
        quality=0.99,
        baseline_quality=0.9,
    )
    assert gate.verdict is CostGateVerdict.FAIL
    assert gate.quality_delta == pytest.approx(0.09)


def test_budget_ceiling_is_inclusive() -> None:
    report = account_cost(_retrieval_events(), requests=100)
    gate = check_cost_budget(report, CostBudget(max_expected_calls_per_request=0.6))
    assert gate.verdict is CostGateVerdict.PASS
    assert gate.over_by == 0.0


def test_memoization_credit_is_measured_not_assumed() -> None:
    plain = account_cost(_agent(2, False), requests=50)
    cached_events = tuple(
        StepEvent(
            e.request,
            e.step,
            e.triggered,
            e.calls,
            e.calls if e.step == "reasoning" and e.request < 25 else e.memoized_calls,
            e.tier,
        )
        for e in _agent(2, False)
    )
    cached = account_cost(cached_events, requests=50)
    reasoning = next(s for s in cached.steps if s.step == "reasoning")
    assert reasoning.memoization_rate == pytest.approx(0.5)
    assert cached.expected_calls_per_request == pytest.approx(
        plain.expected_calls_per_request - 0.5
    )


def test_mixed_regime_step_is_named_not_averaged() -> None:
    events = (
        StepEvent(0, "reasoning", True, 1, 0, API),
        StepEvent(1, "reasoning", True, 1, 0, SELF),
    )
    report = account_cost(events, requests=2)
    assert report.mixed_regime_steps == ("reasoning",)
    assert "mixed-regime" in report.summary()


def test_pareto_frontier_names_dominated() -> None:
    report = pareto_frontier(
        (
            QualityCostPoint("cheap-weak", 0.80, 1.0),
            QualityCostPoint("mid", 0.90, 2.0),
            QualityCostPoint("inflated", 0.90, 5.0),
            QualityCostPoint("best", 0.95, 4.0),
        )
    )
    assert [p.name for p in report.frontier] == ["cheap-weak", "mid", "best"]
    assert [p.name for p in report.dominated] == ["inflated"]


def test_pareto_equal_points_both_stay() -> None:
    report = pareto_frontier(
        (QualityCostPoint("a", 0.9, 2.0), QualityCostPoint("b", 0.9, 2.0))
    )
    assert [p.name for p in report.frontier] == ["a", "b"]
    assert report.dominated == ()


@pytest.mark.parametrize(
    "kwargs",
    [
        # memoized exceeds gross
        {"request": 0, "step": "s", "triggered": True, "calls": 1, "memoized_calls": 2, "tier": API},
        # untriggered but calls logged
        {"request": 0, "step": "s", "triggered": False, "calls": 1, "memoized_calls": 0, "tier": API},
        # triggered but zero calls
        {"request": 0, "step": "s", "triggered": True, "calls": 0, "memoized_calls": 0, "tier": API},
        # bool is not an int at the boundary
        {"request": 0, "step": "s", "triggered": True, "calls": True, "memoized_calls": 0, "tier": API},
        # tier must be the enum, not a string
        {"request": 0, "step": "s", "triggered": True, "calls": 1, "memoized_calls": 0, "tier": "api"},
    ],
)
def test_contradictory_events_refused(kwargs: dict[str, object]) -> None:
    with pytest.raises((TypeError, ValueError)):
        StepEvent(**kwargs)  # type: ignore[arg-type]


def test_duplicate_and_out_of_range_events_refused() -> None:
    event = StepEvent(0, "s", True, 1, 0, API)
    with pytest.raises(ValueError, match="duplicate"):
        account_cost((event, event), requests=2)
    with pytest.raises(ValueError, match="outside"):
        account_cost((StepEvent(5, "s", True, 1, 0, API),), requests=2)
    with pytest.raises(ValueError, match="non-empty"):
        account_cost((), requests=2)
    with pytest.raises(ValueError, match="requests"):
        account_cost((event,), requests=0)


def test_events_from_json_round_trip_and_strictness() -> None:
    payload = {
        "requests": 2,
        "events": [
            {
                "request": 0,
                "step": "retrieval",
                "triggered": True,
                "calls": 2,
                "memoized_calls": 1,
                "tier": "managed_api",
            },
            {
                "request": 1,
                "step": "retrieval",
                "triggered": False,
                "calls": 0,
                "memoized_calls": 0,
                "tier": "self_hosted",
            },
        ],
    }
    events, requests = events_from_json(json.dumps(payload))
    assert requests == 2
    assert account_cost(events, requests=requests).expected_calls_per_request == 0.5

    bad = json.loads(json.dumps(payload))
    bad["events"][0]["tier"] = "gpu"
    with pytest.raises(ValueError, match="tier"):
        events_from_json(json.dumps(bad))
    bad = json.loads(json.dumps(payload))
    bad["events"][0]["extra"] = 1
    with pytest.raises(ValueError, match="keys"):
        events_from_json(json.dumps(bad))
    bad = json.loads(json.dumps(payload))
    bad["requests"] = "2"
    with pytest.raises(TypeError, match="requests"):
        events_from_json(json.dumps(bad))


def test_invalid_budget_and_points_refused() -> None:
    with pytest.raises(ValueError):
        CostBudget(max_expected_calls_per_request=-1.0)
    with pytest.raises(ValueError):
        CostBudget(max_expected_calls_per_request=float("inf"))
    with pytest.raises(ValueError, match="non-empty"):
        pareto_frontier(())
    with pytest.raises(ValueError, match="duplicate"):
        pareto_frontier(
            (QualityCostPoint("a", 0.9, 1.0), QualityCostPoint("a", 0.8, 2.0))
        )
