"""Seeded end-to-end demo of the expected-cost regression gate (arena#59).

Runs a deterministic multi-step benchmark log (100 requests; router,
retrieval, reasoning, reflection, guardrails) through the cost
accounting, the budget gate, and the Pareto frontier. Exit 0 only if
every acceptance expectation holds:

- the baseline agent reports the expected-calls table, retrieval
  contributing 0.8 x 1 x (1 - 0.25) = 0.6 expected calls (the chapter's
  Table 11-3 shape, measured from this log, not copied as fact), and
  the total passes a declared budget;
- a deliberately cost-inflated agent (always-on reflection, 3 calls
  every request) trips the gate FAIL while quality stays flat, and
  also FAILs when quality improves: the gate fires on cost, not
  quality;
- a memoized variant earns measured credit: its memoization rate
  comes from the log and lowers expected calls below baseline;
- the Pareto frontier keeps baseline and memoized, and names the
  inflated agent dominated.

Any failure raises, so CI can gate on this demo directly.
"""

from __future__ import annotations

import sys

from agenteval_bench.expected_cost import (
    CostBudget,
    CostGateVerdict,
    DeploymentTier,
    QualityCostPoint,
    StepEvent,
    account_cost,
    check_cost_budget,
    pareto_frontier,
)

REQUESTS = 100
BUDGET = CostBudget(max_expected_calls_per_request=4.0)
QUALITY = 0.90


def _events(*, reflection: str, memoized_reasoning: bool = False) -> tuple[StepEvent, ...]:
    events: list[StepEvent] = []
    for request in range(REQUESTS):
        events.append(
            StepEvent(request, "router", True, 1, 0, DeploymentTier.MANAGED_API)
        )
        retrieval_triggered = request < 80
        events.append(
            StepEvent(
                request,
                "retrieval",
                retrieval_triggered,
                1 if retrieval_triggered else 0,
                1 if request < 20 else 0,
                DeploymentTier.MANAGED_API,
            )
        )
        events.append(
            StepEvent(
                request,
                "reasoning",
                True,
                1,
                1 if (memoized_reasoning and request < 50) else 0,
                DeploymentTier.SELF_HOSTED,
            )
        )
        if reflection == "conditional":
            triggered = request < 20
            events.append(
                StepEvent(
                    request,
                    "reflection",
                    triggered,
                    2 if triggered else 0,
                    0,
                    DeploymentTier.MANAGED_API,
                )
            )
        else:  # always-on, the cost-inflated agent
            events.append(
                StepEvent(request, "reflection", True, 3, 0, DeploymentTier.MANAGED_API)
            )
        events.append(
            StepEvent(
                request,
                "guardrails",
                True,
                1,
                1 if request < 10 else 0,
                DeploymentTier.MANAGED_API,
            )
        )
    return tuple(events)


def main() -> int:
    baseline = account_cost(_events(reflection="conditional"), requests=REQUESTS)
    print(baseline.summary())
    retrieval = next(s for s in baseline.steps if s.step == "retrieval")
    assert abs(retrieval.expected_calls - 0.6) < 1e-9, retrieval
    assert abs(baseline.expected_calls_per_request - 3.9) < 1e-9, baseline
    gate = check_cost_budget(baseline, BUDGET, quality=QUALITY, baseline_quality=QUALITY)
    print(gate.summary())
    assert gate.verdict is CostGateVerdict.PASS, gate

    inflated = account_cost(_events(reflection="always"), requests=REQUESTS)
    print(inflated.summary())
    flat = check_cost_budget(inflated, BUDGET, quality=QUALITY, baseline_quality=QUALITY)
    print(flat.summary())
    assert flat.verdict is CostGateVerdict.FAIL, flat
    assert flat.quality_delta == 0.0, flat
    improved = check_cost_budget(
        inflated, BUDGET, quality=0.95, baseline_quality=QUALITY
    )
    print(improved.summary())
    assert improved.verdict is CostGateVerdict.FAIL, improved

    memoized = account_cost(
        _events(reflection="conditional", memoized_reasoning=True), requests=REQUESTS
    )
    print(memoized.summary())
    reasoning = next(s for s in memoized.steps if s.step == "reasoning")
    assert abs(reasoning.memoization_rate - 0.5) < 1e-9, reasoning
    assert memoized.expected_calls_per_request < baseline.expected_calls_per_request

    pareto = pareto_frontier(
        (
            QualityCostPoint("baseline", QUALITY, baseline.expected_calls_per_request),
            QualityCostPoint("inflated", QUALITY, inflated.expected_calls_per_request),
            QualityCostPoint("memoized", 0.89, memoized.expected_calls_per_request),
        )
    )
    print(pareto.summary())
    assert [p.name for p in pareto.dominated] == ["inflated"], pareto
    print("expected-cost demo: all acceptance expectations hold")
    return 0


if __name__ == "__main__":
    sys.exit(main())
