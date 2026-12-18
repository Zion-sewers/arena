# Expected-cost regression gate (arena#59)

Source: AIGUIDE ch.11 "From Compute to Cost" (O'Reilly, Nicole
Koenigstein), Table 11-3 pattern. Production cost is driven by
expected workload, not worst-case execution: a conditional step costs
what it triggers, not what it could trigger. Accuracy without a cost
budget is not a deployable result.

## The model

Every step of an instrumented run logs one event per request:
triggered?, gross calls issued, how many of those were served from
memoization, and the deployment tier (`managed_api` or `self_hosted`).
The expected-calls table is, per step:

```
expected_calls(step) = P(triggered) x calls_when_triggered
                       x (1 - memoization_rate)
```

summed over steps into expected calls per request. Retrieval
triggered 80% of the time with 25% of its calls memoized contributes
0.8 x 1 x 0.75 = 0.6 expected calls, not 0.8 and not 1.

The decomposition is exact, not fitted: with
`memoization_rate = memoized / gross` over triggered requests, the
product equals net calls (gross minus memoized) over total requests.
The three factors say where the cost sits (triggering, fan-out, cache
misses); the total is the measured mean. The property test pins the
identity over generated logs.

Two contract decisions keep the numbers honest:

- The request count is declared by the caller, never inferred from
  the log. A request that triggered nothing logs no events and would
  vanish from an inferred denominator, inflating every rate.
- A contradictory log is refused, not averaged: memoized above gross,
  calls on an untriggered step, a triggered step with zero calls, or
  a duplicate (request, step) event all fail at the boundary.

## The gate

A benchmark declares an expected-calls budget per request
(`CostBudget`). `check_cost_budget` FAILs a run over budget even when
quality improved; the quality delta is printed next to the verdict,
never netted against cost. Equal to the budget passes: it is a
ceiling, not a target.

```
agenteval-bench cost --events examples/cost-run.json --budget 3.0
# exit 0 PASS, 1 FAIL (over budget), 2 bad input
```

The demo (`python -m agenteval_bench.expected_cost_demo`, gated in
CI) runs a seeded 100-request multi-step log: baseline 3.9 expected
calls passes a 4.0 budget; an always-on-reflection variant at 6.5
FAILs with quality flat and FAILs again with quality improved, which
is the acceptance proof that the gate fires on cost, not quality.

## Pareto reporting

`pareto_frontier` reduces (quality, expected cost) pairs to the
non-dominated frontier (higher quality, lower cost) and names the
dominated points. Equal points both stay: dropping one would hide a
real alternative. Comparisons belong on the frontier, not on quality
alone.

## Topology awareness

Every event records its tier because the regimes price differently:
managed API cost scales continuously, self-hosted cost rises in
discrete GPU steps (the chapter's Figure 11-4 point). A step that ran
on both tiers inside one run is reported as mixed-regime by name,
never silently averaged into one regime. This module counts calls; it
does not price them, and token budgets are out of scope for this unit.

## Memoization credit

The memoization rate is measured from the log, so an agent with
decision caching earns exactly the (1 - rate) term its run produced.
Cache benefit is never an assumed input.

## Evidence

- adaptation: AIGUIDE ch.11 Table 11-3 expected-calls model and
  Figure 11-4 topology breakeven, applied as a regression gate.
- established: expected-value accounting for conditional workflows;
  Pareto comparison of quality vs cost.
- unverified: the chapter's numeric example is illustrative, not a
  measured baseline. Every number printed here is measured from the
  events given; the demo's 0.6 retrieval row reproduces the chapter's
  shape from its own seeded log, it does not cite the chapter as fact.

Related: #46 (controlled experiment discipline; cost is another
outcome to control), #39 (tiered eval pipeline; the cost gate can sit
at the smoke tier).
