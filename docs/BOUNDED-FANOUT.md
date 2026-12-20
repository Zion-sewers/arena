# Bounded fan-out

Every parallel fan-out point in an eval harness declares an explicit
ceiling, the resource axis that bounds it, and a rationale, before any
case runs. No unbounded fan-out, and no magic constant without a
stated rationale.

Source mechanism: Fluent Python 2e, ch.20 "Concurrent Executors"
(established: the stdlib `ThreadPoolExecutor` default
`min(32, os.cpu_count() + 4)` carries a stated rationale, and explicit
caps exist to avoid launching too many threads with their memory
overhead; adaptation: the declaration schema, judge/compute
separation, and nested-product total below are this harness's own).

## The declaration

A `FanoutPlan` (see `examples/bounded-fanout-plan.json`) declares:

- One `FanoutPoint` per fan-out: name, kind (`case_dispatch`,
  `judge_call`, `compute`, `artifact_generation`), ceiling, rationale,
  and bound axis (`rate_limit`, `cost`, `cpu`, `memory`).
- A total ceiling with its own rationale, bounding the worst-case
  nested product. Nesting multiplies: 8 case workers each spawning 4
  judge calls is 40 workers in flight, not 12.
- Explicit absent-kind declarations. Judge-call and compute fan-out
  must each be declared or declared absent with a rationale. Silence
  about judge calls is how an unbounded judge fan-out ships.

## The gate

`audit_plan` checks deterministically, before any case runs:

- Missing or stub rationale, non-positive ceiling, duplicate point.
- Axis mismatch: judge calls are bound by rate limits or cost, never
  CPU; compute is bound by CPU or memory, never a rate limit.
- Separate ceilings, separate rationales: a compute ceiling reusing a
  judge rationale verbatim fails. The same ceiling value with
  different rationales is legal; the gate enforces separation of
  reasoning, not different numbers.
- Nested worst case above the total ceiling, unknown parents, cycles.
- The JSON config schema rejects unknown keys, so a single global
  `ceiling` key cannot parse at all.

`run_bounded` refuses a failing plan (zero items run), then executes
through a pool sized exactly at the declared ceiling and measures peak
in-flight work. Injecting 10x cases does not increase the worker
count; the regression test asserts ceiling, peak, and distinct
workers all stay at the declaration.

## Limits

The gate checks declarations and enforces the ceiling at the points
that run through `run_bounded`. It cannot see fan-out that bypasses
the runner, and it cannot check that a rationale is true: a stated
rate limit is the declarer's claim, not a measured provider limit.
The demo and example are synthetic fixtures proving gate mechanics.
