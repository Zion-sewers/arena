# Bounded fan-out

Every parallel fan-out point in an eval harness declares an explicit
ceiling, the resource axis that bounds it, its scope, and a rationale,
before any case runs. No unbounded fan-out, and no magic constant
without a stated rationale.

Source mechanism: Fluent Python 2e, ch.20 "Concurrent Executors"
(established: the stdlib `ThreadPoolExecutor` default
`min(32, os.cpu_count() + 4)` carries a stated rationale, and explicit
caps exist to avoid launching too many threads with their memory
overhead; adaptation: the declaration schema, scope semantics,
judge/compute separation, and discovery audit below are this
harness's own).

## The declaration

A `FanoutPlan` (see `examples/bounded-fanout-plan.json`) declares:

- One `FanoutPoint` per fan-out: name, kind (`case_dispatch`,
  `judge_call`, `compute`, `artifact_generation`), ceiling, rationale,
  bound axis (`rate_limit`, `cost`, `cpu`, `memory`), and scope.
- Scope decides what a ceiling means. `global` caps concurrent work
  at the point across the whole run: 4 concurrent judge calls per
  provider key stays 4 however many case workers ask. `per_parent`
  caps each parent worker's fan-out and multiplies: 8 case workers
  each spawning 4 judge calls is 32 judge calls, priced as a product
  in the worst case.
- A total ceiling with its own rationale, bounding the worst-case
  in-flight worker count with per-parent products included.
- Explicit absent-kind declarations. Every kind must be declared or
  declared absent with a rationale. Silence about a kind is how an
  unbounded fan-out ships.

## The gate

`audit_plan` checks deterministically, before any case runs:

- Missing or stub rationale, non-positive ceiling, duplicate point.
- Axis mismatch: judge calls are bound by rate limits or cost, never
  CPU; compute is bound by CPU or memory, never a rate limit.
- Separate ceilings, separate rationales: a compute ceiling reusing a
  judge rationale verbatim fails. The same ceiling value with
  different rationales is legal; the gate enforces separation of
  reasoning, not different numbers. Rationale checking is
  presence-and-verbatim only: it cannot judge whether a rationale is
  true or merely paraphrased.
- Worst case above the total ceiling, unknown parents, cycles.
- The JSON config schema rejects unknown keys, so a single global
  `ceiling` key cannot parse at all.

`audit_source_tree` ties declarations to actual code: every
`ThreadPoolExecutor` / `ProcessPoolExecutor` construction in the
source tree must carry a `# fanout: <point>` marker naming a declared
point (the audited runner itself carries `# fanout-runner`), and must
pass an explicit `max_workers`. An undeclared executor site fails
the gate. CI runs this over `src/`, so new fan-out cannot land
undeclared.

## The runtime

One `FanoutRuntime` per harness run enforces the audited plan:
shared semaphores per global point plus one for the total ceiling,
so nested and concurrent invocations cannot multiply past a global
ceiling. A failing plan runs zero items. Submission is windowed
(at most `2 * ceiling` futures outstanding, items consumed lazily),
so queued work does not grow with case count; on error,
not-yet-started work is cancelled. Re-entering a point from inside
its own work raises instead of deadlocking. Injecting 10x cases does
not increase worker count flat, nested, or under concurrent
invocation; the regression tests assert all three.

## Limits

The discovery audit sees executor constructions, not every possible
fan-out mechanism: raw threads, asyncio tasks, subprocesses, and
fan-out inside third-party libraries are invisible to it. Results are
retained in memory by the caller-facing API. Compute points run on
threads, so a CPU-bound ceiling bounds concurrency but does not
deliver process-level parallelism under the GIL. A stated rationale
is the declarer's claim, not a measured provider limit. The demo and
example are synthetic fixtures proving gate mechanics. The CLI is a
standalone module entry point, not yet dispatched from the main
`agenteval-bench` command.
