# Bounded fan-out (arena#90)

Every parallel fan-out in the harness declares an explicit ceiling
with a documented rationale. No fan-out is sized implicitly: not by
the machine (the stdlib `ThreadPoolExecutor` default is
`min(32, os.cpu_count() + 4)`, which scales with cores rather than
with the resource that binds the work), and not by the input (one
worker per case grows without bound as the suite grows).

## The declaration

Each fan-out point declares `{ceiling, rationale, bound_axis}`:

- `judge_calls` binds on `rate_limit_cost`: provider rate limits and
  per-call cost bound judge concurrency.
- `case_dispatch` (compute) binds on `cpu` or `memory`.

The two points carry separate declarations with separate rationales.
There is no single global ceiling field, and the axis rules make one
shared declaration invalid by construction: a declaration that binds
on `cpu` cannot serve judge calls, and one that binds on
`rate_limit_cost` cannot serve case dispatch.

In suite YAML:

```yaml
fan_out:
  judge_calls:
    ceiling: 4
    rationale: "Provider quota is 4 concurrent judge calls on this tier."
    bound_axis: rate_limit_cost
  case_dispatch:
    ceiling: 3
    rationale: "Agent function is thread-safe; 3 workers saturate local CPU."
    bound_axis: cpu
```

A `fan_out` block that is partial, carries an unknown point or key,
or omits a ceiling or rationale is refused at suite load. A
programmatically built suite is re-checked by the runner before any
case runs, including declarations mutated past the frozen-dataclass
guard. Suites without a `fan_out` block get the shipped defaults:
ceiling 1 (sequential) for both points, with the rationale recorded
in `default_fanout_config()`. Raising a ceiling is an explicit act
with its own rationale, never an implicit default.

## Dispatch

Case dispatch goes through `agenteval_bench.fanout.bounded_map`, the
only fan-out primitive. Live workers are `min(ceiling, item_count)`:
injecting 10x the cases cannot raise the worker count anywhere.
Results keep suite order, and the per-case RNG draw is taken in suite
order before dispatch, so a raised ceiling does not change recorded
draws. A ceiling of 1 keeps dispatch and scoring interleaved case by
case, exactly the pre-fan-out semantics: a scoring failure stops
the run before later agent calls are paid for. With a ceiling
above 1 the agent function must be thread-safe, every case is
dispatched before any scoring, and a failure surfaces at its suite
position only after all submitted work finishes, so later cases
may already have run (and been paid for) and one hung case delays
the error. That trade belongs in the rationale for raising the
ceiling. Each result records the declared ceilings in its details as
provenance.

## Limits

- This harness has no LLM-judge transport yet; the runner refuses
  judge-assigned cases rather than record a deterministic score under
  judge provenance. The judge-call ceiling is therefore declared and
  validated before every run but not yet exercised by a dispatch.
  The transport, when it lands, must dispatch through `bounded_map`
  with `config.judge_calls`, and it needs a run-scoped shared bound:
  ceilings here are per dispatch invocation, so judge calls nested
  inside parallel case dispatch would otherwise multiply the two
  ceilings and exceed the provider quota the judge ceiling protects.
  The recorded judge ceiling in result details is the declared
  ceiling, not evidence that a judge dispatch was exercised.
- `bounded_map` submits one future per item, so queued-future memory
  is O(item_count) even though live workers are capped. The ceiling
  bounds concurrency, not queue length.
- The check governs fan-out declared through this config and
  dispatched through `bounded_map`. It cannot stop code outside the
  harness from spawning its own unbounded threads.

Demo: `PYTHONPATH=src python -m agenteval_bench.fanout_demo`
measures peak live workers at 10 and 100 items under a declared
ceiling of 3 and shows both refusals.
