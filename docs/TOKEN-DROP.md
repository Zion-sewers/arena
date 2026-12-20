# Token drop-rate battery (arena#84)

In a mixture-of-experts system each expert has a fixed capacity per
forward pass. When too many tokens route to the same expert, the
overflow tokens are dropped, rerouted to a secondary expert, or
processed through a fallback path. A token that never reaches its
selected expert carries a weaker representation, degrading reasoning,
factual consistency, fluency, and format fidelity, most visibly
where routing pressure accumulates. [established, eval corpus ch.7]

The failure this battery catches: an aggregate drop rate that looks
acceptable while one deployment slice collapses. Folding dropping
into generic routing accuracy hides exactly that slice. [adaptation]

## What a case records

Per run, drop telemetry partitioned by each of four dimensions:
sequence length, token position, task type, and serving load. Each
slice records `tokens_total`, `dropped`, `rerouted`, and `fallback`
counts (disjoint outcomes; only `dropped` counts against the
drop-rate budget, and the degraded rate, dropped + rerouted +
fallback, is reported beside it so drops cannot be laundered into
reroutes). Each slice pairs its telemetry with output metrics:
factual accuracy, reasoning consistency, hallucination rate,
latency, and completion quality. A baseline run's slices are
recorded alongside for attribution. Thresholds (slice drop-rate
budget, minimum tokens per slice, attribution delta, degradation
epsilon, latency ratio) are declared in the case, with visible
defaults in `Thresholds`.

## Rules

- A missing stratification dimension is UNKNOWN, never a vacuous
  pass. Each dimension must partition the same token set:
  per-dimension totals must agree exactly or the case FAILs as
  inconsistent telemetry.
- Any slice past the drop-rate budget FAILs. When the overall rate
  stays inside budget, the finding is named a masked slice
  collapse.
- A slice below the minimum token count is UNKNOWN evidence, not a
  clean zero.
- Attribution: against the baseline, a slice whose output degrades
  beyond epsilon must show a drop-rate rise at or above the
  attribution delta, or the degradation is unexplained and FAILs.
  It may not be dismissed as noise, and it may not be blamed on
  dropping without the drop change to show for it. No baseline
  means attribution was not checked: UNKNOWN, never PASS.

## Use

```
agenteval-bench token-drop --case examples/token-drop-case.json
PYTHONPATH=src python -m agenteval_bench.token_drop_demo
```

Exit 0 PASS, 1 FAIL or UNKNOWN, 2 bad input. `--json` and
`--out report.json` emit the machine-readable report: per-slice
drop table beside the output-metric table, findings, and the
headline `token_drop_overall_rate`, which carries a metric-ledger
spec.

## Limits

This validates recorded telemetry, not the router. Telemetry that
undercounts drops is invisible without serving-stack
instrumentation. The thresholds are declared per case, so a lax
budget is visible in the record rather than hidden in code.
Attribution is a two-run comparison, not a causal estimate: it
settles whether degradation tracks the drop change, not whether
dropping caused it.
