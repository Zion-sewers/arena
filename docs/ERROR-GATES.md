# Error-class gates and edge-case budgets

Aggregate scores hide where it hurts. Average accuracy can improve
while a rare high-severity failure class regresses, and a single
headline number cannot tell the difference. This surface writes the
release gate at the error-class level instead (arena#75).

## Mechanism

- **Taxonomy first.** Every error class is declared with a severity
  (`low`, `medium`, `high`, `critical`), a written severity
  definition, a maximum rate over the run, and a regression
  tolerance against the baseline. A class without a severity
  definition is refused at construction.
- **Near-zero high severity.** `high` classes may declare at most a
  1% rate and `critical` at most 0.1%; any positive regression
  tolerance for a high-severity class is refused. A small drop in a
  low-severity slice can be acceptable; even a tiny increase in a
  high-severity class is release-blocking.
- **Edge-case budgets per slice.** Each slice declares a severity, a
  definition, a maximum error rate, and a maximum error count.
  Long-tail failures may be acceptable at small rates when
  low-severity; high-severity slices have near-zero tolerance. A
  slice with no declared budget is `UNKNOWN`: unbudgeted is
  unmeasured, and unmeasured blocks like a failure.
- **Regression pack per run.** Every evaluation emits the pack:
  confusion matrix, per-class and per-slice findings against their
  gates, top high-severity errors, and the reviewed representative
  examples. Every high-severity error in the candidate must appear
  in the reviewed set or the pack is incomplete (`UNKNOWN`).
  Reviewed ids that do not exist in the candidate are also
  `UNKNOWN`; review is an explicit input, never assumed.
- **Aggregate is dashboard only.** Baseline and candidate accuracy
  are recorded in the pack and never decide the verdict. A run that
  improves averages but regresses any high-severity error class
  fails the gate. This is pinned by an adversarial test and by the
  demo.
- **Coverage is comparable or it is UNKNOWN.** Baseline and
  candidate must cover the same example ids with the same slice and
  expected label per example, and every budgeted slice must be
  present in both runs. Dropping the dangerous slice, shrinking the
  candidate to easy examples, or relabeling an example into a
  looser budget cannot produce a pass.
- **Taxonomy drift is visible.** An observed error class absent
  from the taxonomy is `UNKNOWN`, never silently dropped. Empty
  runs are `UNKNOWN`. Every wrong observation must name its error
  class; an unclassified error is refused, because the gate cannot
  see what is not classified.

## Use

```bash
agenteval-bench error-gates --case examples/error-gates-case.json
agenteval-bench error-gates --case examples/error-gates-case.json --json
agenteval-bench error-gates --case examples/error-gates-case.json --out pack.json
PYTHONPATH=src python -m agenteval_bench.error_gates_demo
```

Exit codes: 0 `PASS`, 1 `FAIL`, 2 `UNKNOWN` or bad input. `UNKNOWN`
blocks progression exactly like `FAIL`; it is a distinct exit
because the remedy is measurement (declare the budget, review the
examples, extend the taxonomy), not a model fix. When both fire,
the verdict is `FAIL` and the `UNKNOWN` reasons stay listed in the
pack. The summary print is a view; `--json` / `--out` emit the full
pack (confusion matrix, findings with severity definitions,
reviewed examples).

Limits, stated plainly: with no high-severity errors the reviewed
set may be empty, so review is only enforced where high-severity
errors exist. A harmful output carrying the expected label cannot
carry an error class and is unrepresentable here. Rates are over
the recorded observations with counts beside them; a zero count on
a thin run is measured-zero, not a population guarantee.

## Evidence level

Adaptation. The mechanism (error-class gates, severity budgets,
per-run regression pack) is adapted from a training-time evaluation
chapter; thresholds, caps, and verdict rules are this module's own
and are pinned by `tests/test_error_gates.py`. Complementary to the
Simpson-safe aggregation surface: that one guards aggregation
against reversal paradoxes, this one decides how the gate itself is
written.
