# Boundary-error taxonomy and robustness budgets (arena#81)

Exact-span F1 hides why extraction failed and where it degrades.
Adaptation of eval_9 ch. 9 ("Evaluating Information Extraction and
Document-Understanding LLMs"): a missing currency symbol and a
truncated invoice number are both boundary errors with opposite
operational severity, and a model stable for seller names can
collapse on prices under scan noise while one blended
clean-to-noisy drop number shows nothing.

## Taxonomy

Every span failure is classified into a fixed set, per field, per
run. The report carries the per-field error-type distribution, not
just a score.

| Error type | Meaning |
| --- | --- |
| `left_truncation` | Prediction inside the gold span, missing its left part |
| `right_truncation` | Prediction inside the gold span, missing its right part |
| `overextended` | Prediction strictly contains the gold span |
| `split_entity` | Several predictions overlap one gold span |
| `merged_entities` | One prediction overlaps several gold spans |
| `wrong_span_correct_label` | Shifted span: part missing, part extra, label right |
| `missing` | Gold span with no overlapping prediction (non-boundary) |
| `spurious` | Prediction overlapping no gold span (non-boundary) |

Matching precedence is declared: exact matches first, then merged
entities, then split entities, then one-to-one overlapping pairs by
descending overlap, then missing/spurious. A span truncated on both
sides is classified by its dominant missing side, with both counts
in the failure detail. Right offsets with the wrong label never
count as a boundary match.

## Severity is error-type x field

Gate budgets live at the (error-type, field) cell. A cell fails
when its failure rate (failures per gold span of that field, pooled
over clean and semantic-preserving runs) exceeds its budget. A rate
exactly at budget passes. Default budgets are severity-tiered:

| Severity | Default budget | Example |
| --- | --- | --- |
| critical | 0.01 | Truncated invoice number, merged prices |
| high | 0.03 | Overextended price, truncated product name |
| medium | 0.05 | Split product name, spurious price |
| low | 0.10 | Overextended product name (stray symbol, normalize) |

Critical fields are declared per case (`"critical": true`); explicit
`cell_gates` override any cell's budget, severity, or remediation.
Each failure carries a remediation action (normalize, validation
rule, prompt fix, schema redesign, human review); critical
failures route to human review. A field that appears in spans
without a declared spec, or with no gold spans, is UNKNOWN, never
a vacuous pass.

## Split robustness classes

Degradations split into two classes with different gates:

- `semantic_preserving` (mild blur, skew, compression): performance
  must not degrade. Per-field clean-to-noisy F1 drop is budgeted:
  0.03 for critical fields, 0.10 for standard fields, overridable
  per field with `drop_budget`. Excess drop on a critical field
  fails the gate even when the aggregate drop looks fine.
- `information_destroying` (severe blur, crop, unreadable regions):
  the model must degrade gracefully, never hallucinate a confident
  value. F1 drop is reported but not gated; abstaining (no
  prediction) is graceful, and a non-exact prediction at confidence
  at or above the threshold (default 0.8) is a hallucination
  failure. Cell budgets do not gate these runs: a missing span
  there is abstention, not a violation.

Overall verdict: FAIL if any cell, drop budget, or hallucination
check fails; else UNKNOWN if any field, cell, or drop is
unmeasured, or if no information-destroying run was measured
(graceful degradation untested is not a pass); else PASS. A cell
gate naming an undeclared field is refused, so a typo cannot
silently drop a budget.

Limits: predicted-span confidence defaults to 1.0 when omitted in
JSON, so every non-exact prediction on information-destroying
input counts as a hallucination unless the caller records real
confidence. Cell rates are raw proportions with no uncertainty
interval: one failure in 20 gold spans is a 0.05 rate and already
breaches the 0.01 critical budget, so small cases need explicit
cell gates or more spans. Split and merged failures count once
per event, however many gold spans they consume. Cell rates pool
clean and semantic-preserving runs; per-run distributions are
reported beside the pooled gate. The CLI registers
`boundary_error_cell_pass_rate` in the metric ledger.

## Run it

```bash
PYTHONPATH=src python -m agenteval_bench.boundary_errors_demo
agenteval-bench boundary-errors --case examples/boundary-errors-case.json
```

CLI exit codes: 0 on PASS, 1 on FAIL or UNKNOWN, 2 on bad input.
