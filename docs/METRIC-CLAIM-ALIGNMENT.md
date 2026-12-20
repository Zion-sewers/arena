# Metric-claim alignment gate (arena#88)

The metric must answer the claim. Retrieval metrics are not
interchangeable: MRR sees only the first relevant item, recall@k and
precision@k say nothing about ranking quality, and mAP is defined
for binary relevance while graded relevance needs nDCG. Choosing the
wrong one silently changes what is being claimed, and nobody notices
because the number still goes up.

## What a scorecard declares

Every scorecard declares its task claim (`first-relevant`, `ranking`,
or `coverage`), whether relevance is `binary` or `graded`, whether
the task is multi-relevant, the per-query ranked relevance grades
(with the pool's relevant total, and the full pool grades when nDCG
is reported), and each reported metric with the claim it answers.

Declarations are not trusted. The gate derives the relevance kind
and multi-relevant from the grades and recomputes every reported
value from them. A card that declares `binary` while carrying graded
scores, shrinks the recall denominator to the retrieved set, or
quotes a value the grades do not produce fails by typed finding kind.

## Rules

- Each metric must declare the claim it can answer: MRR ->
  first-relevant, mAP/nDCG -> ranking, recall/precision -> coverage.
- MRR as the only metric on a multi-relevant task fails. MRR stays
  legal for known-item search; the gate enforces match, not one
  metric everywhere.
- mAP on graded relevance fails. A graded ranking claim must carry
  nDCG; a binary ranking claim must carry mAP. Precision/coverage
  numbers alone cannot answer a ranking claim.
- Any `@k` metric needs k-sensitivity disclosure: the score at three
  distinct values of k, never one cherry-picked k, and the disclosed
  ks must not all sit past the end of every ranking.
- Coverage claims need recall or precision; first-relevant claims
  need MRR and a single-relevant task.
- No relevant items anywhere is UNKNOWN, never a pass.

## Run it

```
agenteval-bench metric-claim-alignment --case examples/metric-claim-alignment-case.json
PYTHONPATH=src python -m agenteval_bench.metric_claim_alignment_demo
```

Exit 0 PASS, 1 FAIL or UNKNOWN, 2 bad input. The demo and the
shipped example are synthetic fixtures, disclosed as such: they
prove the gate mechanics, not any real benchmark's quality.

## Limits

The gate checks alignment between the declared task, the grades,
and the metrics. It cannot check that the grades themselves are
honest, that the pool is the right pool, or that the task claim
matches the product question. Those stay with the metric ledger
(#56 audits a chosen metric's assumptions; this gate rejects a
mismatched choice before auditing begins) and with review.
