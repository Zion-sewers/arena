# Query-expansion attribution eval (arena#86)

Aggregate hit rate never says what query expansion itself added. A
strategy can post a great hit rate while its expansion contributes
pure distractors the generator happens to ignore, at real latency
and index-noise cost. This eval attributes retrieval outcomes to
the expansion step, deterministically, from retrieval sets plus
relevance labels. No judge is involved.

## Mechanism

Per case and strategy, against the raw-query retrieved set:

- **Expansion-introduced chunks**: expanded minus raw (set
  difference).
- **Expansion-attribution precision**: the relevant fraction of the
  introduced chunks. Pooled over the suite for the gate and the
  ranking; the per-case macro mean is reported beside it.
- **Expansion coverage delta**: relevant chunks the raw query
  missed that expansion recovered, minus relevant chunks expansion
  displaced. Net, not gross.

Three named strategies are always present: `keyword-expansion`,
`llm-rewrite`, `pseudo-relevance-feedback`. A case missing one, or
naming a fourth, is malformed, so the ranking cannot quietly drop a
loser. Ranking is deterministic: pooled precision descending, then
net coverage delta descending, then strategy name.

## Gate

- Suite of at least 50 cases (fixed in code).
- The suite must contain distractor-heavy cases where some
  strategy's per-case introduced precision falls below the floor on
  at least 3 introduced chunks. A hurt-free suite is UNKNOWN: the
  gate was never shown able to trip.
- Every strategy's pooled introduced precision must meet the floor
  (default 0.5, configurable in (0, 1]).
- A strategy with negative net coverage delta FAILs even at perfect
  introduced precision.
- Introducing nothing is not precision: below 25 introduced chunks
  a strategy has no measured precision, ranks last, and the verdict
  is UNKNOWN.

## Run

```
agenteval-bench expansion-attribution --case examples/expansion-attribution-case.json
PYTHONPATH=src python -m agenteval_bench.expansion_attribution_demo
```

Exit 0 PASS, 1 FAIL or UNKNOWN, 2 bad input. `--json` and `--out`
are supported like the other case commands.

## Limits

Relevance labels are taken as ground truth; label noise moves every
number. Attribution is set-level, not rank-level: a relevant chunk
introduced at rank 50 counts the same as at rank 1, so this
complements rank metrics rather than replacing them. The recorded
retrieval sets are validated, not the retriever that produced them.
This is complementary to groundedness measurement: that asks whether
the answer is faithful to the context; this asks what expansion
added to the context.
