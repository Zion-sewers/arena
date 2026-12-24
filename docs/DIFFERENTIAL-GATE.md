# Differential new-failure gate (arena#102)

Gate on failures new versus a live-equivalent baseline. Never gate
on absolute failure counts.

## Rule

The identical suite runs, or replays, against a live-equivalent
baseline and against the candidate. Both runs record per-case
outcomes over exactly the declared case set.

- `new_failures = candidate_failures - baseline_failures`
- `baseline_overlap = candidate_failures & baseline_failures`
- `fixed_failures = baseline_failures - candidate_failures`
- `culprit_set_size = len(new_failures)`

Any new failure is BLOCK, however small the absolute candidate
count. An empty delta is PASS, however large the baseline failure
count, and the report shows the baseline overlap the pass relied
on. Absolute counts are printed as context only.

## When the delta means nothing

Suite id mismatch, suite digest mismatch, baseline and candidate
being the same run, or either run not covering exactly the
declared cases is UNKNOWN. UNKNOWN blocks like BLOCK. It is never
read as an empty delta.

## CLI

```bash
agenteval-bench differential-gate --case examples/differential-gate-case.json
```

Exit 0 is PASS, 1 is BLOCK, 2 is UNKNOWN or bad input. The case
JSON carries `case_ids`, `baseline_kind` (`live` or
`replay_of_live`), and the two runs. It carries no verdict and no
counts; the decision is computed, never read. Unknown keys,
duplicate JSON keys, and non-`pass`/`fail` outcomes are refused.

## Honesty boundary

Outcomes are recorded judgments supplied by the caller. The module
computes and seals the differential decision; it does not execute
the suite and does not certify that recorded outcomes were honestly
produced. Reports carry a content hash and a module-private mint
token; forged, mutated, or subclassed reports do not verify.

Evidence: established (Software Engineering at Google, ch. 23,
differential and culprit-finding practice).
