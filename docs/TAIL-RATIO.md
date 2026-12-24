# Tail-ratio gate (arena#107)

Suite scores are typically means or pass rates; latency, where
reported, rides along as an average. Nothing treated the shape of
the latency distribution as a gateable signal, so a system could
improve its reported average while its tail, the part users and
timeouts actually feel, degraded, and the suite certified an
improvement.

Percentile latencies matter more than averages (established
mechanism; the port to this bench is adaptation). System A averages
100ms with all requests between 90 and 110ms. System B averages
80ms but 5 percent of requests take 500ms. B has the better average
and the worse user experience. A P99/P50 ratio of 10x indicates
tail latency issues: most requests are fast, some experience
significant delays. SLA compliance is read at P95/P99, never at
the mean.

## Mechanism

- **Full-set percentiles.** Every latency-bearing run reports P50,
  P95, P99 and the derived tail ratio P99/P50 alongside any mean.
  Percentiles are nearest-rank over the full recorded latency set:
  the P99 of n records is the observed value at rank
  ceil(0.99 * n), and the P50 of an even-sized set is the lower
  median. No sampled tails, no interpolated latencies nobody
  measured. P95 is reported beside P99; the policy gates P99.
  The maximum is reported too, and an optional declared
  `sla_max_ms` gates it, since P99 alone leaves the top
  1 percent unbounded by construction.
- **Gate rule.** Bounds are declared per suite in `TailPolicy`
  (`sla_p99_ms`, `max_tail_ratio`, `min_samples`). A run fails if
  P99 exceeds the SLA bound OR the tail ratio exceeds the ratio
  bound, regardless of mean or median movement. Bounds are
  inclusive: equal to the bound passes.
- **Tail pathology.** A ratio breach is recorded as the named
  `tail-pathology` signal with the worst-slice breakdown: each
  slice (workload cell, case class) reports its own mean, P50,
  P99, ratio, and its share of the records above
  `max_tail_ratio * P50` and its excess-latency share above the
  tighter of the ratio and SLA thresholds; worst-slice ranking
  reads excess first, so a few catastrophic records outrank many
  barely-over-threshold ones. A legitimate bimodal workload shows up
  as two named slices, not as a silent pass or an unexplained
  fail. Attribution never rescues the headline: a declared slow
  slice explains the tail, the blended gate still cannot pass.
- **Mean-only reports refused.** `validate_reported_latency`
  refuses a reported summary carrying a mean without P50, P95,
  P99 and tail ratio, and recomputes every reported value from
  the full recorded set. A flattering summary pasted over a bad
  tail fails validation.
- **Regression, not trade-off.** `compare_tail_gate` classifies a
  candidate against a baseline under the same bounds. An improved
  mean with a breached tail is `REGRESSION`; the mean delta is
  reported and never outvotes the candidate verdict.
- **Insufficient samples.** Below the declared `min_samples`
  (default and floor 100: below that a nearest-rank P99 is the
  maximum, not a percentile) the verdict is UNKNOWN when no
  breach is observed: percentiles are still reported, the run
  cannot pass on a P99 the set cannot support. A breach already
  observed in the recorded set fails at any sample size;
  insufficient samples block certifying a pass, they never
  suppress a breach in hand. A declared `expected_samples`
  binds completeness the same way, and declared
  `declared_slices` in the policy bind attribution: records
  carrying an undeclared slice are refused.

Breach comparisons use exact Fraction arithmetic over the
recorded values, so a ratio near the bound is decided exactly
for the values as recorded. Comparison requires baseline and
candidate to record the same case ids in the same slices;
comparing different workloads is refused. Result types validate
their invariants on construction, so a PASS carrying a breach
cannot be constructed through the public seam.
Every quantity is bounded at the boundary: latency in
[1e-6, 1e12] ms, ratio bound in [1, 1e6], duplicate case ids
refused, duplicate JSON keys, non-finite constants, oversized
integer literals and unknown keys refused at the JSON boundary.

## CLI

```
agenteval-bench tail-ratio --case examples/tail-ratio-case.json [--json] [--out report.json]
```

Case file: `policy`, `records` (each `case_id`, `latency_ms`,
`slice`), optional `baseline_records`, optional `reported`
summary (validated against the records). Exit 0 PASS, 1 FAIL
(including a REGRESSION comparison), 2 UNKNOWN or bad input.

Demo: `python -m agenteval_bench.tail_ratio_demo` runs the A/B
pair: the mean gate crowns B, the tail gate passes A, rejects B,
records the comparison as a regression, and attributes a declared
slow slice by name while the headline still fails.

## Honest limits

Recorded latencies only: the gate reads the shape of what was
recorded, it cannot detect latencies the harness never recorded.
Slice labels are declared by the caller; attribution is derived
from the records, but a mislabeled slice misattributes. The
nearest-rank P99 at small n is coarse by construction, which is
why `min_samples` gates the verdict instead of pretending
precision. Bounds are declared per suite; the gate enforces the
declared bounds, it does not choose them.
