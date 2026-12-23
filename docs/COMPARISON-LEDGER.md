# Comparison ledger + multiplicity control (arena#94)

A benchmark campaign tries K configurations and reports the best as
the new baseline. With K draws from pure noise the best crosses
P<0.05 by chance alone: a winner declared from nothing.
Spiegelhalter, *The Art of Statistics* ch.10: 8,064 fMRI tests at
P<0.001 produced 16 "significant" voxels in a dead salmon, and ASA
principle 4 says the number of tests done is part of the result.
Pre-specification (#48) and evidence-gain promotion (#51) do not
record the search budget of a campaign. This gate does, before
results exist.

## Two phases

Planning and results are separate types with a seal between them.
A `PlannedComparison` carries identity only: entry, config, kind
(config / subset / metric / seed re-roll), and variant (the seed,
the subset, the metric name). It has no delta, so it can be
registered before anything is evaluated. `seal()` freezes the
planned set, K, and alpha; the plan digest (order-insensitive
SHA-256 over campaign, alpha, and planned identities) is the
commitment to pin at campaign start, in a commit or run manifest.
The CLI does phase one: `comparison-ledger --case plan.json
--plan-only` seals the declared plan and prints the digest to pin
before evaluating anything.
Only then does `record()` accept results, by planned entry_id.
Registering after the seal, recording before it, recording an
unplanned entry, and recording twice are all refused. A planned
comparison with no recorded result still counts in K: not reporting
losers does not shrink the budget.

The one-sided p-value is derived from delta / standard_error inside
the gate, never supplied by the caller. Direction is one-sided by
design: the claim "better than baseline" is declared before
results. The derivation assumes an approximately normal delta
estimator with the recorded standard error, and that assumption
travels in every report.

## Why Bonferroni, not FDR

The gated claim is a single crowned winner, so the error rate that
matters is family-wise. Benjamini-Hochberg controls the expected
false-discovery proportion among rejections, a different estimand;
for a best-by-delta claim under heterogeneous standard errors its
adjusted value can pass where Bonferroni refuses, it can be
inflated by padding the ledger with near-duplicates, and it needs
dependence assumptions configs sharing a baseline do not promise.
Bonferroni needs no dependence assumption and padding only makes it
stricter. The issue allows either; this gate chooses Bonferroni.

## Rules

- An unregistered claim is a gate failure (`unregistered_claim`),
  not a softer violation. So are a planned claim with no recorded
  result (`missing_result`), claiming a non-best entry (`not_best`),
  and a tie for best (`tie_for_best`). An empty ledger is UNKNOWN,
  never a vacuous pass.
- The digest pin is required, and it is out-of-band only. Without
  `expected_digest` a claim fails as `unpinned_plan`; a rebuilt
  ledger with shrunken K, changed alpha, or swapped identities
  fails as `digest_mismatch`. The CLI takes `--expect-digest`; a
  case file carrying its own pin is refused, because a pin stored
  beside the plan it pins is self-attestation.
- Every planned comparison must report. A claim while planned
  entries lack results fails as `incomplete_results`: best among
  the recorded subset is not best of the planned campaign. The
  headline always reads best recorded among R recorded of K planned
  at the declared alpha, and alpha above 0.5 is refused.
- The report prints K beside the headline delta always, crowned or
  refused, names the uncorrected best with raw and adjusted
  p-values, states the delta that would have been required to pass,
  names the legitimate next moves after a refusal, and carries its
  assumptions in the artifact.

## Evidence

Seeded adversarial case, in the test suite and the demo: 20 configs
planned and sealed, then pure-noise results (deltas drawn N(0, 0.1),
seed 0). Best delta +0.2404, raw p=0.0081, Bonferroni adjusted
p=0.1621: refused, with required delta about +0.281. A real
0.3-sigma effect (delta 0.3, standard error 0.1, z=3) in a same-size
ledger: adjusted p=0.027, crowned. Recording only the noise winner
against the full sealed plan is still refused at K=20. A K=1 rebuild
fails against the pinned digest. Property tests pin adjusted p
above raw p and that planning more null comparisons never helps a
fixed claim.

## Honesty limits

The ledger records the comparisons it is told about. A campaign that
evaluates configurations off-ledger defeats any ledger; the sealed
digest pin makes the declared budget checkable against a
campaign-start commitment, it cannot observe undeclared runs. The
standard error is caller-recorded, so a shrunken standard error
manufactures significance; results attach to planned identities a
reviewer can audit. The crowned delta is the selected maximum,
biased upward as an effect estimate; the gate controls the crowning
decision, not the estimate.

## Run it

```
PYTHONPATH=src python -m agenteval_bench.comparison_ledger_demo
agenteval-bench comparison-ledger --case examples/comparison-ledger-case.json --expect-digest 17114625aac0e064affda1a19caed36b8a94e3460d50d6f75e6773e2ff7eeaa7
agenteval-bench comparison-ledger --case examples/comparison-ledger-refused-case.json --expect-digest 15ca3c4412e62fe5d7289ef6666fc144318d5eeafd9fc61067c2413ae66b3018
```

Exit 0 PASS (winner crowned), 1 FAIL or UNKNOWN, 2 bad input. The
refused example exits 1: the noise winner is named and refused.
