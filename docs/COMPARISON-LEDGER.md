# Comparison ledger + multiplicity control (arena#94)

A benchmark campaign tries K configurations and reports the best as
the new baseline. With K draws from pure noise the best crosses
P<0.05 by chance alone: a winner declared from nothing.
Spiegelhalter, *The Art of Statistics* ch.10: 8,064 fMRI tests at
P<0.001 produced 16 "significant" voxels in a dead salmon, and ASA
principle 4 says the number of tests done is part of the result.
Pre-specification (#48) and evidence-gain promotion (#51) do not
record the search budget of a campaign. This gate does.

## What a case records

Per campaign: every evaluated comparison (configuration, subset,
metric, or seed re-roll) with its headline delta against the baseline
and its standard error, the declared alpha, the correction method
(`bonferroni` or `benjamini_hochberg`), and the claimed best entry.
The one-sided p-value is derived from delta / standard_error inside
the gate, never supplied by the caller, so a large delta with a huge
standard error cannot arrive wearing a small hand-written p-value.
The derivation assumes the delta estimator is approximately normal
with the recorded standard error; that assumption is named, not
hidden.

## Rules

- Register before claiming. A claim naming an entry that is not in
  the sealed ledger is a gate failure (`unregistered_claim`), not a
  softer violation.
- K is immutable once the campaign starts. The ledger is a frozen
  value; registration returns a new ledger and only before sealing.
  A sealed ledger refuses late entries, there is no removal, and
  every report carries a SHA-256 digest of the sealed entries, alpha,
  and method, so a rebuilt ledger with a shrunken K is visibly a
  different ledger.
- A best-config claim passes only after multiplicity control over K
  at the declared alpha, with the method chosen when the ledger is
  created. For the single smallest p-value, Bonferroni and
  Benjamini-Hochberg adjusted values coincide at K * p.
- Claiming a registered entry that is not the best delta fails
  (`not_best`); a tie for best delta crowns nobody
  (`tie_for_best`); an empty ledger is UNKNOWN, never a vacuous pass.
- The report prints K beside the headline delta always, crowned or
  refused. A refused report still names the uncorrected best, its raw
  p-value, and its corrected verdict (`multiplicity_refused` when the
  raw p-value looked significant and the adjusted one does not).

## Evidence

Seeded adversarial case, in the test suite and the demo: 20 pure-noise
configs (deltas drawn N(0, 0.1), seed 0) register K=20; the best
delta +0.2404 has raw p=0.0081 and Bonferroni adjusted p=0.1621, so
no winner is crowned. A real 0.3-sigma effect (delta 0.3, standard
error 0.1, z=3) in a same-size ledger has adjusted p=0.027 and
passes. Property tests pin adjusted p >= raw p under both methods
and that registering more null comparisons never helps a fixed claim.

## Honesty limits

The ledger records the comparisons it is told about. A campaign that
evaluates configurations off-ledger and registers only the winner
defeats any ledger; this gate makes the declared search budget
binding and auditable through the sealed digest, it cannot observe
undeclared runs.

## Run it

```
PYTHONPATH=src python -m agenteval_bench.comparison_ledger_demo
agenteval-bench comparison-ledger --case examples/comparison-ledger-case.json
```

Exit 0 PASS (winner crowned), 1 FAIL or UNKNOWN, 2 bad input.
