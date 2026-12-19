# Positional hallucination probe (issue #78)

Source: eval_4 ch.4, "hallucination rate by output position is a
diagnostic signal that most teams do not track but should" (book
identity unverified, chapter text only; adaptation). In longer
outputs, unverified claims may cluster toward the tail. Weakening
visual conditioning is one plausible explanation, alongside task
structure, decoding behavior, and list-completion effects. This probe
measures the curve; it does not identify the cause, and no output of
it licenses a causal claim about why a tail degrades.

## What is recorded

Every evaluated claim is a typed record: case id, slice, the token
position of the claim's first token, the output length in tokens, a
closed verification status (`verified` / `unverified`), and the
verification source. `unverified` means checked and failed
verification, never unchecked; a claim nobody checked must not be
recorded as unverified, and the declared source makes that auditable.
Normalized position is `token_position / output_length_tokens`.

## The curve and the declared test

The hallucination-rate curve over normalized position is computed
**per slice, always**. The aggregate curve is printed as context only
and never flags or clears a slice: pooling masks slice-concentrated
degradation. A slice-concentrated pattern and a uniform pattern are
different observations that suggest different follow-up experiments;
neither identifies a mechanism on its own. A report with no slice
curves cannot be constructed.

The declared slope test is a within-case permutation test on the
linear-probability slope of unverified status against normalized
position, one-sided, seeded, with the repetition count declared in
the policy. Labels permute inside each case, so case mix (hard cases
producing more tail claims) cannot manufacture a positional signal.
Alpha is Bonferroni-corrected across slices by default; if the
corrected alpha falls below the permutation resolution, the slice is
`unmeasured`, never silently `no-signal`.

A slice flags `tail-degradation` only when all three hold: the test
rejects at the corrected alpha, the slope is positive, and the
tail-third minus head-third rate exceeds the configured margin
(default 0.10). Thin slices (too few claims, cases, or head/tail
claims) are `unmeasured`. A slice where every claim is unverified is
`unmeasured`, not clean: the head is already broken and a length
policy is not the fix.

## Length-conditional policy

A flagged slice forces a recorded length-policy decision:
`max-output-length-cap` (with the cap in tokens; an unnumbered cap,
or a cap at or above the longest observed output, is refused),
`mid-generation-reanchoring` (with the re-anchor interval), or
`decoding-strategy-change` (with the named change). Every decision
is bound to the report digest of the exact claims and policy it
answers; a pre-written or reused decision does not clear a flag.
The run review fails when a flagged slice has no such decision.
Flagged slices carry a suggested cap derived from the first degraded
bin edge at the slice median length, so the number starts from the
curve, not intuition; coverage truncated by a cap is not measured. The decision is recorded, not
applied: this harness has no deployment surface to cap.

## Limits

- Normalized position mixes absolute lengths: 0.9 of 100 tokens and
  of 4000 tokens are the same x. The report carries mean output
  length per slice for cap decisions.
- Claims are the unit, cases are the permutation block. Dependence
  between claims of one case beyond its base rate (an early error
  cascading) is not modeled.
- Labels are only as good as the verification source; the metric is
  filed SOFT in the metric ledger (`positional_hallucination_rate`).

## Use

```bash
agenteval-bench positional --claims examples/positional-case.json
PYTHONPATH=src python -m agenteval_bench.positional_hallucination_demo
```

Exit 0 = run review pass, 1 = flagged slice without a recorded
decision, 2 = unmeasured or bad input. Input is
`{"claims": [...], "decisions": [...]}`; see
`examples/positional-case.json` (synthetic data, generated to flag
the complex slice; it is not recorded model output). Complements trace coherence
(issue #62, coherence within a chain, no positional dimension).
