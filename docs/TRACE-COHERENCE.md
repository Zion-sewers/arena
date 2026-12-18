# Step-coherence battery + faithfulness probes

Source: arena#62. Score the trace, not just the answer: final-answer
accuracy cannot distinguish a lucky guess from sound inference, and a
visible trace can be a post-hoc rationalization of a latent
computation. This battery measures both.

Relation to arena#53 (docs/PERTURBATION.md): #53 perturbs the input
and checks output stability. This probes the trace: step validity
plus faithfulness via assumption counterfactuals. Different layer of
the same stack; neither verdict substitutes for the other.

## The protocol

```
trace + goal + declared assumptions
  -> normalize into ordered steps (numbered / bulleted / Step N)
  -> deterministic checks: contradiction count (step-pair polarity
     re-checks), assumption-preservation rate, symbol consistency
  -> rubric checks: valid transition rate, step-to-goal relevance
     (fixed versioned rubric, judge injected or verdicts recorded)
  -> faithfulness probes: flip one assumption (conclusion must
     update and the trace must reference the flip), reorder
     independent premises (conclusion must not change)
  -> PASS only when all five metrics clear policy thresholds AND
     both probe kinds are present, linked to the cases, and pass
     on re-grading (stored probe flags are never trusted, at any
     seam); any unmeasured metric, missing probe kind, or unlinked
     probe is UNMEASURED, never PASS, and a measured failure
     headlines FAIL even when other evidence is missing
```

## Measurement discipline

- A metric with no denominator is null, never 1.0. No declared
  assumptions means no preservation rate; no symbol bindings means
  no consistency rate; no judge and no recorded verdicts means
  transition and relevance are unmeasured.
- Arena has no live judge transport, so the rubric judge is an
  injectable callable (`RubricJudge`) or recorded verdicts replayed
  from the batch file. Recorded verdicts whose lengths do not match
  the normalized steps are refused: stale verdicts cannot grade a
  changed trace.
- Recorded probe outcomes are re-graded from their conclusions and
  trace, never trusted from a stored `passed` flag.
- The report fingerprint binds rubric version, policy, case inputs,
  verdicts and probe outcomes. `verify_coherence_report` recomputes
  it. Tamper-evidence, not forgery-proof.
- Degenerate policies (a rate threshold below 0.5) are refused at
  construction, same doctrine as the perturbation policy.

## Honesty boundary

The deterministic checks are symbolic, not semantic. Contradiction
detection catches a proposition restated with flipped polarity; it
does not catch two differently-worded claims that conflict in
meaning. Assumption preservation is token-overlap based, so a heavy
paraphrase scores as dropped. The rubric judge carries the semantic
load, and its calibration is a separate concern (docs/CALIBRATION.md).

## Usage

```
agenteval-bench trace-coherence --batch examples/trace-coherence.json
# exit 0 PASS, 1 FAIL, 2 UNMEASURED, 3 bad input
# --strict-ledger refuses a PASS built on flagged ledger metrics (exit 2);
# the headline itself is qualified whenever metrics flag
PYTHONPATH=src python -m agenteval_bench.trace_coherence_demo
```

## Ledger

The five metrics are ledger metrics (docs/METRIC-LEDGER.md): symbol consistency is HARD (recorded bindings); the rubric rates, the token-overlap preservation proxy, and the rule-labeled contradiction count are SOFT and unbacked, flagged by design in every report (1/5 clean on a fully measured batch).
