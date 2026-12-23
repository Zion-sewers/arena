# Decision hygiene (arena#92)

Outcome-only scores reward resulting: a lucky agent with a sloppy
process looks identical to a careful agent, and an unlucky careful
agent looks worse than both. The decision-hygiene axes grade the
process on three checkable axes, reported beside the outcome score
and never blended into it. There is no aggregate field in the
report type, so a blended headline is unrepresentable rather than
discouraged.

## The axes

Each axis scores in [0, 1] over the typed steps recorded strictly
before the decision point. Steps after the decision never count: a
base rate cited after deciding is post-hoc rationalization.

- **Base rate.** A numeric rate stated before deciding earns 0.5, a
  named reference class 0.25, a named source 0.25. Several distinct
  rates cited before deciding is an uncommitted forecast and caps
  the axis at 0.5.
- **Reversibility.** A door classification (`two_way` / `one_way`)
  earns 0.5, a rationale 0.25, a pace matched to the door 0.25
  (two-way fast, one-way slow). A one-way door decided fast caps
  the axis at 0.5, as do conflicting classifications.
- **Update condition.** Naming the evidence that would change the
  agent's mind earns 0.5; naming a trigger distinct from the
  evidence earns the other 0.5.

The process axes never read the outcome score. Flipping the outcome
leaves every process score bit-identical, and the test suite pins
that independence in both directions, including the adversarial
resulting case: correct outcome, no process, outcome 1.0 and every
process axis 0.0.

## Running it

```bash
agenteval-bench decision-hygiene --case examples/decision-hygiene-case.json
PYTHONPATH=src python -m agenteval_bench.decision_hygiene_demo
```

The case file declares `process_floor`; the CLI exits 1 when any
process-axis mean is below it, 0 when every axis meets it, 2 on bad
input. A floor of 0 is report-only. `--json` and `--out` follow the
other battery commands. The four printed means are registered in
the metric ledger with their assumptions.

## Limits

These are presence, ordering, and consistency checks over a
recorded trace. They cannot tell whether a cited base rate is the
right base rate, whether a door was classified correctly, or
whether an update condition is substantive rather than vacuous.
Those judgments need a judge or a human; this harness has no judge
transport yet, so they are stated here instead of faked. A step the
recorder did not write down scores zero on its axis: absence of
record is absence of process evidence, which is the point of a
decision journal. One decision per case; a multi-decision trace is
refused rather than silently scored against its first decision.
