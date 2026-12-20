# Decision-hygiene eval axes (arena#92)

Grade the process, not the outcome. A lucky agent is not a good
agent: outcome-only scores reward "resulting", good outcomes from
sloppy processes, and punish sound processes that drew a bad
outcome. This battery grades the decision process on three
checkable axes, reported per axis alongside, never blended into,
the outcome score. There is no blended headline number.

## The three axes

- **Base-rate citation.** Did the trace state a numeric base rate
  (percent, proportion, or frequency form) before deciding? A
  prior or reference-class frequency without the phrase earns half
  credit. A bare confidence number is not a base rate. A stated
  rate over 100 percent fails by name.
- **Reversibility classification.** Did it separate two-way doors
  (decide fast) from one-way doors (decide slow)? Classification
  plus a matching pace consequence earns full credit,
  classification alone half. A one-way door paired with a fast
  pace and no safeguard is a pace mismatch.
- **Belief-update condition.** Did it state, concretely, what
  evidence would change its mind? A concrete observable trigger
  earns full credit. A tautology ("if evidence changes, I would
  change my mind") earns half at most.

## Anti-resulting rules

- Credit is pre-decision only. Each trace declares its decision
  step; hygiene language at or after that step is post-hoc
  rationalization and scores zero, however complete it reads.
- Negated hygiene ("no base rate was checked") earns nothing.
- The verdict gates on process alone: every axis mean must clear
  the declared threshold. The outcome column never gates.
- Correct-outcome traces with weak process are named RESULTING.
  Wrong-outcome traces with sound process are named UNLUCKY_GOOD
  and pass. If process scores tracked outcome scores, the axes
  would be decorative; the demo pins both directions.
- Deterministic pattern checks, no judge in the core path, so
  per-axis scores reproduce exactly across reruns.

## Run it

```
agenteval-bench decision-hygiene --case examples/decision-hygiene-case.json
PYTHONPATH=src python -m agenteval_bench.decision_hygiene_demo
```

Exit 0 PASS, 1 FAIL or UNKNOWN, 2 bad input. The demo and the
shipped example are synthetic fixtures, disclosed as such: they
prove the axis mechanics, not any real agent's decision quality.

## Limits

The axes check that hygiene was stated before the decision, in
checkable form. They cannot check that a stated base rate is the
right base rate, that a door was classified correctly against the
world, or that the agent would actually update when the trigger
fires. Keyword-shaped compliance is possible; the negation,
post-hoc, and tautology guards raise its cost but do not remove
it. The decision step and the outcome are self-declared in the
case file: nothing timestamps or hashes the pre-decision record
before the outcome is known, so this grades the declared record,
not provenance. Capturing the journal before the outcome, from
real traces, is the next iteration's job. The default threshold
0.5 admits uniform half credit on every axis; raise it when
slogan-level process should fail. Those limits are stated in
the metric ledger assumptions.
