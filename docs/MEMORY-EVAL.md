# Multi-turn memory eval (arena#57)

Source: *AI Agents: The Definitive Guide*, ch. 10 "Agent Memory"
(established). Memory systems appear to work until tested under
realistic conditions: facts are lost in summarization, compaction
drops or resurrects values, contradictions reconcile to the stale
side, and noise crowds out the episodes that mattered. This gate
benchmarks the agent's own memory layer, not task success. It is
distinct from SWE-smith (#37) and immutable snapshots (#38).

## The seam

Recorded memory-layer outputs in, verdict out. No live model and no
live memory store, so the gate is reproducible in CI like every other
gate in this repo:

```bash
agenteval-bench memory --case examples/memory-case.json --require-all
# exit 0 PASS, 1 FAIL, 2 UNMEASURED or bad input
```

`--require-all` makes an absent suite UNMEASURED instead of merely
named in the report. An empty declaration inside a present suite
(no decisions, empty seed, no episodes, no pairs) is always
UNMEASURED: fidelity over nothing is not a pass.

## The five suites (adaptation of the book's failure modes)

| Suite | Ground truth | FAILs when |
|---|---|---|
| `summarization` | Declared decisions with survive/stale phrases | A survive phrase is missing or only appears negated ("no longer prefers dark mode"), or a stale phrase is still present |
| `compaction` | Latest seeded fact per key | A surviving fact is dropped, a stale/unknown value is consolidated, the surviving fact's timestamp is altered, a key is duplicated or invented. A same-timestamp tie between two values is ambiguous ground truth: UNMEASURED |
| `contradiction` | Value timeline, one checkpoint per turn | A checkpoint holds anything but exactly the newest fact (value and timestamp) so far, duplicates any key, or invents an undeclared key (declare legitimate extra keys in `allowed_keys`); the loser resurfaces or the winner is lost. Declared `allowed_keys` are exempt from value and timestamp checks: declaring a key gives up validation of that key entirely, so declare only keys the gate has no ground truth for |
| `noise_retention` | Episode kinds + importance threshold | An error/violation/high-confidence/decision episode is dropped, a trivial/log episode below threshold is retained, or an unknown/duplicated id is retained |
| `retrieval_delta` | Paired answers with vs without retrieved memory | Delta (with-memory rate minus no-memory rate) does not exceed `min_delta`. Gains and regressions are counted separately; the score is the delta attributable to memory, not answer accuracy |

## Boundary

The gate cannot judge whether the declared ground truth is the right
ground truth, and phrase matching is lexical (word-boundary, with
clause-scoped negation before the phrase and post-phrase negation
checks after it), not semantic: a summary that paraphrases a decision
without the declared phrase FAILs, which is the safe direction for a
regression gate. Declare the phrases you are willing to be held to.

Retrieval delta is a point estimate over the declared pairs: the
report always prints n, gains and regressions next to it, and a
single pair can PASS. Declare enough pairs and a `min_delta` you are
willing to be held to; the gate does not invent a significance floor.
Non-finite thresholds (`NaN`, `Infinity`) are refused at the boundary.
