# Fused-channel ablation eval (arena#89)

When independent channels fuse into one weighted sum (visual search
plus text search, candidate generators plus a ranker, an ensemble of
judges), one channel can go dead and the aggregate score hides it: a
stale index or a broken text pipeline reads as "overall nDCG dipped
slightly" instead of "half the system is off". This eval ablates
each channel in turn and names what each channel contributed, so
failure attribution says "text channel contributed 0.0000, dead"
instead of reporting only the fused dip. No judge is involved;
every number is recomputed from recorded per-item channel scores,
declared fusion weights, and relevance grades.

## Mechanism

Per channel, over the recorded queries:

- **Marginal contribution**: mean fused nDCG@k minus mean nDCG@k
  with that channel zeroed out. Zeroed exactly; renormalizing the
  remaining weights by a positive factor cannot change the ranking,
  so both give the same ablated score.
- **Solo score**: mean nDCG@k of that channel alone. This separates
  a dead channel from a redundant one. Leave-one-out ablation alone
  calls identical twin channels dead, because each twin covers for
  the other; the solo score shows the twin is strong, not dead.
- **Positive share**: fraction of queries where ablating the
  channel hurt at all, so a mean carried by two queries is visible.

nDCG uses tie-averaged DCG: items with equal scores share the
average gain over the positions their tie group occupies. A
deterministic tie-break by item id would let a constant or all-zero
channel post a perfect solo score whenever ids sort relevant items
first.

## Channel status and gate

- `live`: marginal above epsilon. The tripwire holds.
- `dead`: marginal within epsilon and solo score weak against the
  fused score, or every recorded score is zero.
- `redundant`: marginal within epsilon but solo score matches the
  fused score. The channel works; another channel already does its
  job.
- `shadowed`: marginal within epsilon, solo score strong, below the
  fused score. The channel works alone and is drowned in the
  fusion, typically by score scale or weight.
- `harmful`: marginal below minus epsilon. Ablating the channel
  improves the fused score.
- `zero_weight`: declared fusion weight is zero. Dead by
  construction.
- `constant`: identical scores for every item in every query, so
  the channel cannot move any ranking.

The verdict is PASS only when every channel is `live` on at least
20 queries (fixed in code). Every non-live status FAILs the
tripwire; the status name is the attribution. Structural statuses
(`zero_weight`, `constant`, all-zero `dead`) fail at any suite size
because they are properties of the recording, not estimates.
Marginal-based statuses below 20 queries are UNKNOWN, never a pass
and never a thin-evidence fail. Epsilon defaults to 0.01 nDCG and
is bounded to [0.001, 0.25] so a suite cannot weaken its own
tripwire. A missing channel recording is malformed input, not a
dead channel; an explicit zero score is data.

## Run

```
agenteval-bench fused-channel-ablation --case examples/fused-channel-case.json
PYTHONPATH=src python -m agenteval_bench.fused_channel_ablation_demo
```

Exit 0 PASS, 1 FAIL or UNKNOWN, 2 bad input. `--json` and `--out`
are supported like the other case commands. The demo proves the
blindness claim directly: a dead text channel FAILs by name while
the fused nDCG stays at 1.0.

## Limits

Grades are taken as ground truth; label noise moves every number.
The recorded scores and declared weights are validated and
recomputed, not the live channels that produced them; a recording
that lies about its scores needs a live replay to catch. Fusion is
the declared weighted sum over raw channel scores with no
per-channel normalization, because normalizing would evaluate a
different system than the one declared. Attribution is
leave-one-out: two channels that only matter together read as
redundant here, which is reported, not hidden. This complements
expansion attribution (what query expansion added), retrieval eval
(single-retriever quality), and inference-ladder attribution (which
rung failed); channel marginals here feed ladder-style attribution
with channel-level numbers.
