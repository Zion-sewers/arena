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
- **Positive share and count**: fraction and number of distinct
  queries where ablating the channel costs more than epsilon, so a
  mean carried by one query is visible and cannot pass as live.
  Per-query marginal minimum, maximum, and the query carrying the
  maximum are reported beside them. All statistics run over
  distinct queries; exact duplicates are dropped before any
  number is computed.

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
- `slice_vital`: mean marginal within epsilon, but ablating the
  channel costs at least 0.1 nDCG on at least one query. Vital on
  a slice, invisible in the mean; not dead.
- `thin_marginal`: mean marginal above epsilon carried by fewer
  than three queries with a positive marginal. One lucky query is
  not evidence a channel is alive.
- `zero_weight`: declared fusion weight is zero. Dead by
  construction.
- `constant`: identical scores for every item in every query, so
  the channel cannot move any ranking.

The verdict is PASS only when every channel is `live` on at least
20 distinct queries (fixed in code; exact-duplicate queries count
once, so relabeled copies cannot manufacture evidence). Every
non-live status FAILs the tripwire, with one declared exception: a
channel recorded with `"role": "insurance"` and `"insures"` naming
the primary it duplicates, that reads `redundant`, `shadowed`, or
`slice_vital` with a solo score at or above the solo floor, is
retained insurance, not a failure, and the named primary is
excused on the same declaration. The waiver is paired, never
suite-wide: an undeclared redundant channel fails even when
another channel carries insurance, and a suite needs at least one
primary. A dead, harmful, zero-weight, or constant insurance
channel still FAILs.
The status name is the attribution and every finding carries the
next action for its status. Structural statuses (`zero_weight`,
`constant`, all-zero `dead`) fail at any suite size because they
are properties of the recording, not estimates. Marginal-based
statuses below 20 distinct queries are UNKNOWN, never a pass and
never a thin-evidence fail. Epsilon defaults to 0.01 nDCG and is
bounded to [0.001, 0.05]: a suite can weaken its tripwire at most
tenfold from the default, and the epsilon used is printed in every
report. A missing channel recording is malformed input, not a dead
channel; an explicit zero score is data. PASS gates channel
liveness, not fused quality; a fused nDCG below 0.5 draws its own
finding.

Thresholds: `epsilon` (default 0.01), `cutoff` k for nDCG@k
(default 10), and `solo_ratio_floor` (default 0.5), the absolute
solo nDCG at or above which a low-marginal channel reads
`shadowed` rather than `dead`. All three are recorded in the
report.

## Input

One JSON object: `suite_id`, `channels` (name, weight, optional
role `primary` or `insurance` with `insures` naming its primary),
optional `thresholds`, and
`queries`. Each query carries `items` with a relevance `grade`
(0 is irrelevant, higher is more relevant; graded labels such as
0/1/2/3 are the usual scale) and a `scores` object with one raw
score per declared channel for every item. Record scores from the
union of channel outputs over a shared item pool, not from fused
top-k output alone. Minimal shape (the gate needs 20 distinct
queries; this shows one):

```json
{
  "suite_id": "my-fusion",
  "channels": [
    {"name": "visual", "weight": 0.5},
    {"name": "text", "weight": 0.5, "role": "insurance", "insures": "visual"}
  ],
  "thresholds": {"epsilon": 0.01, "cutoff": 10},
  "queries": [
    {
      "query_id": "q0",
      "items": [
        {"item_id": "a", "grade": 3, "scores": {"visual": 10, "text": 0}},
        {"item_id": "b", "grade": 0, "scores": {"visual": 1, "text": 9}}
      ]
    }
  ]
}
```

Sample output on the shipped synthetic example:

```
fused-channel-ablation verdict: pass (channel liveness only)
  SUITE suite=synthetic-healthy-fusion queries=24 distinct=24 fused_ndcg=0.9208 epsilon=0.0100 cutoff=10 solo_ratio_floor=0.5000
  CHANNEL name=visual status=live role=primary weight=0.5000 marginal=0.0673 ablated_ndcg=0.8535 solo_ndcg=0.8182 positive_share=0.5417 positive_count=13 marginal_min=-0.0787 marginal_max=0.2696 marginal_max_query=q2
  CHANNEL name=text status=live role=primary weight=0.5000 marginal=0.1026 ablated_ndcg=0.8182 solo_ndcg=0.8535 positive_share=0.8333 positive_count=20 marginal_min=-0.0633 marginal_max=0.2366 marginal_max_query=q5
```

## Run

```
agenteval-bench fused-channel-ablation --case examples/fused-channel-case.json
PYTHONPATH=src python -m agenteval_bench.fused_channel_ablation_demo
```

Exit 0 PASS, 1 FAIL or UNKNOWN, 2 bad input. `--json` and `--out`
are supported like the other case commands; with `--json`, stdout
is the JSON payload only. The demo proves the blindness claim
directly: the healthy suite with its text channel zeroed FAILs by
name while the fused nDCG only dips and stays deceptively high.
The shipped example case is synthetic and labeled as such in its
suite id.

## Limits

Grades are taken as ground truth; label noise moves every number.
The recorded scores and declared weights are validated and
recomputed, not the live channels that produced them; a recording
that lies about its scores needs a live replay to catch. The item
pool is fixed by the recording: if a dead candidate generator's
unique relevant items never enter the pool, ablation over the
surviving pool cannot see that recall loss. Fusion is the declared
weighted sum over raw channel scores with no per-channel
normalization, because normalizing would evaluate a different
system than the one declared; sparse candidate generation where
absence means not retrieved, rank fusion, and nonlinear fusion are
outside this battery, as are negative fusion weights. Input
bounds: grades in [0, 10], score and weight magnitudes at most
1e6, at most 64 channels, 10000 queries, 1000 items per query;
outside them is bad input, not a verdict. Attribution is
leave-one-out: in a k-of-n
substitutable set each channel can read dead or shadowed while the
set matters, reported per channel rather than resolved into a set
verdict. Tie-averaged nDCG is the expected score under random tie
ordering; a production system with a deterministic secondary sort
can realize a different score. This complements
expansion attribution (what query expansion added), retrieval eval
(single-retriever quality), and inference-ladder attribution (which
rung failed); channel marginals here feed ladder-style attribution
with channel-level numbers.
