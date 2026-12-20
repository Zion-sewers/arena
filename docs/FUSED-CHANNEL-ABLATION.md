# Fused-channel ablation eval (arena#89)

No dead channels hiding behind the fusion layer. A fused system
merges independent channels (visual ANN plus text search, ensemble
judges, multi-retriever RAG reranking) in a weighted-sum fusion
layer over a shared candidate pool. When channels fuse, one channel can go
dead, through a stale index, a drifted embedding space, or a
silently broken text pipeline, and the aggregate score hides it:
"overall nDCG dipped slightly" instead of "half the system is off".

## What a case declares

Each case declares its channels with fusion weights, a cutoff `k`,
an epsilon (the smallest nDCG degradation that counts as a channel
being alive), and recorded queries: candidates with relevance
grades and a score from every channel. A channel missing from the
recording cannot be ablated, so scored channels must match declared
channels exactly. A reported fused nDCG is optional and is never
trusted: it is recomputed from the scores and grades.

## What the battery computes

- Fused nDCG@k, plus the fused score with each channel ablated
  (zeroed out). The difference is the channel's marginal
  contribution, reported per channel with per-query helped/hurt
  counts. Attribution names the channel: "text channel contributed
  0.000000, dead" is a finding; "fused nDCG dipped" is not.
- The dead-channel tripwire: ablating a live channel must degrade
  the fused score by more than epsilon.
- The exact Shapley value of each channel over all channel
  subsets. Coalition value is expected nDCG@k under uniform
  tie-breaking, so the empty coalition (all channels zeroed)
  scores the random-ranking expectation, never a candidate-id
  ordering: renaming ids cannot change a classification, and a
  constant channel has exactly zero Shapley value. Shapley values
  sum to fused minus that no-signal baseline, so the attribution
  accounts for the whole headline above random.

## Classification

- `live`: marginal above epsilon.
- `dead`: marginal and Shapley both at or below epsilon. The
  channel contributes in no coalition; it is decoration. A channel
  whose scores are constant within every query is named as such:
  it cannot move any ranking. A zero-weight channel is dead by
  construction and fails under its own finding kind.
- `redundant`: marginal at or below epsilon but Shapley above it.
  A duplicate or backup channel: removing it alone changes nothing
  because its twin covers it, yet it carries real signal, so it is
  not dead. Undeclared redundancy fails, because the eval cannot
  see a channel the system pays for. Declare
  `"declared_backup": true` for an intentional backup and it
  passes with the redundancy named in the report, but only if it
  is an effective backup: under some single other channel's
  failure, ablating it must degrade that coalition by more than
  epsilon (`backup_effective` in the report). Solo credit alone
  does not prove failover, because rank-based value is invariant
  to a negligible weight that can never express itself in the
  served fusion; such a channel fails as
  `redundant_backup_ineffective`. The fused score itself must
  also beat the random-ranking baseline by more than epsilon, or
  the case fails as `fused_below_random_baseline`: pass means no
  dead channel and a fusion above chance, never fusion health in
  general.
- `harmful`: marginal below minus epsilon. Ablating the channel
  improves the fused score; fusion is paying to be hurt.

Fewer than three queries, or no relevant candidate anywhere, is
UNKNOWN, never a pass: a marginal on so few queries is an
anecdote, not a channel property. Queries with no relevant
candidate would be silently excluded from every mean, so their
presence fails by name. A `k` past the longest candidate list
fails: the cutoff cannot bind, so the declared nDCG@k is not what
was measured. Exact Shapley needs every subset, so cases are
capped at ten channels and refused past that rather than sampled
and called exact. Ranking ties are averaged (expected nDCG under
uniform tie-breaking), so candidate ids and input order can never
inflate a score.

## Run it

```
agenteval-bench fused-channel-ablation --case examples/fused-channel-ablation-case.json
PYTHONPATH=src python -m agenteval_bench.fused_channel_ablation_demo
```

Exit 0 PASS, 1 FAIL or UNKNOWN, 2 bad input. The demo and the
shipped example are synthetic fixtures, disclosed as such: they
prove the battery mechanics, not any real system's quality.

## Limits

The battery attributes the recorded scores; it cannot check that
the scores were recorded from the live channels, that the grades
are honest, or that weighted-sum fusion is the right fusion. It
is scoring-layer fusion over a shared recorded pool: every
candidate needs a score from every channel, so a channel whose
contribution is candidate generation or recall outside the pool
is invisible here, the ideal is built from pool grades, and
"dead" means dead for nDCG@k on this pool, not dead for recall
below k or on tail traffic. A channel can be live on this query
set and dead on traffic the set does not cover, so the query set
carries the same burden as any eval set. Classification gates on
mean marginal and mean Shapley; per-query marginals and
helped/hurt counts are reported beside them, and a channel that
helps half the queries and hurts half needs those rows read, not
just the verdict. One declared k is gated; check the operating
cutoff, not a flattering one. Epsilon is declared by the case:
set it from the noise floor of the query set, not from the answer
wanted. Channel score scales are taken as recorded; unnormalized
scales make marginals reflect units as well as signal, so
normalize upstream or read weight times scale beside the
attribution. Per-channel numbers feed ladder-style failure
attribution (arena#79) with channel-level evidence instead of an
aggregate dip.

Evidence level: adaptation. The two-channel plus fusion shape is
the standard serving architecture; the dead-channel failure mode
and this battery are the construction built on it.
