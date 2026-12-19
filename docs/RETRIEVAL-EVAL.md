# Hard-negative retrieval / embedding eval (arena#67)

Embedding quality is usually quoted as raw similarity. Similarity
alone misses the failures that matter downstream: hard near-misses
that outrank the right item, under-retrieval that starves reasoning
of context, over-retrieval that floods it, paraphrase instability,
drift between snapshots, modality imbalance, and representation
collapse where every vector points the same way.

## What runs

`agenteval-bench retrieval --case examples/retrieval-case.json --require-all`

The case JSON records corpus and query embeddings (from any model;
this gate runs no model), declared relevant and hard-negative item
ids per query, optional paraphrase vectors, an optional baseline
snapshot of the same corpus, and a policy (K plus thresholds).
Ranking is cosine similarity with a declared tie-break: item id
ascending, so corpus input order can never change a score.

## Checks

| Check | Measures | Fails when |
| --- | --- | --- |
| ranking | mean recall@K, precision@K, MRR, normalized recall | normalized recall or MRR below policy floor; UNMEASURED below policy min_queries |
| hard_negative | declared separation margin, triplet violation rate, intrusion rate, mined nearest-non-relevant displacement rate | margin at or below floor, intrusion or mined displacement above ceiling |
| retrieval_balance | under-retrieval rate, over-retrieval rate, per-query class | either rate above its ceiling |
| paraphrase_stability | query/paraphrase cosine, top-K overlap | either mean below its floor |
| drift | mean and max 1-cosine displacement vs baseline, recall@K drop | mean drift, max item drift, or recall drop above ceiling |
| modality | per-modality recall@K, max-min gap, cross-modal recall | gap above ceiling or cross-modal recall below floor; UNMEASURED when no cross-modal relevant item exists |
| collapse | mean pairwise cosine, worst per-modality pairwise, centroid norm (anisotropy) | mean or per-modality pairwise above ceiling |
| grounding | paired with/without-retrieval grounded-answer delta, gains, regressions | delta at or below policy floor (default: must be positive) |

An absent signal (no hard negatives declared, no baseline, relevant
items in one modality only) is named as absent. With
`--require-all` it is UNMEASURED and the exit code is 2, never a
vacuous PASS. Exit codes: 0 PASS, 1 FAIL, 2 UNMEASURED or bad input.

## Limits, stated plainly

- Labels are declared ground truth. The gate measures ranking
  against the declaration; it cannot tell whether the declaration
  is right. A query with no relevant item is refused, because it
  would inflate every ranking metric.
- Recorded vectors only. No embedding model, no vector store, no
  live retrieval. That is what makes the gate reproducible in CI.
- Drift is displacement, not damage. The verdict pairs mean drift
  with recall drop versus baseline; displacement with recall held
  is reported, not punished beyond the drift ceiling.
- Grounding pairs assert attribution by pairing: recorded
  booleans do not prove the retrieved context caused the grounded
  answer. Gains and regressions print next to the delta.
- Recall and precision are normalized by their achievable ceiling
  when the relevant-set size differs from K, so ordinary qrels do
  not false-fail. Raw values print next to normalized ones.
- Drift snapshots must share one aligned embedding space.
  Displacement across different model spaces is meaningless, and
  the check says so in its detail line.
- Collapse pairs are computed over a deterministic id-stride
  sample above policy collapse_max_items (default 512).

Headline metrics (recall_at_k, mrr, hard_negative_intrusion_rate,
embedding_drift, grounding_delta) are registered in the metric ledger with their
assumptions and falsifiers; the CLI audits them on every run.
