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
| retrieval_balance | normalized under/over-retrieval rates, raw under/over rates against the actual retrieved set, per-query class | normalized rate above its ceiling, or raw rate above its opt-in ceiling |
| paraphrase_stability | query/paraphrase cosine, top-K overlap | either mean below its floor |
| drift | mean and max 1-cosine displacement vs baseline, recall@K drop | mean drift, max item drift, or recall drop above ceiling |
| modality | per-modality recall@K, max-min gap, cross-modal recall, over queries where K >= \|relevant\| (attainable queries only) | gap above ceiling or cross-modal recall below floor; UNMEASURED when no cross-modal relevant item exists or no attainable query spans two modalities; a measured failing gap stays FAIL |
| collapse | mean pairwise cosine, mean absolute pairwise cosine (bimodal collapse), worst per-modality pairwise, centroid norm (anisotropy) | any gated pairwise reading above ceiling |
| grounding | paired with/without-retrieval grounded-answer delta, gains, regressions | delta at or below policy floor (default: must be positive) |

An absent signal (no declared hard negatives, no baseline, relevant
items in one modality only, no paraphrases, no grounding pairs) is
named as absent and is UNMEASURED with exit code 2, never a vacuous
PASS, with or without `--require-all` (accepted for compatibility).
Partial signals are coverage-gated: hard-negative, paraphrase,
grounding, and modality checks print their query coverage and cannot
PASS below policy `min_signal_coverage` (default 0.5); a measured
failure on partial coverage still FAILs. Declared hard-negative
metrics are omitted, not printed as zeros, when nothing was declared;
mined displacement is reported separately. Exit codes: 0 PASS with a
clean metric-ledger audit, 1 FAIL or flagged ledger audit, 2
UNMEASURED or bad input. The ledger audit counts a metric as measured
only when the metric itself is present in a PASS or FAIL check, so a
mined-only hard-negative FAIL does not certify an intrusion rate that
was never computed.

## Policy defaults

Every threshold is policy; the case JSON `policy` object overrides any
subset. Defaults: `k=5`, `min_recall_at_k=0.8` (normalized),
`min_mrr=0.5`, `min_hard_negative_margin=0.0` (strictly greater),
`max_hard_negative_intrusion_rate=0.0`,
`max_mined_displacement_rate=0.2`, `max_under_retrieval_rate=0.2`,
`max_over_retrieval_rate=0.5` (both normalized),
`max_raw_under_retrieval_rate=1.0`, `max_raw_over_retrieval_rate=1.0`
(raw ceilings are opt-in: gating them gates the K choice itself, so
set them when context starvation or flooding at the chosen K must
FAIL), `min_paraphrase_cosine=0.8`, `min_paraphrase_overlap=0.5`,
`max_mean_drift=0.2`, `max_item_drift=0.5`, `max_recall_drop=0.1`,
`max_modality_recall_gap=0.25`, `min_cross_modal_recall=0.5`,
`max_collapse_cosine=0.95`, `min_grounding_delta=0.0` (strictly
greater), `min_signal_coverage=0.5`, `min_queries=1`,
`collapse_max_items=512`.

## When a check FAILs

The detail line names the culprit where one exists: intruding query
ids (hard_negative), worst query (paraphrase_stability), worst item
(drift), regression query ids (grounding), per-modality recall
(modality). Per-query top-K, intrusions, mined displacements, and
balance class are in the `--json` report under `queries`.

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
  not false-fail on ranking quality. That normalization also means
  the normalized balance cannot flag a badly chosen K: 20 relevant
  items at K=5 reads BALANCED. The raw under/over rates against the
  actual retrieved set print next to the normalized ones, and the
  opt-in raw ceilings gate them when K choice itself is under test.
- Drift requires the baseline to cover exactly the same item ids;
  corpus churn between snapshots is refused, not silently joined.
- Drift snapshots must share one aligned embedding space.
  Displacement across different model spaces is meaningless, and
  the check says so in its detail line.
- Collapse pairs are computed over a deterministic id-stride
  sample above policy collapse_max_items (default 512).

Headline metrics (recall_at_k, mrr, hard_negative_intrusion_rate,
embedding_drift, grounding_delta) are registered in the metric ledger with their
assumptions and falsifiers; the CLI audits them on every run.
- Collapse readings are pairwise-cosine readings. They catch
  same-direction and bimodal (opposed-cluster) collapse, globally
  and per modality, but multi-cluster low-rank collapse (many
  orthogonal lines, each internally collapsed) keeps pairwise means
  low and is not detected. Above `collapse_max_items` the
  deterministic id-stride sample has a predictable blind spot:
  items whose ids sort between sampled positions are not paired.
- Coverage is query-count coverage, not evidence mass. Per-modality
  recall prints its relevant-item count (`n=`) so a modality resting
  on one relevant item is visible in the detail line.
