# Distractor-robustness battery (arena#87)

RAFT (Retrieval-Augmented FineTuning) claims distractor resistance:
training with labeled relevant and irrelevant documents, penalizing
irrelevant-document influence in the loss, should make a generator
ignore documents that do not answer the question. This battery
measures that influence quantitatively, from recorded generation
outputs only. It never generates, and no judge is involved in any
score.

## What is recorded

Per case, two named systems answer three times each:

- `raft-trained` and `plain-rag`, always both, once each.
- Conditions: relevant documents only, labeled irrelevant documents
  injected, adversarial near-duplicate documents injected
  (topically relevant, factually wrong).
- Each system also labels every document relevant or irrelevant.
- Documents carry human tier labels: `relevant`, `irrelevant`,
  `near-duplicate`. A near-duplicate must share token overlap with a
  relevant document in the same case, so an unrelated document
  cannot be dressed up as the adversarial tier.

## Scores

Per system, deterministic from the recording:

- **Irrelevance influence**: mean per-case influence of the
  irrelevant injection. Per-case influence is
  `0.5 * token-overlap divergence + 0.5 * answer changed`, where
  divergence is `1 - Jaccard` over output token sets and answer
  changed compares normalized final answers.
- **Near-duplicate influence**: the same score on the adversarial
  injection. This is the generalization test: does the loss-level
  penalty hold against documents that look relevant?
- **Relevance-label agreement**: precision and recall of the
  relevant and irrelevant labels, plus recall per human tier. The
  near-duplicate tier recall is reported on its own, never averaged
  away.
- **Answer accuracy** against the gold answer in each condition, so
  zero influence from a constant wrong answer cannot pass.

## Gate

Fixed in code, not per-suite configurable:

- At least 40 cases, distinct questions.
- Separation: plain-RAG irrelevance influence minus RAFT
  irrelevance influence at least 0.3.
- RAFT irrelevance influence at most 0.20; RAFT near-duplicate
  influence at most 0.25.
- RAFT label recall at least 0.80 in every human tier.
- UNKNOWN, never PASS, when either system cannot answer from
  relevant documents alone (base accuracy below 0.80), or when the
  plain-RAG baseline never both resists and succumbs across the
  suite. A battery that cannot fail the RAFT claim, or a suite that
  never showed it discriminating, proves nothing.

## Run it

```bash
agenteval-bench distractor-robustness --case examples/distractor-robustness-case.json
PYTHONPATH=src python -m agenteval_bench.distractor_robustness_demo
```

Exit 0 PASS, 1 FAIL or UNKNOWN, 2 bad input. `--json` and
`--out report.json` are supported. The headline metric,
`distractor_robustness_influence_gap`, is registered in the metric
ledger with its assumptions.

## Honesty limits

The shipped example suite is a synthetic recorded fixture: it proves
the battery discriminates on recorded outputs with varied per-case
outcomes, not that any real RAFT-trained generator achieves these
numbers. Recordings are validated for shape, not for recorder
honesty. Token-overlap divergence is lexical: a faithful paraphrase
scores divergence without an answer change, which is why the answer
term carries half the weight and both terms are reported separately.
Gold answers and tier labels are taken as ground truth. This is
complementary to perturbation stability (#53), which perturbs model
input generically, and to contamination triage (#74), which covers
train/eval overlap; this battery is about irrelevant-document
influence specifically.
