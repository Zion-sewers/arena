# Label-schema consistency audit (arena#82)

Label confusion is routinely read as model weakness. Systematic
confusion often means the schema is at fault: sibling labels without
clear definitions (TOTAL_PRICE, ORDER_VALUE, PAYABLE_AMOUNT), or
near-synonyms used inconsistently across annotations (SELLER_NAME,
VENDOR_NAME, MERCHANT_NAME). Fine-tuning a model to memorize an
ambiguous schema is wasted compute and a false fix. This pre-gate
runs at benchmark-authoring time and after every schema change,
before any model-side remediation.

## What it checks

1. **Definition completeness.** Every label in the registry must
   carry a written definition, a mutual-exclusivity note against its
   sibling labels, positive examples, negative examples, and
   annotation rules for ambiguous cases. A label missing any of
   these is incomplete and fails the audit, named field by field.
2. **Overlap detection.** For label pairs with observed confusion
   (pooled across both directions), the audit measures definition
   overlap (Jaccard over definition content tokens) and shared
   positive examples. Confusion concentrated on a pair with
   overlapping definitions, a shared positive example, an incomplete
   label, or a label absent from the registry is a **schema fault**.
   Confusion between complete, disjoint labels is a **model fault**.
   A cluster below `min_cluster_count` pooled confusions is
   **unknown**: not enough evidence to classify, never silently a
   model fault.
3. **Remediation routing.** Schema fault routes to schema redesign
   (merge, split, or clarify labels) with a measured rerun target:
   pooled confusion for the pair must fall to at most
   `rerun_target_fraction` of its baseline count, checked by
   `verify_rerun`, which also requires comparable rerun volume
   (baseline pair total) so the target cannot be met by shrinking
   the eval. Model fault routes to prompt tuning or
   fine-tuning. Model-side remediation is blocked while a schema
   fault (or an unclassified cluster) is open on the same pair;
   `check_remediation` enforces the block.

No confusion evidence at all is UNKNOWN, not a pass: completeness
alone cannot answer the schema-versus-model question.

## Run it

```bash
agenteval-bench label-schema --case examples/label-schema-case.json
PYTHONPATH=src python -m agenteval_bench.label_schema_demo
```

Exit 0 PASS, 1 FAIL or UNKNOWN, 2 bad input. The headline metric is
`label_schema_complete_rate` (complete labels per registered label),
audited through the metric ledger like every other command.

## Limits

Overlap is measured with hand-coded rules over definition tokens and
example strings (adaptation of the eval_9 ch.9 schema-audit
argument). It can flag definitions that share domain vocabulary
without being ambiguous, and it cannot see ambiguity the written
definitions hide. Every cluster therefore carries its measured
evidence (overlap score, shared examples, missing fields), and the
thresholds (`min_cluster_count`, `overlap_threshold`,
`rerun_target_fraction`) are caller-declared policy in the case
file, not hidden constants.
