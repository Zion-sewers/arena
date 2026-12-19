# Contamination triage pipeline

Eval signals are meaningless if they measure memorization instead of
generalization. `agenteval_bench.contamination` treats leakage as a
spectrum with a distinct detection method, severity, and mandatory
response per tier, and leakage as a property of a **slice**, not of a
dataset: small overlap in low-risk slices is tolerable early, overlap
in high-risk slices is release-blocking.

## The three tiers

1. **Exact overlap.** Content-hash match at document/example level
   (line endings normalized, nothing else). Severity high, always.
   Response: remove the overlap, regenerate the impacted eval
   slices, rerun gates. Any exact overlap blocks progression.
2. **Near-duplicate overlap.** Fuzzy match on normalized text
   (lowercased, punctuation and whitespace normalized, caller-declared
   boilerplate stripped) to catch template reuse with different token
   values. The similarity threshold is **calibrated on a reviewed
   sample** for the dataset at hand (`calibrate_threshold`, F1-optimal
   on the reviewed pairs, provenance carried in the report), never a
   global constant. No calibration, or a calibration made for a
   different dataset, means the tier did not run: status UNKNOWN.
   Blocking when it touches a high-risk slice or a gate-driving
   suite; reported with its mandatory response otherwise.
3. **Paraphrase overlap.** Embedding similarity on **high-risk slices
   and gate-driving suites only** (embeddings over-flag short texts,
   so running them everywhere buys noise). The embedder is injected
   by the caller; the module bundles no model, and the threshold is
   supplied explicitly. High-risk or gate-driving items with no
   embedder means UNKNOWN, not PASS.

UNKNOWN always blocks progression, exactly like a blocking finding.
Absence of measurement is not evidence of absence of leakage, and an
UNKNOWN report carries no blocking-overlap rate: there is no
measured-looking zero for a tier that never ran. A proven blocking
overlap reports BLOCKED even if another tier did not run, with the
unknown reasons riding along.

## Versioned holdouts

Gate-driving suites are protected by versioned holdout splits
(`HoldoutRegistry`) that are never used for training decisions. A
refresh requires a recorded justification (new behavioral
requirements) and a strictly increasing version; every version stays
auditable. Training material that intersects a current holdout, by
item id or content hash, is a blocking violation. The audit covers
every registered version, not only the latest: refreshing a holdout
does not make the previous version's items trainable. Holdout items
must belong to the gate-driving suite they protect. A gate-driving
suite with no registered holdout is UNKNOWN.

## The report artifact

The output is a versioned contamination report (schema version,
dataset id, corpus digests, the calibration used, per-slice
summaries, findings with tier/severity/mandatory response, full
holdout version history, the measurement configuration that produced
it (calibration including its boilerplate, paraphrase threshold,
embedder identity), deterministic report digest). The eval digest
binds slice, risk, suite, and gate-driving flags, so relabeling an
item changes the artifact identity. Two runs over the same inputs
produce the same artifact identity, so the report can gate a release
and be diffed across reruns after deduplication or refresh.

## CLI

```bash
agenteval-bench contamination --case examples/contamination-case.json \
    [--json] [--out report.json]
```

Exit 0 = PASS, 1 = BLOCKED, 2 = UNKNOWN or bad input. The case file
carries the train/eval corpora, reviewed pairs, per-document
embeddings from the caller's own model, boilerplate phrases, the
paraphrase threshold, and holdout registrations. Parsing is strict:
unknown fields, wrong types, and holdout items that are not eval
documents are refused. If any document lacks an embedding, no
embedder is constructed and the paraphrase tier reports UNKNOWN
rather than guessing.

## Limits

Pairwise comparison is O(len(train) x len(eval)) per tier; shard by
slice for large corpora. The pipeline measures overlap against the
supplied training corpus, not against everything the model ever saw.
Near-duplicate similarity is token-set Jaccard on normalized text:
it catches template reuse, not deep rewording; that is the paraphrase
tier's job, and its quality is the caller's embedder's quality.
