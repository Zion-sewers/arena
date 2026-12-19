# Dream-state replay (issue #71)

Source: offline replay of sampled historical answers, diffed against a
fresh recomputation (adaptation). The mechanism: on a declared
cadence, recompute a systematic sample of what agents answered before,
classify every disagreement, and record generalizable fixes as shared
changes with a checkable reference, instead of per-agent patches.

## The contract

- **Sampling is systematic, not cherry-picked.** A `DreamPlan`
  declares `sample_size`, `cadence_days`, `seed`, and
  `systemic_min_agents`. Selection is stratified by agent (every
  agent gets a seat, the rest proportional by largest remainder) and
  systematic within each stratum (records sorted by recorded date,
  every k-th taken from a seeded start), so the draw covers the
  whole time range. There is no API accepting caller-chosen answer
  ids, input order cannot change the sample, and `audit_dream`
  recounts the whole report (verdict, diffs, findings, systemic
  causes, digests) from the case inputs, so a forged CLOSED report
  fails audit. The report carries population and plan digests
  binding it to the declared universe and plan; population
  completeness itself remains the caller's attestation. A sample at least as large
  as the population is a census and is flagged as one.
- **The drift taxonomy is closed.** Every disagreement is exactly
  one of `world_moved`, `prompt_imprecision`, or
  `genuine_regression`, and each kind demands its own typed
  evidence: a world-fact change, an ambiguity note, or the expected
  behavior. A classification with mismatched or missing evidence
  cannot be constructed.
- **Unclassified diffs do not close.** A disagreement with no
  classification, a recompute error, or a missing recomputation
  keeps the verdict OPEN and is named in the findings. Nothing is
  dropped to make the report green. An empty population is
  UNMEASURED, never a vacuous close.
- **Systemic causes need shared fixes.** A cause key classified across at
  least `systemic_min_agents` distinct agents is systemic. Its fix
  must be SHARED, cover every affected agent, and name a checkable
  `reference` (the PR or artifact it lands as); a summary alone
  cannot close a report, and a per-agent fix naming a systemic
  cause is rejected as a blocking finding. Whether the referenced
  artifact merged is outside this module's reach.
  Non-systemic regression and prompt-imprecision causes need a fix
  covering the affected agent. World-moved causes need evidence,
  not a patch: the original answer was right for its world.
- **Cadence is declared and checked.** `dream_next_due` /
  `dream_is_due` compute the next owed dream run; a case carrying
  `run_date` and `last_run_date` that runs before the due date
  stays OPEN with an off-cadence finding.
- **Cause identity is committed in the plan.** The plan declares a
  cause registry; classifications and fixes may only name declared
  causes, canonicalized (case, spacing, and separators normalized),
  so splitting a systemic cause into per-agent keys requires
  declaring the split in the plan where a reader can see it.
- **The fresh agent never sees the original.** The live seam hands
  the recompute callable a `DreamPromptView` (id, agent, prompt)
  with no original answer field to copy.

## Honest limits

Protocol only. Recomputations are recorded inputs in the case file,
or a caller-supplied callable through `run_dream_replay_live` (whose
exceptions become named recompute errors, never dropped rows). This
module ships no live agent transport and cannot prove a recorded
recomputation came from a fresh agent; that provenance is the
caller's attestation, and classifications with their evidence are
self-attested too: typed means shape-checked, not verified, and a
cause split into per-agent keys can evade the systemic rule. The
plan seed is caller-declared, so commit it before recomputing or a
motivated caller can seed-shop for a clean sample. Dates are
attested too: a null `last_run_date` claims a first run, and the
systemic bar can be declared high enough to near-disable the
shared-fix rule; both are visible in the plan and case. A shared
fix must cover the sampled affected agents, not every agent in
the population. Agreement is
whitespace-normalized exact match, not semantic equivalence: a
reworded correct answer counts as a disagreement and must be
classified, which is the point of the taxonomy.
`dream_disagreement_rate` is a HARD ledger metric: diffs per
successfully recomputed answer. Recompute failures are counted
separately and never inflate the rate; a fully broken pipeline
reports no rate at all.

## Use

```bash
agenteval-bench dream --case examples/dream-replay.json
PYTHONPATH=src python -m agenteval_bench.dream_replay_demo
```

Exit 0 = CLOSED (every diff classified, systemic causes shared),
1 = OPEN (findings named), 2 = UNMEASURED or bad input. Input is a
strict JSON case: plan, population, recomputations, classifications,
fixes; see `examples/dream-replay.json`. Complementary to `replay`
(bit-exact suite re-grading) and tracebench (issue #41, mining
structured traces): dream replay compares historical answers
against fresh ones and forces a drift verdict per disagreement.
