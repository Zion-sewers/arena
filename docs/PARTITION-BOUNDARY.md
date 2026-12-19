# Partition-boundary failure metrics (arena#68)

Evidence level: adaptation. The mechanism is adapted from a
document-processing source (visual grounding controls, monitoring,
drift, incident response) to agent/eval pipelines. Book identity
unverified.

## The axis

Whenever input is partitioned, pages, text chunks, tiles, frames,
shards, claims whose supporting evidence intersects a partition
boundary get a dedicated failure rate:

```text
partition_boundary_failure_rate =
    boundary claims that fail cross-check / all boundary claims
```

It is reported alongside the headline failure rate, never folded
into it. Global metrics hide partition-boundary bugs: overlap width
too small, a chunker splitting entities, page-break logic. A rising
boundary rate is the signal that the partition policy needs review,
not the model. Boundary intersection is derived from the recorded
evidence span and the declared partition intervals; a span ending
exactly at a boundary does not intersect it. A window with no
boundary claims, or no production boundary claims, is UNMEASURED on
this axis, never rate 0.

## Strata and automatic tightening

Inputs are classified into quality strata: clean, noisy,
adversarial, low_context. Each stratum has an acceptance policy,
full automation, reduced confidence, mandatory human review, or
refusal, plus a failure-rate threshold read on production samples
only. Synthetic and curated claims never dilute a stratum back
under its threshold. A stratum below its production-sample minimum
is UNMEASURED and cannot pass the gate: an input class the eval
program never examined is not auto-accepted.

When a stratum breaches its threshold, its policy tightens
automatically to at least human review. Tightening is held while
the configuration is unchanged, even if a later window passes; only
a new configuration, the remediated one, measuring at or under
threshold restores the base policy.

## Leading and lagging signals

Every reported metric is tagged. Structural rates (headline,
boundary, production boundary, interior, per-stratum) and mean
confidence are leading signals: they move before user-visible
failures. Downstream rejection is a lagging signal: valuable, but
it reflects consequences after emission. Against a baseline window,
a leading regression past the declared delta fires INVESTIGATE, a
distinct gate outcome from FAIL, so the investigation window opens
instead of the drop being read as noise. Missing downstream labels
are reported as an unmeasured lagging signal, never as zero
rejection.

## Drift taxonomy

| Kind | Signal | Cause | Action |
|---|---|---|---|
| coverage | expected-region overlap fell | new layout or prompt mismatch | refresh slice data or the prompt directive |
| faithfulness | cross-source disagreement rose | detector or version change | recalibrate against the recorded cross-check |
| localization | valid structure on the wrong region | partition or template change | update layout checks and the partition policy |
| consumer | rejection moved, no model change | downstream acceptance rule changed | version the consumer policy as a configuration event |

Consumer drift requires rejection movement with no model change;
the same movement after a model change is attributed to the model.

## CLI

```bash
agenteval-bench partition-boundary --case examples/partition-boundary-case.json
agenteval-bench partition-boundary --case window.json --baseline-case baseline.json --json
```

Exit 0 PASS, 1 FAIL, 2 UNMEASURED or bad input, 3 INVESTIGATE.

## Honest limits

Protocol over recorded claims only. The module makes no network
call and samples no production traffic. It cannot verify that a
claim labelled production came from production, that stratum
membership was assigned before the outcome was known, or that
evidence spans are faithful; provenance rests on the operator, the
same limit as every replay surface in this repo. Partitions are
one-dimensional intervals over a recorded position axis; a
two-dimensional tile grid must be projected onto that axis by the
caller, and the projection is part of the recorded configuration.
Overlapping partitions cannot be represented: partitions tile
contiguously, so an overlapping chunker must be projected first.
Thresholds travel in the same recorded case as the claims and are
operator-declared, not pinned separately. Sampling cadence is
recorded, not enforced against wall time. Tightening state is
carried by the operator: every report emits `next_prior_tightening`,
which the next window's case takes as `prior_tightening`;
restoration requires a new `config_id`, changed partition geometry
(the derived config fingerprint covers kind and intervals only, so
renaming partitions, changing cadence, or loosening thresholds
cannot restore), thresholds no looser than the prior state, and a
measured window at or under threshold.
Neutral domains only in fixtures: warehouse inventory label
extraction, travel itinerary parsing, maintenance inspection.
