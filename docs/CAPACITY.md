# Capacity claims require a saturation sweep (arena#106)

A suite can benchmark at one concurrency, report that
throughput, and downstream consumers read it as the system's
capacity. If the chosen point sits past the knee, throughput
already falling and tail latency already blown, the bench has
certified a number the system cannot actually serve. Capacity
planning from a single point is guesswork; the load axis needs
the same gating as every other claim in this harness.

Serving discipline is established (Distributed AI ch.10:
throughput rises with concurrency until compute saturates, then
may decrease under memory pressure; sweep concurrency to find
the saturation point and report throughput at latency
percentiles, because a throughput number whose P99 has breached
the SLA is not capacity). The typed-claim port here is
adaptation.

## Mechanism

- **Observation vs claim.** A `ThroughputObservation` is one
  swept point. It renders as an observation, explicitly not a
  capacity claim, and `promote_observation_to_capacity` always
  refuses. Single-point results stay legal; capacity language
  for them does not.
- **Declared policy.** `CapacityPolicy(p99_sla_ms,
  growth_margin, min_points)` declares the terms before any
  claim: the P99 SLA, the minimum fraction of ideal linear
  scaling a step must retain to count as scaling, and the
  minimum swept points (at least 3: below the knee, the knee,
  above it). The margin is normalized by the concurrency step:
  a step multiplying concurrency by r must multiply throughput
  by at least `1 + growth_margin * (r - 1)`. Sweep spacing
  therefore neither manufactures saturation on a fine-grained
  sweep of a scaling system nor hides it behind a coarse jump.
  The margin lies in (0, 1], so flat throughput is never
  growth.
- **Computed knee.** The knee is the last point of the
  qualifying prefix: first point P99 within the SLA, each later
  point growing by at least the margin over the previous point
  with P99 within the SLA. The first non-qualifying point ends
  the prefix. Everything past the knee is saturation evidence
  carried on the claim, including any later recovery: a point
  that recovers after a P99 breach does not move the knee past
  the breach.
- **Honest non-claims.** A sweep that never saturates reports
  `capacity >= highest swept point, saturation not observed`,
  never a point estimate. Too few points, or a knee at the
  lowest swept point with nothing swept below it, yields
  `INSUFFICIENT_SWEEP`. A lowest point already breaching the
  SLA yields `BELOW_SWEEP_RANGE`: sweep lower, no number in
  the sweep may be reported as capacity.
- **Run record.** The record stores the sweep, the declared
  policy, and the derived claim. `claim_from_json` recomputes
  the claim from the stored sweep and refuses a stored claim
  that disagrees, non-exact keys, and duplicate JSON keys.
  Changing the margin or SLA re-derives a new claim from the
  stored points (`rederive_claim`) instead of re-running load
  silently or editing the old number.

## Surfaces

- Library: `derive_capacity_claim(points, policy)`,
  `validate_claim`, `rederive_claim`, `render_claim`,
  `render_observation`.
- CLI: `agenteval-bench capacity --case
  examples/capacity-sweep.json` validates a recorded claim.
  `--derive` issues a claim from a raw sweep record (policy
  plus points). `--margin`, `--p99-sla-ms`, and `--min-points`
  re-derive under changed terms from the stored sweep.
  `--out` writes the pure claim record, feedable back as
  `--case`. Exit 0 PASS (claim issuable: saturated knee or
  lower bound), 1 FAIL (valid input, no capacity number
  issuable), 2 bad input.
- Demo: `python -m agenteval_bench.capacity_demo` runs the
  adversarial sweep peaking at concurrency 16, degrading at 32
  and 64: naive reader reports 64, gated claim reports 16 with
  saturation evidence, one point refuses promotion, and a
  still-scaling sweep reports a lower bound.

## Honesty boundary

The claim is only as good as the sweep points and the declared
margin and SLA. A coarse sweep bounds the knee coarsely
between the knee point and the next swept point; a margin
declared near zero calls near-flat throughput growth. Each
point is one trusted sample: a single noisy P99 breach ends
the qualifying prefix, so replicate points before trusting a
knee. The record binds the claim to no workload or hardware;
it travels only with its sweep and declared terms.
The record makes both declarations auditable; it does not
certify they were well chosen. Points come from the caller's
load harness; this module runs no load itself.
