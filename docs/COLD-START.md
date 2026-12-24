# Cold-start contamination control (arena#104)

A suite that scores whatever the system under test returns also
scores the first gradings served by a freshly loaded judge or
solver: cold caches, lazy initialization, JIT, and connection
setup land in the earliest cases. Case order is usually fixed, so
the contamination hits the same cases on every run and reads as
stable per-case difficulty. A mid-run restart (redeploy, pod
recycle, transport failover) re-contaminates the cases after it,
silently.

Serving mitigations are established (Distributed AI ch.9:
warmup on startup, keep-alive requests); the eval-validity port
here is adaptation.

## Mechanism

- **Warmup gate.** `ColdStartPolicy(warmup_probes=N)` declares N
  unscored dummy gradings through the full grading path before
  scoring opens. Probes are never scored and never appear in
  per-case records; the `warmup-probe` id namespace is reserved
  and refused for real cases. A probe failure means scoring never
  opens.
- **Cold quarantine.** Every case record carries the serving
  state at grading time. A case graded `cold` is marked
  `cold_contaminated`, excluded from the headline mean, and
  reported as its own stratum beside the headline (scale-separated
  reporting, arena#101). Quarantine is by serving state, never by
  position: a run declared `initial_state=WARM` scores its first
  case. Zero declared warmup on a cold path quarantines every
  case and the headline mean is `None`, never a fabricated 0.0.
- **Restart detection.** With a declared `batch_size`, the
  transport identity and a keep-alive probe are checked between
  batches. An identity change or a failed probe records a
  `RestartEvent` and reopens the warmup gate before the next
  batch. Monitoring without a batch size is refused: an unbatched
  run has no boundary to check at.
- **Manifest.** Every run declares initial state, declared
  warmup probes, probes sent, quarantine count, scored count,
  restart events, headline mean, and cold-stratum mean.
  `validate_manifest` recomputes each number from the per-case
  records. A record graded cold but scored into the headline
  cannot be constructed, and a recorded manifest carrying one
  fails `run_from_json` before any consumer reads a headline.

## Surfaces

- Library: `run_cold_start_controlled(cases, grade, policy,
  keep_alive=..., transport_identity=...)`.
- Engine: `EvalRunner.run(suite, agent_fn,
  cold_start_policy=..., keep_alive=..., transport_identity=...)`
  grades probes through the agent-plus-scorer path, stamps
  `serving_state` / `cold_contaminated` / `scored_in_headline`
  per result, excludes quarantined cases from passed/failed/pass
  rate, and attaches `cold_start_manifest` to the `RunResult`.
  Fan-out dispatch refuses: serving state is sequential. Without
  a policy, `run` behaviour is unchanged.
- CLI: `agenteval-bench cold-start --case
  examples/cold-start-case.json` validates a recorded run.
  Exit 0 PASS (manifest recomputes, headline exists), 1 FAIL
  (valid, but every case quarantined), 2 bad input.
- Demo: `python -m agenteval_bench.cold_start_demo` runs the
  adversarial judge whose first 3 gradings after each (re)start
  are degraded: naive mean biased low, gated mean at the true
  steady state, mid-run restart re-warmed.

## Honesty boundary

The gate knows only what the declared probes, keep-alive check,
and transport identity tell it. A warmup count declared too small
for the real cold regime, or a restart neither signal observes,
still contaminates. The manifest makes the declaration auditable;
it does not certify the declaration was sufficient. Scores come
from the caller's grading path.
