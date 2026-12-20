# Dedup-before-aggregation gate (arena#85)

Eval harnesses ingest traces under at-least-once delivery: retries,
redelivered events, double-logged tool calls. Every duplicate event
that survives into aggregation silently moves benchmark scores, so a
score change can be pure delivery noise. Streaming pipelines put
deduping before aggregation as a named stage (system-design notes
section 12, adaptation); the bench does the same, and proves the
stage is load-bearing.

## What a case records

Per run, the recorded trace events and the declared pipeline stages.
Each event carries its delivery identity (`source`, `event_id`,
`sequence`), its `task`, and its `score`. Thresholds (pass threshold,
gate threshold, minimum unique events, invariance epsilon) are
declared in the case, with visible defaults in `Thresholds`.
Scores are not assumed normalized: any finite score is accepted on
whatever scale the benchmark declares (0-100 points, Elo-like,
negative-valued), and the pass and gate thresholds are
declared on that same scale. The defaults (0.5, 0.6) suit a
normalized scale; a case on another scale declares its own
thresholds. Higher is better: pass and gate compare
score >= threshold, so a lower-is-better metric must be negated
before recording. The report echoes the thresholds actually used,
so a scale mismatch is visible in the output, not silent. Only
the duplicate-injection fractions are rates in
[0, 1]. The invariance epsilon is absolute, in score units; exact
dedup yields a delta of exactly 0.0 on any scale, so the default
1e-12 needs no rescaling. NaN and infinite scores or thresholds
are refused. The
duplicate-injection rates are not configurable: 5 percent and 20
percent, fixed in code, so a case cannot weaken its own test.

## Rules

- The dedup key is (source, event_id, sequence). Source identity is
  part of the key, not just a content hash: the same `event_id` from
  two sources is two events, and the same content under a new
  sequence is a new event.
- Aggregation accepts only the `DedupedStream` minted by
  `dedup_stage`; a raw event list is refused by type. A case whose
  declared pipeline aggregates before deduping, never dedups, or
  never aggregates FAILs as a bypassed stage.
- The audit injects exact duplicates at 5 percent and 20 percent
  into the deduped set, interleaved out of order, and requires the
  mean score, pass rate, per-task means, counts, and gate decision
  to be invariant within the declared epsilon (default 1e-12). Any
  movement FAILs.
- Two events sharing a key but disagreeing on task or score are
  identity reuse, not redelivery. The audit FAILs and reports no
  aggregate, rather than picking a record by arrival order.
- Absorption is reported per run alongside the scores: input count,
  unique count, duplicates absorbed, absorption rate, and absorbed
  counts per source. The audit also records how far the raw
  un-deduped mean would have moved under the same injection, which
  is the evidence that the stage is load-bearing.
- Too few unique events (below the declared minimum) is UNKNOWN,
  never a vacuous pass.

## Limits

This validates the recorded event stream, not the producer. Events
lost before recording, or duplicates minted with fresh `event_id`
values by a buggy producer, are invisible here; identity is only as
honest as the source that assigns it. Stage order is declared in the
case: the audit proves invariance of this aggregation path and
refuses raw streams at its own type boundary, but a pipeline that
lies about its stages and aggregates elsewhere is outside its reach.

## Run it

```
agenteval-bench dedup-gate --case examples/dedup-gate-case.json
PYTHONPATH=src python -m agenteval_bench.dedup_gate_demo
```

Exit 0 PASS, 1 FAIL or UNKNOWN, 2 bad input. The shipped example is
a redelivered run: 46 recorded events, 40 unique, 6 duplicates
absorbed, verdict PASS.
