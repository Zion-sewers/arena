# Workload-realism gate (arena#105)

Selection and capacity claims require the declared production
workload matrix, not a fixed-length cell. A benchmark that runs one
fixed length at one concurrency can crown a winner that production
traffic reverses: short prompts hide the code paths long documents
trigger, and low concurrency hides batching and memory pressure.
Every other gate can be green while the claim is still an artifact
of the cell it was measured on.

## What a run declares

Every run declares a versioned workload profile: cells over input
length, output length, and concurrency, each with its share of
production traffic. The weights are the declared length and
concurrency distribution and must sum to 1. The profile carries a
content hash; the run record and the claim must both match it, so
weights edited after the run, or a claim borrowed from another
profile version, fail by typed finding kind.

## Claim scoping

- Component claims (this path is faster on this cell) may rest on a
  single cell. The gate scopes claims; it does not ban controlled
  comparisons.
- Selection claims (system A over B for a declared use) and capacity
  claims (the system sustains X throughput under the declared mix)
  require every required cell: every cell whose production weight is
  at or above the declared threshold. The threshold defaults to 0.1
  and may only be stricter; a higher threshold would declare
  required cells away. Weight is aggregated by cell shape, so
  splitting one production cell into identical-shape pieces below
  the threshold does not make it optional, measured coverage must
  be the full declared matrix (omitted cells carry unbounded
  values, so any omitted share can reverse a close aggregate;
  the threshold names the cells whose absence is reported as a
  missing required cell, coverage names the rest), and a
  selection claim needs both systems measured on
  the same cells, so optional-cell cherry-picking cannot move a
  close result.
- A selection or capacity claim whose run is missing a required
  cell is recorded UNSUPPORTED, not as a win for either side.

## The report

The report carries per-cell results plus each system's
profile-weighted aggregate and its measured coverage weight, so a
winner reversal between the fixed cell and the weighted aggregate
is visible in the report itself. Latency aggregates as the
traffic-weighted mean. Throughput aggregates harmonically
(1 / sum(weight / cell throughput)) because slow cells hold each
request longer; an arithmetic mean of cell throughputs overstates
capacity exactly where long cells bite. The claimed winner must win
the recomputed aggregate, a tie is not a win, and a quoted aggregate
must recompute from the per-cell results.

Re-weighting a profile creates a new derived record: new version,
parent hash pointing at the original, original record frozen and
never edited.

## Run it

```
agenteval-bench workload-realism --case examples/workload-realism-case.json
PYTHONPATH=src python -m agenteval_bench.workload_realism_demo
```

Exit 0 PASS, 1 FAIL or UNKNOWN, 2 bad input. The demo and the
shipped example are synthetic fixtures, disclosed as such: they
prove the gate mechanics, not any real engine's quality.

## Limits

The gate checks claims against the declared profile, not the
profile against production. A profile that declares away the long
cells, or splits them into near-duplicate shapes each below the
threshold, passes this gate and fails in production; deriving the
profile from production traces is a separate concern (#41). Per-cell
values are recorded inputs: the gate recomputes aggregates from
them but cannot check that a cell was measured honestly, at the
declared lengths, or with enough samples to be stable. Those stay
with review and with the metric ledger, which audits the chosen
metric's assumptions (#56); this gate rejects a claim whose
workload cannot support it.
