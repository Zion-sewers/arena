# Failure-mode lens battery (arena#100)

Aggregate scores hide regime change. Four poisoned traces in a batch
of 22 barely move the pass rate, but they form a new failure regime
(high retries, high tool errors, long turns). This battery runs the
Mapper protocol (Singh et al. 2007) over trace batches and gates the
release on novel structure instead of aggregate movement.

## Mechanism

1. Declared lens: failure load is
   `retry_weight * retries + error_weight * tool_errors`, with the
   weights declared in `LensConfig`.
2. Declared cover: `resolution` overlapping intervals span the
   declared range `[lens_min, lens_max]`; `overlap` is the fraction
   of an interval shared with its neighbour. The range is fixed by
   declaration, never fitted to the batch, so interval identity is
   comparable between the reference and candidate graphs. Traces
   outside the range land in explicit underflow/overflow nodes.
3. Per-interval clustering: inside one interval, traces cluster by
   turns band (`turns // turns_band_width`). A node is
   `(interval_index, turns_band)`; identity excludes member ids and
   support, so the same regime re-run produces the same nodes.
   Nodes below the declared `min_support` are excluded, and the
   parameter travels with the graph record.
4. Nerve graph: two nodes share an edge when a trace belongs to
   both, which happens in the overlap of two cover intervals.
5. Gate: any candidate node or edge absent from the reference graph
   is a novel failure regime. Verdict FAIL, human review required
   before release. Missing structure is reported, not gated. An
   empty candidate, an empty reference, a side whose traces all
   fall below the declared `min_support` (no structure observed), or
   a candidate below the declared `min_candidate_coverage` fraction
   of the reference batch size (default 0.5) is UNKNOWN, never a
   vacuous PASS: a truncated candidate recording has zero novel
   structure by construction. Graphs built under different declared
   configs refuse to compare.

The estimand, stated exactly: the set difference of node keys and
edge keys between the candidate nerve graph and the reference nerve
graph, both built from the recorded trace batches under one declared
config. It is a deterministic structural comparison of two recorded
batches. It estimates no population failure rate, carries no sampling
uncertainty, and claims nothing about batches that were not recorded.
Pass rates in the report are descriptive context only. The sampling
unit is one recorded trace; a batch is the set of traces recorded for
one run. The reference batch is the recorded batch from the last
accepted run, supplied by the caller; this battery does not choose
or refresh it. `min_support` changes the quantity: clusters below it
are excluded from both graphs before the set difference, so a novel
regime whose clusters all fall below `min_support` does not appear
in the estimand at all, and a side with no retained clusters is
UNKNOWN rather than PASS. The declared `min_support` travels with
the graph and report record.

A report is bound to the two graphs it summarises and re-derives its
verdict, counts, novel/missing structure, and pass rates from them;
a PASS cannot be minted without graphs that earn it. A graph must be
a complete nerve: an edge exists exactly where two nodes share a
trace, with shared ids equal to the full member intersection. Cover
membership uses exact rational arithmetic, so a lens value exactly
on `lens_max` or any interval boundary is deterministic for every
declared config.

## Acceptance (tests/test_tda_mechanisms.py::TestFailureModeLens)

- Same regime re-run: zero novel edges, PASS.
- Injected failure mode (5 retries, 5 tool errors, 20 turns):
  novel nodes and edges flagged, FAIL.
- Naive pass rate on the same poisoned batch stays above 0.5,
  proving the aggregate is blind.
- Empty batch: empty graph, no crash, UNKNOWN.

## Run

```bash
PYTHONPATH=src python -m agenteval_bench.failure_mode_lens_demo --case examples/failure-mode-lens-case.json
```

## Honesty limits

The gate validates recorded structure, not provenance: a fabricated
self-consistent graph or invented traces are invisible here.
Resolution and overlap choices matter, which is why they are
declared, travel with the graph, and must match before comparison.
A single trace crossing a boundary costs a human review;
`min_support` is the declared knob for that noise, and using it is
on the record.
