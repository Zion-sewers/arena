# Depth scaling: report the breakpoint, not a single accuracy number

Issue: arena#61. Module: `src/agenteval_bench/depth_scaling.py`.
Demo: `PYTHONPATH=src python -m agenteval_bench.depth_scaling_demo`.
CLI: `agenteval-bench depth --observations examples/depth-observations.json --axis hops`.

## The problem

A single accuracy number averages over complexity. A model that is
exact on 2-hop chains and collapses on 8-hop chains can still print a
respectable mean, and the mean says nothing about where it breaks.
The dominant reasoning failure modes (drift, contradiction
accumulation, recursive error amplification, context forgetting) are
functions of depth, so the eval is a function of depth too.

## The protocol

Every task declares measurable complexity axes: reasoning hops,
constraint count, chain length in steps, distractor count
(`ComplexityAxes`). A sweep varies one axis at a time and records
three curves per level: final-answer accuracy, contradiction rate
(fraction of chains with at least one deterministic re-check
failure), and step-validity (fraction of declared steps that were
valid). Validity is fitted with a weighted isotonic (monotone
non-increasing) regression, so one lucky level cannot push the
breakpoint later.

Two numbers replace the flat score:

- **Depth breakpoint**: the first level whose fitted validity leaves
  the calibration band (below `1 - alpha`, alpha default 0.1).
  Levels below it are the certified operating envelope: "verified
  for chains up to K hops". `None` means no collapse inside the
  swept range, which certifies only up to the largest swept level.
- **Degradation slope**: least-squares slope of fitted validity per
  unit of complexity over the collapse segment. Signed; 0 means no
  measured collapse.

## The gate

`check_depth_regression(baseline, candidate)` reads breakpoint and
slope only. A candidate whose mean accuracy rises while its
breakpoint moves earlier fails. A bare accuracy number offered as a
gate input is refused with `SingleAccuracyError`. Baseline and
candidate must sweep the same axis, levels, and policy, or the gate
refuses them as incomparable.

Refusals, never repairs: fewer than three distinct levels, a level
with fewer observations than policy (`min_per_level`, default 5), or
a degenerate alpha above 0.5 all raise `DepthScalingError`. A thin
level is where collapse hides; dropping it would recreate the flat
number this module exists to replace.

## Task generator and scorer

`generate_chain_task(axes, seed)` builds a synthetic multi-hop
arithmetic chain with known-good intermediate steps, stated
constraints, and distractor facts, deterministically from the seed.
`score_chain_response(task, response)` re-checks a recorded response
step by step: step-validity is the fraction of steps answered with
the correct value; a contradiction is a step index answered with two
different values or a final answer disagreeing with the response's
own last step. No judge model runs here. A calibrated judge rubric
can supply `DepthObservation` rows instead; its calibration
discipline belongs to the judge modules.

## Honesty boundary

A breakpoint is a property of (model, task family, axis, policy),
not a universal reasoning-depth constant, and every report carries
all four plus a sha256 fingerprint over the canonical observations.
`verify_depth_report` recomputes the report from the observations;
editing either breaks verification. That is tamper-evidence, not
forgery-proof. The `depth_breakpoint` metric is filed SOFT and
UNBACKED in the metric ledger (fitted from the same observations it
summarizes), so the audit flags it in every CLI report and
`--strict-ledger` downgrades a passing gate to exit 1.

Curves serialize to plain JSON (`DepthReport.to_dict()`) so they can
live in the immutable snapshots of arena#38. This module does not
write snapshots itself. Perturbation at fixed depth is arena#53;
this module scales depth itself.

## CLI exit codes

- 0: measured, and the regression gate passed when
  `--baseline-observations` was given.
- 1: breakpoint regressed or slope steepened (or strict-ledger
  downgrade).
- 2: bad input, bad policy, or an unmeasured (thin) sweep.

## Evidence tags

- Compositional-generalization gap in the process-supervision
  literature: established.
- Effective-reasoning-depth as a multi-metric curve protocol:
  adaptation of the issue's framework.
- Breakpoint-as-release-gate with an alpha band: adaptation.
