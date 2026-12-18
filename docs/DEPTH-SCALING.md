# Depth scaling: report the breakpoint, not a single accuracy number

Issue: arena#61. Module: `src/agenteval_bench/depth_scaling.py`.
Demo: `PYTHONPATH=src python -m agenteval_bench.depth_scaling_demo`.
CLI: `agenteval-bench depth --observations examples/depth-observations.json --axis hops --model scripted-depth-4 --task-family synthetic-chain`.
Protocol only: the CLI consumes pre-scored observations; the chain
generator and scorer are library functions with no CLI surface yet.

## The problem

A single accuracy number averages over complexity. A model that is
exact on 2-hop chains and collapses on 8-hop chains can still print a
respectable mean, and the mean says nothing about where it breaks.
The dominant reasoning failure modes (drift, contradiction
accumulation, recursive error amplification, context forgetting) are
functions of depth, so the eval is a function of depth too.

## The protocol

Every task declares measurable complexity axes: reasoning hops
(dependency depth), constraint count, chain length in steps,
distractor count (`ComplexityAxes`). A sweep varies one axis at a
time with the other three held constant (a sweep whose off-axis
values vary is refused as confounded, and the fixed off-axis vector
travels in the report), and records
three curves per level: final-answer accuracy, contradiction rate
(fraction of chains with at least one deterministic re-check
failure), and step-validity (fraction of declared steps that were
valid). Validity is fitted with a weighted isotonic (monotone
non-increasing) regression, so one lucky level cannot push the
breakpoint later.

Two numbers replace the flat score:

- **Depth breakpoint**: the first level whose fitted validity leaves
  the calibration band (below `1 - alpha`, alpha default 0.1).
  Levels below it are the measured operating envelope. `None` means
  no collapse inside the swept range, which supports an envelope
  claim only up to the largest swept level. The summary prints
  alpha and the minimum n per level next to the envelope: the
  breakpoint is a point estimate with no uncertainty interval, and
  the word for it is "measured", not "certified".
- **Degradation slope**: least-squares slope of fitted validity per
  unit of complexity over the full swept range, the same segment
  for every report so slopes stay comparable when breakpoints
  differ. Signed; 0 means fitted validity is flat over the sweep.

## The gate

`check_depth_regression(baseline, candidate)` reads breakpoint and
slope, plus per-level contradiction (rate and mean count) and accuracy
guards so those curves cannot collapse behind a holding validity
curve. A candidate
whose mean accuracy rises while its breakpoint moves earlier fails.
A candidate that dominates the baseline at every level passes even
if its slope is steeper because it started higher. A bare accuracy
number offered as a gate input is refused with
`SingleAccuracyError`. Baseline and candidate must share task
family, axis, levels, fixed off-axis vector, and policy, or the
gate refuses them as incomparable. Report construction validates
its own invariants, so a hand-built report whose breakpoint
contradicts its fitted curve cannot be constructed.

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

A breakpoint is a property of (model, task family, axis, fixed
off-axis vector, policy), not a universal reasoning-depth constant,
and every report carries all of them plus a sha256 fingerprint over
identity and the canonical observations. Identity is required
input (`--model`, `--task-family`, `--baseline-model`): an
unattributed breakpoint cannot be filed or gated on.
`verify_depth_report` recomputes the report from the observations;
editing either breaks verification. That is tamper-evidence, not
forgery-proof. The `depth_breakpoint` metric is filed SOFT and
UNBACKED in the metric ledger (fitted from the same observations it
summarizes), so the audit flags it in every CLI report and
`--strict-ledger` downgrades a passing gate to exit 1.

The envelope is defined on fitted step-validity only: a model can
sit inside the envelope with poor accuracy, which is why the gate
also guards per-level raw validity, accuracy, and contradiction
rate and mean count, and why all three curves print together.
Sweeping steps at fixed hops adds parallel depth-1 branches, which
dilute a deep failure in the validity fraction; sweep hops at
fixed steps to isolate dependency depth. Curves serialize to plain
JSON (`DepthReport.to_dict()`) so they can
live in the immutable snapshots of arena#38. This module does not
write snapshots itself. Perturbation at fixed depth is arena#53;
this module scales depth itself.

## CLI exit codes

- 0: measured, and the regression gate passed when
  `--baseline-observations` was given.
- 1: breakpoint regressed or slope steepened (or strict-ledger
  downgrade of a passing gate verdict; a measurement-only run has
  no verdict to downgrade and exits 0 with the flag printed).
- 2: bad input, bad policy, unknown flag, missing identity, a
  confounded sweep, or an unmeasured (thin) sweep.

## Evidence tags

- Compositional-generalization gap in the process-supervision
  literature: established.
- Effective-reasoning-depth as a multi-metric curve protocol:
  adaptation of the issue's framework.
- Breakpoint-as-release-gate with an alpha band: adaptation.
