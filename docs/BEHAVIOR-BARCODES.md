# Behavior barcodes and regime-change detection (arena#55)

Source: Carlsson and Vejdemo-Johansson, "Topological Data Analysis"
(catalog G.31), adaptation. The issue extract states the mechanism:
persistent homology separates signal from noise across scales through
barcode lifetimes, bottleneck distance detects regime change, and
single-scale features are suspect as noise.

## The reporting discipline

`agenteval_bench.behavior_barcodes` makes the three acceptance
criteria structural:

- **Multi-scale reporting is mandatory.** A persona trace window is a
  point cloud, one point per recorded behavior step over declared
  named features. `compute_barcode` computes the exact H0/H1 barcode
  of the Vietoris-Rips filtration (boundary-matrix reduction over
  GF(2), stdlib only, no sampling) and returns one scale row per
  declared scale: Betti numbers beta0 and beta1 plus persistence
  mass. The policy refuses a grid of fewer than three scales, the
  report refuses rows that do not cover the grid exactly, and the
  summary prints every row. There is no single-scale result type.
- **Regime-change alerts fire on bottleneck distance against
  baseline.** `assess_regime_change` computes the exact bottleneck
  distance (threshold bipartite matching with diagonal matching,
  essential bars matched to essential bars) from the current window
  to the nearest of at least two baseline windows, per homology
  dimension. A current window matching any recorded baseline regime
  does not alert. Finite bars at or below the declared
  `noise_lifetime` are excluded on both sides; essential bars never
  are.
- **Single-scale anomaly flags are not trusted alone.** An alert
  additionally requires the Betti profile to disagree with every
  baseline at at least `min_corroborating_scales` declared scales,
  and the policy refuses that floor below 2. Bottleneck distance
  above threshold without corroboration is
  `SUSPECT_NOT_CORROBORATED`, reported with its evidence and never
  an alert. `flag_single_scale` records what caught an operator's
  eye as an observation with `trusted=False`; it is not a barcode
  report and cannot enter regime assessment, so no code path
  converts a one-scale flag into an alert. Post-hoc scale choice is
  refused: the flagged scale must be in the declared grid.

The scale grid, threshold, corroboration floor, and noise lifetime
are fingerprinted with every trace, so the grid that produced an
alert cannot be swapped silently. An assessment summary renders all
scales for the current window and every baseline, the feature
names, the per-dimension bottleneck distances, a boundary line
(topology of recorded feature vectors only; step order and feature
scaling are not assessed), and a DEVIATES FROM DEFAULT POLICY stamp
when the threshold or noise lifetime differs from the default in
either direction. The default is an uncalibrated starting point in
operator feature units, so the stamp is a deviation flag, not a
quality grade: a lower threshold alerts more readily and is stamped
exactly like a higher one.

## Honesty boundary

The module computes topology of recorded feature vectors. It does not
extract features from raw persona traces, verify that the declared
features capture behavior, or normalize coordinates: feature scaling
is the operator's declared choice and changes distances, so feature
names and the policy travel with every report and every assessment
summary. Step order carries no information in a point cloud: a
purely sequential regime change with the same state occupancy is
invisible here, and an H1 loop is a loop in feature occupancy, not
a cycle in time. Homology above dimension 1 is not computed. Windows above the policy point cap are
refused rather than silently truncated, because exact reduction
above the cap would change the topology being reported; split the
window or declare a larger cap in a new policy version. Default
policy values are declared starting points in operator feature
units, not measurements from the source.

Demo: `PYTHONPATH=src python -m agenteval_bench.behavior_barcodes_demo`
(default policy through the JSON path: exact ring barcode, a
shape-change alert against dispersed baselines, the same windows
flipped to a one-scale suspect by grid choice alone, a pure feature
rescaling alerting and named as such, jitter quiet, single-scale
flag untrusted). Tests:
`tests/test_behavior_barcodes.py`, including a hypothesis property
test that bottleneck distance is a metric on computed reports.

## Using it on recorded data

Traces and policy parse from strict JSON (`trace_from_json`,
`policy_from_json`; exact keys, declared grid enforced at parse).

Preprocessing contract, before any of that: windows are fixed-size
(point counts must match across baselines and current; the default
policy bounds windows to 8 to 32 points) and points inside a window
must be distinct. Discrete behavior features (counts, flags, tool
choices) repeat exact vectors constantly, so raw discrete traces
fail at parse. The legitimate move is a declared aggregation into
continuous features, recorded with the trace; never silent jitter,
which moves the topology by an undeclared amount.

Calibration: the default grid (0.25 to 2.0), threshold (0.35), and
noise lifetime (0.05) are uncalibrated starting points in your
feature units. Choose the grid and threshold against observed
pairwise distances or bar deaths in your units, and declare the
chosen policy version before reading a verdict; grid choice alone
can flip ALERT to SUSPECT_NOT_CORROBORATED on identical windows.

Branch on `verdict`, not on the `alerted` boolean: `alerted` is
False for NO_ALERT, SUSPECT_NOT_CORROBORATED, and the
INCOHERENT_BASELINES abstention alike. `assessment.abstained` is
True exactly for the abstention, which means unknown, not quiet.

```python
from agenteval_bench.behavior_barcodes import (
    assess_regime_change, compute_barcode, default_barcode_policy,
    policy_from_json, trace_from_json,
)

policy = default_barcode_policy()
baselines = [compute_barcode(trace_from_json(w), policy) for w in baseline_windows]
current = compute_barcode(trace_from_json(current_window), policy)
print(current.summary())  # every declared scale, full barcode
assessment = assess_regime_change(baselines, current)
print(assessment.summary())
```

## Structural guards added under critique

- Adjacent declared scales must differ by a factor of at least 1.5,
  so a dense grid cluster around one transition cannot manufacture
  corroboration. Corroboration reads the significant-bar Betti
  profile, so a bar at or below `noise_lifetime` cannot corroborate.
- The policy refuses `bottleneck_threshold <= noise_lifetime / 2`:
  a bar crossing the noise boundary under an epsilon perturbation
  costs slightly more than `noise_lifetime / 2` in filtered
  bottleneck distance, so even the equality point manufactures a
  corroborated alert. The stability margin is
  `threshold - noise_lifetime / 2`.
- Baseline windows must be distinct point sets, windows must carry
  matched point counts, and duplicate points inside a window are
  refused, because sampling density and multiplicity move beta0 and
  H0 death times without any regime change.
- Baseline dispersion is computed and reported. Dispersion above
  the alert threshold abstains as `INCOHERENT_BASELINES` instead of
  letting nearest-baseline matching silently suppress alerts.
  Dispersion within the noise lifetime is flagged
  `baselines_effectively_single_sample`, because near-identical
  baselines are one regime sample, not two.
- Result types are re-verified at consumption: a report mutated
  after production is refused by `assess_regime_change` and
  `flag_single_scale`, not only at construction. Duplicate baseline
  detection is order-insensitive, so a permuted copy of a baseline
  point set is still one sample.
