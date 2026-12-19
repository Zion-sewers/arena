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
scales for the current window and every baseline, the per-dimension
bottleneck distances, and a WEAKER THAN DEFAULT POLICY stamp when
the threshold or noise lifetime is looser than the default.

## Honesty boundary

The module computes topology of recorded feature vectors. It does not
extract features from raw persona traces, verify that the declared
features capture behavior, or normalize coordinates: feature scaling
is the operator's declared choice and changes distances, so feature
names and the policy travel with every report. Homology above
dimension 1 is not computed. Windows above the policy point cap are
refused rather than silently truncated, because exact reduction
above the cap would change the topology being reported; split the
window or declare a larger cap in a new policy version. Default
policy values are declared starting points in operator feature
units, not measurements from the source.

Demo: `PYTHONPATH=src python -m agenteval_bench.behavior_barcodes_demo`
(exact square barcode, corroborated alert, one-scale suspect refused
as an alert, jitter quiet, single-scale flag untrusted). Tests:
`tests/test_behavior_barcodes.py`, including a hypothesis property
test that bottleneck distance is a metric on computed reports.

## Using it on recorded data

Traces and policy parse from strict JSON (`trace_from_json`,
`policy_from_json`; exact keys, declared grid enforced at parse).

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
- The policy refuses `bottleneck_threshold < noise_lifetime / 2`:
  a bar crossing the noise boundary under an epsilon perturbation
  would otherwise cost about `noise_lifetime / 2` in filtered
  bottleneck distance and manufacture a corroborated alert.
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
- Step order carries no information in a point cloud: a purely
  sequential regime change with the same state occupancy is
  invisible here.
