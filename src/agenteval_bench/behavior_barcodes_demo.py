"""Seeded demo of behavior barcodes and regime detection (arena#55).

Runs through the default policy and the strict JSON path, the way an
operator would. Exit 0 only if every expectation holds:
- an 8-point ring window (one loop in feature occupancy) has the
  exact barcode topology predicts, reported at every declared scale;
- a shape change (ring occupancy collapses to two separated
  clusters, not a rescaling) alerts against two baseline windows
  whose dispersion is above the noise lifetime, through bottleneck
  distance corroborated at multiple scales;
- the same windows read on a sparser scale grid, corroborated at
  one scale only, are SUSPECT_NOT_CORROBORATED and do not alert:
  grid choice alone flips the verdict, which is why the grid is
  declared and fingerprinted before the fact;
- a pure rescaling of the baseline features also moves bottleneck
  distance and alerts, named out loud: feature scaling is the
  operator's declared choice and this module does not normalize it;
- jitter inside the stability bound does not alert, and a
  single-scale flag is marked untrusted.

Any failure raises, so CI can gate on this demo directly. Points are
seeded illustrations in declared feature units, not source numbers.
"""

from __future__ import annotations

import math
import sys
from dataclasses import replace

from agenteval_bench.behavior_barcodes import (
    BarcodePolicy,
    RegimeVerdict,
    assess_regime_change,
    compute_barcode,
    default_barcode_policy,
    flag_single_scale,
    trace_from_json,
)

FEATURES = ["exploration", "verbosity"]


def _ring(radius: float, phase: float = 0.0) -> list[list[float]]:
    return [
        [
            radius * math.cos(phase + step * math.pi / 4.0),
            radius * math.sin(phase + step * math.pi / 4.0),
        ]
        for step in range(8)
    ]


def _two_clusters() -> list[list[float]]:
    points: list[list[float]] = []
    for center in (-1.5, 1.5):
        for dx, dy in ((-0.2, -0.2), (0.2, -0.2), (0.2, 0.2), (-0.2, 0.2)):
            points.append([center + dx, dy])
    return points


def _report(window_id: str, points: list[list[float]], policy: BarcodePolicy):
    trace = trace_from_json(
        {
            "persona_id": "persona_a",
            "window_id": window_id,
            "feature_names": FEATURES,
            "points": points,
        }
    )
    return compute_barcode(trace, policy)


def main() -> int:
    policy = default_barcode_policy()
    baseline_a = _report("base_a", _ring(1.0), policy)
    baseline_b = _report("base_b", _ring(1.15, phase=0.05), policy)
    print(baseline_a.summary())
    loops = baseline_a.intervals_in(1)
    assert len(loops) == 1
    assert abs(loops[0].birth - 2.0 * math.sin(math.pi / 8.0)) < 1e-9
    assert [row.scale for row in baseline_a.scale_rows] == list(policy.scales)
    assert baseline_a.feature_names == tuple(FEATURES)

    baselines = [baseline_a, baseline_b]
    alert = assess_regime_change(baselines, _report("current", _two_clusters(), policy))
    print(alert.summary())
    assert alert.verdict is RegimeVerdict.ALERT
    assert alert.alerted and not alert.abstained
    assert len(alert.corroborating_scales) >= 2
    assert not alert.baselines_effectively_single_sample
    assert alert.baseline_dispersion > policy.noise_lifetime
    assert alert.feature_names == tuple(FEATURES)

    sparse = replace(policy, scales=(0.1, 0.25, 1.0))
    suspect = assess_regime_change(
        [
            _report("base_a", _ring(1.0), sparse),
            _report("base_b", _ring(1.15, phase=0.05), sparse),
        ],
        _report("current", _two_clusters(), sparse),
    )
    print(suspect.summary())
    print(
        "lesson: the same windows flip from ALERT to "
        "SUSPECT_NOT_CORROBORATED by grid choice alone; declare and "
        "fingerprint the grid before reading a verdict"
    )
    assert suspect.verdict is RegimeVerdict.SUSPECT_NOT_CORROBORATED
    assert not suspect.alerted and not suspect.abstained

    rescaled = assess_regime_change(baselines, _report("rescaled", _ring(3.0), policy))
    print(rescaled.summary())
    print(
        "lesson: a pure rescaling of feature units also alerts; "
        "scaling is the operator's declared choice, never normalized "
        "away silently"
    )
    assert rescaled.verdict is RegimeVerdict.ALERT

    jittered = _report("jitter", _ring(1.02, phase=0.01), policy)
    quiet = assess_regime_change(baselines, jittered)
    print(quiet.summary())
    assert quiet.verdict is RegimeVerdict.NO_ALERT
    assert not quiet.alerted and not quiet.abstained

    observation = flag_single_scale(baseline_a, 1.0)
    print(observation.summary())
    assert observation.trusted is False

    print(
        "honesty boundary: topology of recorded feature vectors only; "
        "step order, feature extraction and scaling are the "
        "operator's declared choice, and seeded points are not "
        "source measurements."
    )
    print("behavior-barcodes demo: all expectations hold")
    return 0


if __name__ == "__main__":
    sys.exit(main())
