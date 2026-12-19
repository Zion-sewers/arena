"""Seeded demo of behavior barcodes and regime detection (arena#55).

Exit 0 only if every expectation holds:
- a square behavior window has the exact barcode topology predicts
  (one essential component, one loop born at the side length and
  dying at the diagonal), reported at every declared scale;
- a stretched window alerts against two baseline windows through
  bottleneck distance corroborated at multiple scales;
- the same change read on a sparse scale grid, corroborated at one
  scale only, is SUSPECT_NOT_CORROBORATED and does not alert;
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
    PersonaTrace,
    RegimeVerdict,
    assess_regime_change,
    compute_barcode,
    flag_single_scale,
)

POLICY = BarcodePolicy(
    version="1.0.0",
    scales=(0.5, 1.0, 2.0, 4.0),
    bottleneck_threshold=0.35,
    min_corroborating_scales=2,
    min_points=4,
    max_points=32,
    noise_lifetime=0.05,
)

SQUARE = ((0.0, 0.0), (1.0, 0.0), (1.0, 1.0), (0.0, 1.0))
BIG_SQUARE = ((0.0, 0.0), (3.0, 0.0), (3.0, 3.0), (0.0, 3.0))


def _report(window_id: str, points, policy: BarcodePolicy = POLICY):
    return compute_barcode(
        PersonaTrace(
            persona_id="persona_a",
            window_id=window_id,
            feature_names=("x", "y"),
            points=tuple(points),
        ),
        policy,
    )


def main() -> int:
    baseline = _report("base_a", SQUARE)
    print(baseline.summary())
    loops = baseline.intervals_in(1)
    assert len(loops) == 1
    assert abs(loops[0].birth - 1.0) < 1e-9
    assert loops[0].death is not None
    assert abs(loops[0].death - math.sqrt(2.0)) < 1e-9
    assert [row.scale for row in baseline.scale_rows] == list(POLICY.scales)

    baselines = [baseline, _report("base_b", tuple((x + 0.01, y) for x, y in SQUARE))]
    alert = assess_regime_change(baselines, _report("current", BIG_SQUARE))
    print(alert.summary())
    assert alert.verdict is RegimeVerdict.ALERT
    assert len(alert.corroborating_scales) >= 2

    sparse = replace(POLICY, scales=(0.5, 1.5, 10.0), bottleneck_threshold=0.2)
    suspect = assess_regime_change(
        [_report("base_a", SQUARE, sparse), _report("base_b", tuple((x + 0.01, y) for x, y in SQUARE), sparse)],
        _report("current", BIG_SQUARE, sparse),
    )
    print(suspect.summary())
    assert suspect.verdict is RegimeVerdict.SUSPECT_NOT_CORROBORATED
    assert not suspect.alerted

    jittered = _report("jitter", tuple((x + 0.02, y - 0.01) for x, y in SQUARE))
    quiet = assess_regime_change(baselines, jittered)
    print(quiet.summary())
    assert quiet.verdict is RegimeVerdict.NO_ALERT

    observation = flag_single_scale(baseline, 1.0)
    print(observation.summary())
    assert observation.trusted is False

    print(
        "honesty boundary: topology of recorded feature vectors only; "
        "feature extraction and scaling are the operator's declared "
        "choice, and seeded points are not source measurements."
    )
    print("behavior-barcodes demo: all expectations hold")
    return 0


if __name__ == "__main__":
    sys.exit(main())
