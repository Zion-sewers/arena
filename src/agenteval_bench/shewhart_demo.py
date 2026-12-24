"""Shewhart suite-drift demo (arena#103).

Drift-injected history signals run-rule at the completing run, an
alternating in-control history stays silent at the declared budget,
doubled spread fires the upper-only variance chart, halved spread
does not, and limits do not move when the stream drifts.
"""

from __future__ import annotations

import math

from agenteval_bench.shewhart import (
    RebaselineEvent,
    RunObservation,
    freeze_chart,
    monitor,
    rebaseline,
)


def _run(index: int, mean: float, variance: float = 1.0) -> RunObservation:
    return RunObservation(
        run_index=index, mean=mean, variance=variance, subgroup_size=5
    )


def main() -> None:
    baseline = [_run(i, -0.5 if i % 2 == 0 else 0.5) for i in range(8)]
    chart = freeze_chart("gate-suite", baseline)
    lower, upper = chart.mean_limits
    budget = chart.false_alarm_budget
    print(
        f"chart frozen: center={chart.center:.3f} sigma={chart.sigma_run:.3f} "
        f"mean limits=[{lower:.3f}, {upper:.3f}] "
        f"variance UCL(df=4)={chart.variance_ucl(4):.3f} "
        f"false-alarm union bound={budget.union_bound:.4f}/run"
    )

    # Slow drift, 0.25 sigma per run: no point near a limit, pattern fires.
    drift = [
        _run(8 + i, chart.center + 0.25 * (i + 1) * chart.sigma_run)
        for i in range(8)
    ]
    signals = monitor(chart, drift)
    assert [(s.kind, s.rule, s.run_index) for s in signals] == [
        ("suite-drift", "run-rule", 14)
    ], signals
    print(f"drift 0.25..2.0 sigma: {signals[0].detail} at run 14, no limit violation")

    # In-control alternating stream: silent over 40 points.
    calm = [_run(8 + i, 0.25 if i % 2 == 0 else -0.25) for i in range(40)]
    assert monitor(chart, calm) == ()
    print("alternating in-control stream: silent over 40 points")

    # Spread increase fires; spread decrease correctly does not.
    assert [s.rule for s in monitor(chart, [_run(8, 0.0, variance=4.0)])] == [
        "variance-ucl"
    ]
    assert monitor(chart, [_run(8, 0.0, variance=0.25)]) == ()
    print("doubled sd fires variance-ucl; halved sd silent (upper-only chart)")

    # Limits never chase the stream; only a declared event re-baselines.
    assert chart.mean_limits == (lower, upper)
    moved = rebaseline(
        chart,
        [_run(20 + i, 1.5 if i % 2 == 0 else 2.5) for i in range(8)],
        RebaselineEvent(kind="judge-change", reference="judge v2 rollout"),
    )
    assert math.isclose(moved.center, 2.0)
    assert math.isclose(chart.center, 0.0)
    print("limits frozen under drift; declared judge-change re-baselines, old chart intact")
    print("shewhart demo: PASS")


if __name__ == "__main__":
    main()
