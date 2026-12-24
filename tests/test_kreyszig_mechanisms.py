"""Kreyszig mechanism tests: Shewhart run rule for suite streams (arena#103).

Acceptance pins from the issue: constructed drift 0.25..2.0 sigma trips
the run rule with no limit violation; an alternating in-control stream
stays silent over 40 points; a doubled spread exceeds the upper-only
variance UCL while a halved spread correctly does not fire. The traps
around them: limits frozen from the declared window never chase the
stream, re-baseline needs a declared event, a centerline point or an
index gap breaks a run, baseline runs are not monitored evidence, and
the chi-square quantile matches tabulated values (df=4, alpha=1%
gives c=13.28).
"""

from __future__ import annotations

import json
import math
from dataclasses import FrozenInstanceError

import pytest

from agenteval_bench.shewhart import (
    RebaselineEvent,
    RunObservation,
    ShewhartChart,
    ShewhartPolicy,
    SuiteDriftSignal,
    chi_square_cdf,
    chi_square_quantile,
    freeze_chart,
    history_from_json,
    monitor,
    rebaseline,
)

SQRT2 = math.sqrt(2.0)


def _run(index: int, mean: float, variance: float = 1.0, size: int = 5) -> RunObservation:
    return RunObservation(
        run_index=index, mean=mean, variance=variance, subgroup_size=size
    )


def _chart(policy: ShewhartPolicy | None = None) -> ShewhartChart:
    # Declared in-control window: 8 runs, means alternating -0.5/+0.5
    # (center 0, sigma_run = sqrt(2/7)), within-run variance 1.0, df=4.
    baseline = [_run(i, -0.5 if i % 2 == 0 else 0.5) for i in range(8)]
    return freeze_chart("gate-suite", baseline, policy)


class TestShewhartRunRule:
    """The issue's acceptance test, verbatim in shape."""

    def test_constructed_drift_trips_run_rule_without_limit_violation(self) -> None:
        chart = _chart()
        # Drift 0.25 sigma per run, 0.25..2.0 sigma: every point inside
        # the alpha=1% limits (2.576 sigma), all on one side.
        drift = [
            _run(8 + i, chart.center + 0.25 * (i + 1) * chart.sigma_run)
            for i in range(8)
        ]
        signals = monitor(chart, drift)
        assert [s.rule for s in signals] == ["run-rule"]
        signal = signals[0]
        assert signal.kind == "suite-drift"
        assert signal.suite == "gate-suite"
        # The rule completes at the 7th consecutive run above center.
        assert signal.run_index == 14
        assert "run rule" in signal.detail

    def test_alternating_in_control_stream_silent_over_40_points(self) -> None:
        chart = _chart()
        stream = [
            _run(8 + i, 0.25 if i % 2 == 0 else -0.25) for i in range(40)
        ]
        assert monitor(chart, stream) == ()

    def test_doubled_spread_exceeds_variance_ucl_halved_does_not(self) -> None:
        chart = _chart()
        # Pooled variance 1.0, df=4, alpha=1%: UCL factor 13.2767/4.
        assert chart.variance_ucl(4) == pytest.approx(13.2767 / 4, rel=1e-4)
        doubled_sd = _run(8, 0.0, variance=4.0)  # sd doubled, variance x4
        signals = monitor(chart, [doubled_sd])
        assert [s.rule for s in signals] == ["variance-ucl"]
        assert signals[0].run_index == 8
        halved_sd = _run(8, 0.0, variance=0.25)  # sd halved: upper-only, silent
        assert monitor(chart, [halved_sd]) == ()


class TestFrozenLimits:
    def test_monitoring_drift_never_moves_limits(self) -> None:
        chart = _chart()
        before = chart.to_dict()
        drift = [_run(8 + i, 0.1 * (i + 1)) for i in range(20)]
        monitor(chart, drift)
        assert chart.to_dict() == before

    def test_chart_is_frozen(self) -> None:
        chart = _chart()
        with pytest.raises(FrozenInstanceError):
            chart.suite = "other"  # type: ignore[misc]

    def test_limits_derived_from_baseline_window(self) -> None:
        chart = _chart()
        assert chart.center == pytest.approx(0.0)
        assert chart.sigma_run == pytest.approx(math.sqrt(2.0 / 7.0))
        assert chart.pooled_variance == pytest.approx(1.0)
        lower, upper = chart.mean_limits
        # alpha=1% two-sided: z=2.5758.
        assert upper == pytest.approx(2.5758 * chart.sigma_run, rel=1e-4)
        assert lower == pytest.approx(-upper)

    def test_three_sigma_variant_is_declared_and_wider(self) -> None:
        chart = _chart(ShewhartPolicy(limit_mode="three-sigma"))
        lower, upper = chart.mean_limits
        assert upper == pytest.approx(3.0 * chart.sigma_run)
        assert lower == pytest.approx(-3.0 * chart.sigma_run)
        budget = chart.false_alarm_budget
        assert budget.mean_limit == pytest.approx(0.0027, abs=1e-4)

    def test_false_alarm_budget_is_stated(self) -> None:
        budget = _chart().false_alarm_budget
        assert budget.mean_limit == pytest.approx(0.01)
        assert budget.variance_ucl == pytest.approx(0.01)
        assert budget.run_rule == pytest.approx(2.0 * 0.5**7)
        assert budget.union_bound == pytest.approx(
            budget.mean_limit + budget.variance_ucl + budget.run_rule
        )

    def test_baseline_too_small_refused(self) -> None:
        with pytest.raises(ValueError, match="guess, not a baseline"):
            freeze_chart("s", [_run(i, float(i % 2)) for i in range(4)])

    def test_zero_spread_baseline_refused(self) -> None:
        with pytest.raises(ValueError, match="zero spread"):
            freeze_chart("s", [_run(i, 0.5) for i in range(8)])

    def test_duplicate_baseline_index_refused(self) -> None:
        baseline = [_run(i, -0.5 if i % 2 == 0 else 0.5) for i in range(8)]
        baseline.append(_run(7, 0.5))
        with pytest.raises(ValueError, match="unique"):
            freeze_chart("s", baseline)


class TestRebaseline:
    def test_rebaseline_requires_declared_event(self) -> None:
        chart = _chart()
        new_window = [_run(20 + i, 1.5 if i % 2 == 0 else 2.5) for i in range(8)]
        with pytest.raises(TypeError, match="never silently refit"):
            rebaseline(chart, new_window, "the stream moved")  # type: ignore[arg-type]
        with pytest.raises(ValueError, match="declared event"):
            RebaselineEvent(kind="stream-moved", reference="x")  # type: ignore[arg-type]
        with pytest.raises(ValueError, match="reference"):
            RebaselineEvent(kind="judge-change", reference="")

    def test_declared_rebaseline_moves_limits_old_chart_untouched(self) -> None:
        chart = _chart()
        new_window = [_run(20 + i, 1.5 if i % 2 == 0 else 2.5) for i in range(8)]
        moved = rebaseline(
            chart,
            new_window,
            RebaselineEvent(kind="judge-change", reference="judge v2 rollout"),
        )
        assert moved.center == pytest.approx(2.0)
        assert chart.center == pytest.approx(0.0)
        assert moved.suite == chart.suite


class TestMonitorRules:
    def test_mean_limit_fires_both_sides(self) -> None:
        chart = _chart()
        _, upper = chart.mean_limits
        signals = monitor(chart, [_run(8, upper + 0.01), _run(9, -upper - 0.01)])
        assert [s.rule for s in signals] == ["mean-limit", "mean-limit"]
        assert [s.run_index for s in signals] == [8, 9]

    def test_six_in_a_row_is_not_a_run(self) -> None:
        chart = _chart()
        stream = [_run(8 + i, 0.1) for i in range(6)]
        assert monitor(chart, stream) == ()

    def test_centerline_point_breaks_run(self) -> None:
        chart = _chart()
        stream = [_run(8 + i, 0.1) for i in range(6)]
        stream.append(_run(14, chart.center))
        stream.extend(_run(15 + i, 0.1) for i in range(6))
        assert monitor(chart, stream) == ()

    def test_index_gap_breaks_run(self) -> None:
        chart = _chart()
        stream = [_run(8 + i, 0.1) for i in range(6)]
        stream.extend(_run(20 + i, 0.1) for i in range(6))
        assert monitor(chart, stream) == ()

    def test_long_run_signals_once_at_completion(self) -> None:
        chart = _chart()
        stream = [_run(8 + i, -0.1) for i in range(12)]
        signals = monitor(chart, stream)
        assert [s.rule for s in signals] == ["run-rule"]
        assert signals[0].run_index == 14
        assert "below" in signals[0].detail

    def test_baseline_runs_are_not_evidence(self) -> None:
        chart = _chart()
        with pytest.raises(ValueError, match="baseline window"):
            monitor(chart, [_run(7, 0.1)])

    def test_duplicate_run_index_refused(self) -> None:
        chart = _chart()
        with pytest.raises(ValueError, match="duplicate"):
            monitor(chart, [_run(8, 0.1), _run(8, -0.1)])

    def test_out_of_order_stream_sorted_by_run_index(self) -> None:
        chart = _chart()
        stream = [_run(8 + i, 0.1) for i in reversed(range(7))]
        signals = monitor(chart, stream)
        assert [s.rule for s in signals] == ["run-rule"]
        assert signals[0].run_index == 14

    def test_near_zero_variance_never_fires(self) -> None:
        chart = _chart()
        assert monitor(chart, [_run(8, 0.0, variance=0.0)]) == ()

    def test_signal_record_refuses_forgery(self) -> None:
        with pytest.raises(ValueError, match="suite-drift"):
            SuiteDriftSignal(
                suite="s",
                rule="run-rule",
                run_index=1,
                observed=7.0,
                threshold=7.0,
                detail="x",
                kind="all-clear",  # type: ignore[arg-type]
            )


class TestChiSquare:
    @pytest.mark.parametrize(
        ("p", "df", "expected"),
        [
            (0.99, 4, 13.2767),  # the issue's c=13.28 at alpha=1%
            (0.95, 1, 3.8415),
            (0.99, 1, 6.6349),
            (0.95, 10, 18.3070),
            (0.99, 10, 23.2093),
            (0.05, 5, 1.1455),
            (0.50, 2, 1.3863),
        ],
    )
    def test_quantile_matches_tables(self, p: float, df: int, expected: float) -> None:
        assert chi_square_quantile(p, df) == pytest.approx(expected, rel=1e-4)
        assert chi_square_cdf(expected, df) == pytest.approx(p, abs=1e-4)

    def test_quantile_domain_refused(self) -> None:
        with pytest.raises(ValueError):
            chi_square_quantile(1.0, 4)
        with pytest.raises(ValueError):
            chi_square_quantile(0.99, 0)


class TestHistoryLoader:
    def _history(self, drift: bool) -> str:
        baseline = [
            {
                "run": i,
                "scores": [
                    (-0.5 if i % 2 == 0 else 0.5) - SQRT2,
                    -0.5 if i % 2 == 0 else 0.5,
                    -0.5 if i % 2 == 0 else 0.5,
                    -0.5 if i % 2 == 0 else 0.5,
                    (-0.5 if i % 2 == 0 else 0.5) + SQRT2,
                ],
            }
            for i in range(8)
        ]
        sigma = math.sqrt(2.0 / 7.0)
        if drift:
            runs = [
                {"run": 8 + i, "mean": 0.25 * (i + 1) * sigma,
                 "variance": 1.0, "subgroup_size": 5}
                for i in range(8)
            ]
        else:
            runs = [
                {"run": 8 + i, "mean": 0.25 if i % 2 == 0 else -0.25,
                 "variance": 1.0, "subgroup_size": 5}
                for i in range(40)
            ]
        return json.dumps({"suite": "gate-suite", "baseline": baseline, "runs": runs})

    def test_drift_injected_history_signals_with_rule_and_index(self) -> None:
        chart, runs = history_from_json(self._history(drift=True))
        signals = monitor(chart, runs)
        assert [(s.kind, s.rule, s.run_index) for s in signals] == [
            ("suite-drift", "run-rule", 14)
        ]

    def test_in_control_history_silent_at_declared_budget(self) -> None:
        chart, runs = history_from_json(self._history(drift=False))
        assert chart.false_alarm_budget.union_bound < 0.04
        assert monitor(chart, runs) == ()

    def test_loader_fails_closed(self) -> None:
        good = json.loads(self._history(drift=False))
        for mutated in (
            {**good, "surprise": 1},
            {k: v for k, v in good.items() if k != "runs"},
            {**good, "policy": {"alpha": "1%"}},
            {**good, "policy": {"limit_mode": "eyeball"}},
            {**good, "baseline": good["baseline"][:3]},
        ):
            with pytest.raises((ValueError, TypeError)):
                history_from_json(json.dumps(mutated))

    def test_run_entry_one_source_of_truth(self) -> None:
        doc = json.loads(self._history(drift=False))
        doc["runs"] = [
            {"run": 8, "scores": [0.0, 1.0], "mean": 99.0,
             "variance": 1.0, "subgroup_size": 2}
        ]
        with pytest.raises(ValueError, match="one source of truth"):
            history_from_json(json.dumps(doc))

    def test_scores_derive_mean_and_variance(self) -> None:
        obs = RunObservation.from_scores(0, [1.0, 2.0, 3.0, 4.0, 5.0])
        assert obs.mean == pytest.approx(3.0)
        assert obs.variance == pytest.approx(2.5)
        assert obs.degrees_of_freedom == 4
