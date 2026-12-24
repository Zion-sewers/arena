# Shewhart monitoring for suite score streams

Slow drift is the bench's actual failure mode: a judge change, infra
change, or data drift moves suite scores 0.25 sigma per run, never near
an alarm threshold, and accumulates into a different benchmark while
every run looks stable. Delta eyeballing cannot see it. Shewhart
quality control can (Kreyszig, Advanced Engineering Mathematics,
sec. 25.5): the working signal is partly pattern, not excursion.

## Mechanism

`agenteval_bench.shewhart` freezes a chart per gate-driving suite from
a declared in-control window:

- **Mean chart.** Centerline is the mean of baseline run means; sigma
  is their between-run sample sd. Limits sit at alpha = 1% two-sided
  by default (z = 2.576), or at a declared 3-sigma variant.
- **Variance chart, upper only.** Each run's within-run sample variance
  is compared with `pooled_variance * chi2_{1-alpha}(df) / df`, df =
  subgroup size - 1. Spread increase is the failure direction; there
  is no lower limit, so a halved spread correctly never fires. At
  df = 4, alpha = 1%, the chi-square critical value is 13.28.
- **Run rule.** 7 or more consecutive run means on one side of the
  centerline raise a `suite-drift` signal naming the rule and the run
  index where the run completed, even with zero limit violations. A
  point exactly on the centerline or a gap in run indices breaks a
  run; each maximal run signals once.

Limits are derived from the baseline window on every read. The chart
stores no limit to edit and exposes no update path, so monitoring a
drifting stream cannot move them. Limits recompute only through
`rebaseline(chart, new_window, event)` with a declared event (suite
version bump or judge change, with a reference). There is no event
kind for "the stream moved": that is the drift the chart exists to
catch.

## False-alarm budget

"No signal" always means "no signal at this declared budget", stated
on the chart as `false_alarm_budget`: alpha per run for the mean
chart, alpha per run for the variance chart, and
`2 * (1/2) ** run_length` per completed run-rule window under the
in-control sign model. The union bound sums the three spends with no
independence assumption. At the defaults (alpha = 1%, run length 7)
the bound is about 0.036 per run.

## Use

```python
from agenteval_bench.shewhart import freeze_chart, monitor, RunObservation

chart = freeze_chart("gate-suite", baseline_runs)   # declared window
signals = monitor(chart, new_runs)                  # tuple[SuiteDriftSignal]
for signal in signals:
    print(signal.kind, signal.rule, signal.run_index, signal.detail)
```

A recorded history (baseline window plus monitored runs, raw scores or
summary statistics per run) loads fail-closed through
`history_from_json`; see `examples/shewhart-history.json`. Baseline
runs are not monitored evidence: feeding a run inside the declared
window back into `monitor` is refused, so the stream cannot grade
itself.

## Evidence

Adaptation of Kreyszig sec. 25.5. Executable pins:
`tests/test_kreyszig_mechanisms.py::TestShewhartRunRule` (drift
0.25..2.0 sigma trips the run rule with no limit violation, alternating
in-control stream silent over 40 points, doubled spread exceeds the
variance UCL while halved spread does not fire), plus frozen-limit,
re-baseline, chi-square table, and loader tests in the same file.
Demo: `python -m agenteval_bench.shewhart_demo`.
