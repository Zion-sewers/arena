"""Shewhart monitoring for suite score streams (arena#103).

Suite scores compared run over run by delta eyeballing miss slow drift:
a judge change, infra change, or data drift that moves scores 0.25 sigma
per run never crosses anyone's alarm threshold, yet accumulates into a
different benchmark while every individual run looks stable. Shewhart
quality control (Kreyszig, Advanced Engineering Mathematics, sec. 25.5)
is the established mechanism for exactly this shape: plot subgroup
statistics against a centerline and control limits, and treat PATTERN
as a signal, not only excursion.

Contract (from the issue, executable form):

* Each gate-driving suite keeps a chart over its run stream: a mean
  chart whose center and limits are frozen from a declared in-control
  window (alpha = 1% by default, or a declared 3-sigma variant), plus
  an upper-only variance chart. The variance chart is deliberately
  asymmetric: spread increase is the failure direction that matters,
  so there is no lower variance limit and a halved spread never fires.
* The run rule is wired: 7 or more consecutive run means on one side
  of the centerline raise a ``suite-drift`` signal naming the rule,
  even with zero limit violations.
* Limits are recomputed only on a declared re-baseline event (suite
  version bump, judge change), never silently refit to the drifting
  stream. A chart that chases its own drift detects nothing, so the
  chart is a frozen record whose center, sigma, and limits are
  DERIVED from its declared baseline window on every read. There is
  no update method and no stored limit to edit: the only way to new
  limits is :func:`rebaseline` with a typed event, which returns a
  new chart and leaves the old one untouched.

False-alarm budget: the mean chart spends alpha per run (two-sided),
the variance chart spends alpha per run (upper tail, chi-square), and
the run rule spends 2 * (1/2) ** run_length per completed window of
consecutive runs under the in-control sign model. The budget is a
derived record (:class:`FalseAlarmBudget`), stated next to the chart,
so "no signal" always means "no signal at this declared budget".

Everything is stdlib-only and deterministic. The chi-square quantile
is computed from the regularized incomplete gamma function (series /
continued fraction, bisection inversion), pinned in tests against
tabulated values (df=4, alpha=1% gives c=13.28, the issue's number).
"""

from __future__ import annotations

import json
import math
from collections.abc import Sequence
from dataclasses import dataclass, field
from statistics import NormalDist
from typing import Literal

#: How the mean-chart limits are set: from the declared alpha, or the
#: customary 3-sigma variant (alpha = 0.27% two-sided).
LimitMode = Literal["alpha", "three-sigma"]

#: The closed set of rules that can raise a suite-drift signal.
DriftRule = Literal["mean-limit", "run-rule", "variance-ucl"]

#: The closed set of declared events that may re-baseline a chart.
RebaselineKind = Literal["suite-version-bump", "judge-change"]


def _check_finite(name: str, value: float) -> None:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise TypeError(f"{name} must be a number, got {value!r}")
    if not math.isfinite(value):
        raise ValueError(f"{name} must be finite, got {value!r}")


def _check_int(name: str, value: int, minimum: int) -> None:
    if isinstance(value, bool) or not isinstance(value, int):
        raise TypeError(f"{name} must be an int, got {value!r}")
    if value < minimum:
        raise ValueError(f"{name} must be >= {minimum}, got {value}")


# ---------------------------------------------------------------------------
# Chi-square quantile (stdlib only)
# ---------------------------------------------------------------------------


def _regularized_gamma_p(a: float, x: float) -> float:
    """Regularized lower incomplete gamma P(a, x), Numerical Recipes form."""
    if x < 0.0 or a <= 0.0:
        raise ValueError(f"gamma P needs a > 0 and x >= 0, got a={a}, x={x}")
    if x == 0.0:
        return 0.0
    log_factor = -x + a * math.log(x) - math.lgamma(a)
    if x < a + 1.0:
        # Series representation.
        term = 1.0 / a
        total = term
        n = 1
        while n < 10000:
            term *= x / (a + n)
            total += term
            if abs(term) < abs(total) * 1e-15:
                break
            n += 1
        return total * math.exp(log_factor)
    # Continued fraction for Q(a, x); P = 1 - Q.
    tiny = 1e-300
    b = x + 1.0 - a
    c = 1.0 / tiny
    d = 1.0 / b
    h = d
    for i in range(1, 10000):
        an = -i * (i - a)
        b += 2.0
        d = an * d + b
        if abs(d) < tiny:
            d = tiny
        c = b + an / c
        if abs(c) < tiny:
            c = tiny
        d = 1.0 / d
        delta = d * c
        h *= delta
        if abs(delta - 1.0) < 1e-15:
            break
    return 1.0 - math.exp(log_factor) * h


def chi_square_cdf(value: float, df: int) -> float:
    """P(X <= value) for X chi-square with ``df`` degrees of freedom."""
    _check_int("df", df, 1)
    _check_finite("value", value)
    if value < 0.0:
        raise ValueError(f"chi-square value must be >= 0, got {value}")
    return _regularized_gamma_p(df / 2.0, value / 2.0)


def chi_square_quantile(p: float, df: int) -> float:
    """The value c with P(X <= c) = p for X chi-square(df), by bisection.

    Pinned against tabulated values in the tests: df=4, p=0.99 gives
    13.2767 (the c=13.28 of Kreyszig sec. 25.5 at alpha=1%).
    """
    _check_int("df", df, 1)
    _check_finite("p", p)
    if not 0.0 < p < 1.0:
        raise ValueError(f"p must be in (0, 1), got {p}")
    lo = 0.0
    hi = max(float(df), 1.0)
    while chi_square_cdf(hi, df) < p:
        hi *= 2.0
        if hi > 1e12:  # pragma: no cover - p < 1 always brackets first
            raise ValueError(f"cannot bracket chi-square quantile p={p}, df={df}")
    for _ in range(200):
        mid = (lo + hi) / 2.0
        if chi_square_cdf(mid, df) < p:
            lo = mid
        else:
            hi = mid
        if hi - lo <= 1e-12 * max(1.0, hi):
            break
    return (lo + hi) / 2.0


# ---------------------------------------------------------------------------
# Records
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class ShewhartPolicy:
    """Declared chart policy: the false-alarm budget is chosen, not found.

    ``alpha`` is the per-run false-alarm probability spent by each
    limit chart. ``limit_mode`` selects alpha-derived mean limits or
    the declared 3-sigma variant. ``run_length`` is the run-rule
    length (conventionally 7). ``min_baseline_runs`` is the smallest
    in-control window a chart may be frozen from: limits estimated
    from fewer runs are not a baseline, they are a guess.
    """

    alpha: float = 0.01
    limit_mode: LimitMode = "alpha"
    run_length: int = 7
    min_baseline_runs: int = 5

    def __post_init__(self) -> None:
        _check_finite("alpha", self.alpha)
        if not 0.0 < self.alpha < 0.5:
            raise ValueError(f"alpha must be in (0, 0.5), got {self.alpha}")
        if self.limit_mode not in ("alpha", "three-sigma"):
            raise ValueError(f"unknown limit_mode {self.limit_mode!r}")
        _check_int("run_length", self.run_length, 2)
        _check_int("min_baseline_runs", self.min_baseline_runs, 2)

    def to_dict(self) -> dict[str, object]:
        """JSON-serializable form of the policy."""
        return {
            "alpha": self.alpha,
            "limit_mode": self.limit_mode,
            "run_length": self.run_length,
            "min_baseline_runs": self.min_baseline_runs,
        }


def default_shewhart_policy() -> ShewhartPolicy:
    """A ShewhartPolicy built from the defaults (alpha=1%, run rule 7)."""
    return ShewhartPolicy()


@dataclass(frozen=True)
class RunObservation:
    """One suite run as a subgroup: its mean, variance, and size.

    ``variance`` is the within-run sample variance of the run's scores
    (denominator n-1), so the variance chart's degrees of freedom are
    ``subgroup_size - 1``. Build from raw scores with
    :meth:`from_scores` so mean and variance cannot disagree with the
    scores they claim to summarize.
    """

    run_index: int
    mean: float
    variance: float
    subgroup_size: int

    def __post_init__(self) -> None:
        _check_int("run_index", self.run_index, 0)
        _check_finite("mean", self.mean)
        _check_finite("variance", self.variance)
        if self.variance < 0.0:
            raise ValueError(f"variance must be >= 0, got {self.variance}")
        _check_int("subgroup_size", self.subgroup_size, 2)

    @classmethod
    def from_scores(cls, run_index: int, scores: Sequence[float]) -> RunObservation:
        """Derive the observation from a run's raw scores."""
        values = [float(s) for s in scores]
        for s in values:
            _check_finite("score", s)
        if len(values) < 2:
            raise ValueError(
                f"run {run_index} needs at least 2 scores for a variance, "
                f"got {len(values)}"
            )
        mean = sum(values) / len(values)
        variance = sum((s - mean) ** 2 for s in values) / (len(values) - 1)
        return cls(
            run_index=run_index,
            mean=mean,
            variance=variance,
            subgroup_size=len(values),
        )

    @property
    def degrees_of_freedom(self) -> int:
        """Degrees of freedom of the within-run variance."""
        return self.subgroup_size - 1

    def to_dict(self) -> dict[str, object]:
        """JSON-serializable form of the observation."""
        return {
            "run_index": self.run_index,
            "mean": self.mean,
            "variance": self.variance,
            "subgroup_size": self.subgroup_size,
        }


@dataclass(frozen=True)
class FalseAlarmBudget:
    """The declared per-run false-alarm spend of a chart, by rule.

    ``run_rule`` is the probability that a completed window of
    ``run_length`` consecutive in-control runs all land on one side of
    the centerline under the sign model, 2 * (1/2) ** run_length.
    ``union_bound`` sums the three spends: an upper bound on the
    probability that an in-control run raises any signal, with no
    independence assumption between rules.
    """

    mean_limit: float
    variance_ucl: float
    run_rule: float

    @property
    def union_bound(self) -> float:
        """Upper bound on P(any signal) for an in-control run."""
        return self.mean_limit + self.variance_ucl + self.run_rule

    def to_dict(self) -> dict[str, object]:
        """JSON-serializable form of the budget."""
        return {
            "mean_limit": self.mean_limit,
            "variance_ucl": self.variance_ucl,
            "run_rule": self.run_rule,
            "union_bound": self.union_bound,
        }


@dataclass(frozen=True)
class SuiteDriftSignal:
    """A ``suite-drift`` signal: which rule fired, at which run.

    The signal names its rule and the run index where the rule
    completed, plus the observed statistic and the threshold it
    crossed, so a reader never has to guess whether this was an
    excursion, a pattern, or a spread increase.
    """

    suite: str
    rule: DriftRule
    run_index: int
    observed: float
    threshold: float
    detail: str
    kind: Literal["suite-drift"] = "suite-drift"

    def __post_init__(self) -> None:
        if not self.suite:
            raise ValueError("signal suite must be non-empty")
        if self.kind != "suite-drift":
            raise ValueError(f"signal kind must be 'suite-drift', got {self.kind!r}")
        if self.rule not in ("mean-limit", "run-rule", "variance-ucl"):
            raise ValueError(f"unknown drift rule {self.rule!r}")
        _check_int("run_index", self.run_index, 0)
        _check_finite("observed", self.observed)
        _check_finite("threshold", self.threshold)
        if not self.detail:
            raise ValueError("signal detail must name what fired")

    def to_dict(self) -> dict[str, object]:
        """JSON-serializable form of the signal."""
        return {
            "kind": self.kind,
            "suite": self.suite,
            "rule": self.rule,
            "run_index": self.run_index,
            "observed": self.observed,
            "threshold": self.threshold,
            "detail": self.detail,
        }


@dataclass(frozen=True)
class RebaselineEvent:
    """A declared event that may re-baseline a chart.

    Only a suite version bump or a judge change qualifies, and the
    event must carry a reference (version, change record) so the new
    baseline is auditable. There is no event kind for "the stream
    moved", because that is the drift the chart exists to catch.
    """

    kind: RebaselineKind
    reference: str

    def __post_init__(self) -> None:
        if self.kind not in ("suite-version-bump", "judge-change"):
            raise ValueError(
                f"re-baseline kind must be a declared event, got {self.kind!r}"
            )
        if not self.reference:
            raise ValueError("re-baseline event needs a reference")


@dataclass(frozen=True)
class ShewhartChart:
    """A suite's frozen Shewhart chart.

    The chart stores only its suite, its declared in-control baseline
    window, and its policy. Center, sigma, and limits are derived
    from the baseline on every read, so a hand-built chart cannot
    carry limits that disagree with its window, and monitoring a
    drifting stream cannot move them. New limits require
    :func:`rebaseline` with a declared event.
    """

    suite: str
    baseline: tuple[RunObservation, ...]
    policy: ShewhartPolicy = field(default_factory=default_shewhart_policy)

    def __post_init__(self) -> None:
        if not self.suite:
            raise ValueError("chart suite must be non-empty")
        if not isinstance(self.policy, ShewhartPolicy):
            raise TypeError(f"chart policy must be a ShewhartPolicy, got {self.policy!r}")
        if len(self.baseline) < self.policy.min_baseline_runs:
            raise ValueError(
                f"baseline window holds {len(self.baseline)} runs, policy needs "
                f"{self.policy.min_baseline_runs}: limits from fewer runs are "
                "a guess, not a baseline"
            )
        indices = [obs.run_index for obs in self.baseline]
        if len(set(indices)) != len(indices):
            raise ValueError(f"baseline run indices must be unique, got {indices}")
        if self.sigma_run <= 0.0:
            raise ValueError(
                "baseline run means have zero spread: a centerline with no "
                "sigma has no limits"
            )
        if self.pooled_variance <= 0.0:
            raise ValueError(
                "baseline within-run variance is zero: a variance chart "
                "needs a positive in-control spread"
            )

    @property
    def baseline_run_indices(self) -> tuple[int, ...]:
        """Run indices of the declared in-control window, in order."""
        return tuple(sorted(obs.run_index for obs in self.baseline))

    @property
    def center(self) -> float:
        """Centerline: the mean of the baseline run means."""
        return sum(obs.mean for obs in self.baseline) / len(self.baseline)

    @property
    def sigma_run(self) -> float:
        """Between-run sigma: sample sd of the baseline run means."""
        center = self.center
        return math.sqrt(
            sum((obs.mean - center) ** 2 for obs in self.baseline)
            / (len(self.baseline) - 1)
        )

    @property
    def pooled_variance(self) -> float:
        """Pooled within-run variance over the baseline window."""
        total_df = sum(obs.degrees_of_freedom for obs in self.baseline)
        return (
            sum(obs.degrees_of_freedom * obs.variance for obs in self.baseline)
            / total_df
        )

    @property
    def limit_half_width(self) -> float:
        """Distance from centerline to each mean-chart limit."""
        if self.policy.limit_mode == "three-sigma":
            return 3.0 * self.sigma_run
        z = NormalDist().inv_cdf(1.0 - self.policy.alpha / 2.0)
        return z * self.sigma_run

    @property
    def mean_limits(self) -> tuple[float, float]:
        """(lower, upper) mean-chart control limits, frozen by derivation."""
        half = self.limit_half_width
        return (self.center - half, self.center + half)

    def variance_ucl(self, degrees_of_freedom: int) -> float:
        """Upper-only variance limit for a run with the given df.

        UCL = pooled_variance * chi2_{1-alpha}(df) / df. There is no
        lower limit by design: spread decrease is not the failure
        direction, so a halved spread correctly never fires.
        """
        _check_int("degrees_of_freedom", degrees_of_freedom, 1)
        critical = chi_square_quantile(1.0 - self.policy.alpha, degrees_of_freedom)
        return self.pooled_variance * critical / degrees_of_freedom

    @property
    def false_alarm_budget(self) -> FalseAlarmBudget:
        """The declared per-run false-alarm spend, derived from policy."""
        if self.policy.limit_mode == "three-sigma":
            mean_alpha = 2.0 * (1.0 - NormalDist().cdf(3.0))
        else:
            mean_alpha = self.policy.alpha
        return FalseAlarmBudget(
            mean_limit=mean_alpha,
            variance_ucl=self.policy.alpha,
            run_rule=2.0 * (0.5**self.policy.run_length),
        )

    def to_dict(self) -> dict[str, object]:
        """JSON-serializable form of the chart and its derived limits."""
        lower, upper = self.mean_limits
        return {
            "suite": self.suite,
            "baseline_run_indices": list(self.baseline_run_indices),
            "center": self.center,
            "sigma_run": self.sigma_run,
            "pooled_variance": self.pooled_variance,
            "mean_limits": [lower, upper],
            "policy": self.policy.to_dict(),
            "false_alarm_budget": self.false_alarm_budget.to_dict(),
        }


def freeze_chart(
    suite: str,
    baseline: Sequence[RunObservation],
    policy: ShewhartPolicy | None = None,
) -> ShewhartChart:
    """Freeze a chart from a declared in-control window."""
    return ShewhartChart(
        suite=suite,
        baseline=tuple(baseline),
        policy=policy or default_shewhart_policy(),
    )


def rebaseline(
    chart: ShewhartChart,
    new_baseline: Sequence[RunObservation],
    event: RebaselineEvent,
) -> ShewhartChart:
    """Recompute limits from a new window, on a declared event only.

    The event argument is required and typed: there is no call shape
    that refits limits to a drifting stream without naming a suite
    version bump or a judge change and its reference. The old chart
    is returned nowhere and mutated never; it stays frozen for audit.
    """
    if not isinstance(event, RebaselineEvent):
        raise TypeError(
            f"re-baseline needs a declared RebaselineEvent, got {event!r}: "
            "limits are never silently refit"
        )
    return ShewhartChart(suite=chart.suite, baseline=tuple(new_baseline), policy=chart.policy)


def monitor(
    chart: ShewhartChart, observations: Sequence[RunObservation]
) -> tuple[SuiteDriftSignal, ...]:
    """Monitor a run stream against the frozen chart.

    Observations must postdate the baseline window: a run inside the
    declared in-control window is baseline, not evidence, and feeding
    it back would let the stream grade itself. Duplicate run indices
    are refused. The run rule counts consecutive run indices on one
    side of the centerline; a point exactly on the centerline or a
    gap in run indices breaks the run. Each maximal run signals once,
    at the run where it reaches the declared length.
    """
    baseline_max = max(chart.baseline_run_indices)
    ordered = sorted(observations, key=lambda obs: obs.run_index)
    seen: set[int] = set()
    for obs in ordered:
        if obs.run_index in seen:
            raise ValueError(f"duplicate run index {obs.run_index} in monitored stream")
        seen.add(obs.run_index)
        if obs.run_index <= baseline_max:
            raise ValueError(
                f"run {obs.run_index} is inside the baseline window "
                f"(last baseline run {baseline_max}): baseline runs are "
                "not monitored evidence"
            )
    lower, upper = chart.mean_limits
    center = chart.center
    signals: list[SuiteDriftSignal] = []
    run_side = 0
    run_count = 0
    previous_index: int | None = None
    for obs in ordered:
        if obs.mean < lower or obs.mean > upper:
            threshold = lower if obs.mean < lower else upper
            signals.append(
                SuiteDriftSignal(
                    suite=chart.suite,
                    rule="mean-limit",
                    run_index=obs.run_index,
                    observed=obs.mean,
                    threshold=threshold,
                    detail=(
                        f"run mean {obs.mean:.4g} outside frozen mean limits "
                        f"[{lower:.4g}, {upper:.4g}]"
                    ),
                )
            )
        ucl = chart.variance_ucl(obs.degrees_of_freedom)
        if obs.variance > ucl:
            signals.append(
                SuiteDriftSignal(
                    suite=chart.suite,
                    rule="variance-ucl",
                    run_index=obs.run_index,
                    observed=obs.variance,
                    threshold=ucl,
                    detail=(
                        f"within-run variance {obs.variance:.4g} exceeds "
                        f"upper-only variance UCL {ucl:.4g} "
                        f"(df={obs.degrees_of_freedom}, alpha={chart.policy.alpha})"
                    ),
                )
            )
        side = 0
        if obs.mean > center:
            side = 1
        elif obs.mean < center:
            side = -1
        consecutive = previous_index is not None and obs.run_index == previous_index + 1
        if side == 0 or not consecutive or side != run_side:
            run_side = side
            run_count = 1 if side != 0 else 0
        else:
            run_count += 1
        previous_index = obs.run_index
        if run_count == chart.policy.run_length:
            side_word = "above" if run_side > 0 else "below"
            signals.append(
                SuiteDriftSignal(
                    suite=chart.suite,
                    rule="run-rule",
                    run_index=obs.run_index,
                    observed=float(run_count),
                    threshold=float(chart.policy.run_length),
                    detail=(
                        f"{run_count} consecutive run means {side_word} the "
                        f"centerline {center:.4g} (run rule, length "
                        f"{chart.policy.run_length})"
                    ),
                )
            )
    return tuple(signals)


# ---------------------------------------------------------------------------
# JSON history loader (fail closed)
# ---------------------------------------------------------------------------


def _observation_from_entry(entry: object) -> RunObservation:
    if not isinstance(entry, dict):
        raise TypeError(f"run entry must be a mapping, got {entry!r}")
    unknown = set(entry) - {"run", "scores", "mean", "variance", "subgroup_size"}
    if unknown:
        raise ValueError(f"run entry has unknown keys: {sorted(unknown)}")
    if "run" not in entry:
        raise ValueError("run entry missing required field 'run'")
    run_index = entry["run"]
    if isinstance(run_index, bool) or not isinstance(run_index, int):
        raise TypeError(f"run must be an int, got {run_index!r}")
    if "scores" in entry:
        if {"mean", "variance", "subgroup_size"} & set(entry):
            raise ValueError(
                "run entry carries both scores and summary statistics: "
                "one source of truth per run"
            )
        scores = entry["scores"]
        if not isinstance(scores, list):
            raise TypeError(f"scores must be a list, got {scores!r}")
        for score in scores:
            if isinstance(score, bool) or not isinstance(score, (int, float)):
                raise TypeError(f"score must be a number, got {score!r}")
        return RunObservation.from_scores(run_index, [float(s) for s in scores])
    for key in ("mean", "variance", "subgroup_size"):
        if key not in entry:
            raise ValueError(f"run entry missing required field {key!r}")
    mean, variance, size = entry["mean"], entry["variance"], entry["subgroup_size"]
    if isinstance(mean, bool) or not isinstance(mean, (int, float)):
        raise TypeError(f"mean must be a number, got {mean!r}")
    if isinstance(variance, bool) or not isinstance(variance, (int, float)):
        raise TypeError(f"variance must be a number, got {variance!r}")
    if isinstance(size, bool) or not isinstance(size, int):
        raise TypeError(f"subgroup_size must be an int, got {size!r}")
    return RunObservation(
        run_index=run_index,
        mean=float(mean),
        variance=float(variance),
        subgroup_size=size,
    )


def history_from_json(
    text: str,
) -> tuple[ShewhartChart, tuple[RunObservation, ...]]:
    """Load a suite history: declared baseline window plus monitored runs.

    Shape: ``{"suite": str, "policy": {...} (optional), "baseline":
    [run entries], "runs": [run entries]}`` where a run entry carries
    either raw ``scores`` or ``mean``/``variance``/``subgroup_size``.
    The loader fails closed: unknown keys, missing fields, wrong
    types, and a baseline too small for the policy all raise, so a
    typo cannot silently become a chart with different limits.
    """
    try:
        data = json.loads(text)
    except json.JSONDecodeError as e:
        raise ValueError(f"invalid JSON: {e}") from e
    if not isinstance(data, dict):
        raise TypeError("suite history JSON must be a mapping")
    unknown = set(data) - {"suite", "policy", "baseline", "runs"}
    if unknown:
        raise ValueError(f"unknown keys: {sorted(unknown)}")
    suite = data.get("suite")
    if not isinstance(suite, str) or not suite:
        raise TypeError(f"suite must be a non-empty string, got {suite!r}")
    policy = default_shewhart_policy()
    raw_policy = data.get("policy")
    if raw_policy is not None:
        if not isinstance(raw_policy, dict):
            raise TypeError(f"policy must be a mapping, got {raw_policy!r}")
        unknown_policy = set(raw_policy) - {
            "alpha",
            "limit_mode",
            "run_length",
            "min_baseline_runs",
        }
        if unknown_policy:
            raise ValueError(f"policy has unknown keys: {sorted(unknown_policy)}")
        alpha = raw_policy.get("alpha", policy.alpha)
        if isinstance(alpha, bool) or not isinstance(alpha, (int, float)):
            raise TypeError(f"policy alpha must be a number, got {alpha!r}")
        limit_mode = raw_policy.get("limit_mode", policy.limit_mode)
        if limit_mode not in ("alpha", "three-sigma"):
            raise ValueError(f"unknown limit_mode {limit_mode!r}")
        run_length = raw_policy.get("run_length", policy.run_length)
        min_baseline = raw_policy.get("min_baseline_runs", policy.min_baseline_runs)
        if isinstance(run_length, bool) or not isinstance(run_length, int):
            raise TypeError(f"policy run_length must be an int, got {run_length!r}")
        if isinstance(min_baseline, bool) or not isinstance(min_baseline, int):
            raise TypeError(
                f"policy min_baseline_runs must be an int, got {min_baseline!r}"
            )
        policy = ShewhartPolicy(
            alpha=float(alpha),
            limit_mode=limit_mode,
            run_length=run_length,
            min_baseline_runs=min_baseline,
        )
    for key in ("baseline", "runs"):
        if key not in data:
            raise ValueError(f"missing required field {key!r}")
        if not isinstance(data[key], list):
            raise TypeError(f"{key} must be a list, got {data[key]!r}")
    baseline = tuple(_observation_from_entry(entry) for entry in data["baseline"])
    runs = tuple(_observation_from_entry(entry) for entry in data["runs"])
    chart = freeze_chart(suite, baseline, policy)
    return chart, runs
