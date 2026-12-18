"""Effective-reasoning-depth scaling: report the breakpoint (arena#61).

A single accuracy number is a projection artifact: it averages over
complexity and hides where a model collapses. This module sweeps one
declared complexity axis at a time (reasoning hops, constraint count,
chain length in steps, distractor count), records three curves per
level (final-answer accuracy, contradiction rate, step-validity),
fits a monotone (isotonic, non-increasing) validity curve, and
reports two numbers instead of one:

* depth breakpoint: the first complexity level whose fitted validity
  leaves the calibration band (below ``1 - alpha``). Levels below it
  are the measured operating envelope; at and above it, claims need
  verification. ``None`` means validity never left the band inside
  the swept range, which supports an envelope claim only up to the
  largest swept level, never beyond it.
* degradation slope: the least-squares slope of fitted validity per
  unit of complexity over the full swept range. The segment is the
  whole sweep for every report, so slopes are comparable across
  reports whose breakpoints differ. Signed: 0 means fitted validity
  is flat over the sweep, negative means it falls as complexity
  grows, including a gentle fall that never leaves the band.

Rules (executable form of the issue):
* a report needs at least three distinct complexity levels and a
  policy minimum of observations per level. A thin level is refused
  (``DepthScalingError``), never silently dropped: dropping the level
  where the model breaks is exactly how a flat number hides it.
* the non-swept axes must be constant across the sweep. A sweep
  whose off-axis difficulty varies per level is confounded (the
  breakpoint could be driven by distractors co-varying with hops),
  so it is refused, and the fixed off-axis vector travels in the
  report and the fingerprint. Baseline and candidate must share it.
* every report carries its identity: model, task family, axis, fixed
  off-axis vector, and policy. The gate refuses cross-family pairs.
  A serialized curve without identity is unattributable, so identity
  is a required input, not metadata.
* the regression gate reads breakpoint and slope, plus per-level
  contradiction and accuracy guards so those curves cannot collapse
  behind a holding validity curve. ``check_depth_regression``
  refuses a bare number or an accuracy-only mapping with
  ``SingleAccuracyError``: mean accuracy may be reported for
  dashboards, it is never a release gate. A candidate whose mean
  accuracy rises while its breakpoint moves earlier still fails
  (pinned by an adversarial test), and a candidate that dominates
  the baseline at every level passes even if its slope is steeper
  because it started higher (also pinned).
* baseline and candidate must sweep the same axis, the same levels,
  the same fixed off-axis vector, the same task family, and the same
  policy, or the gate refuses them as incomparable instead of
  comparing two different experiments.
* report construction validates its own invariants (levels sorted,
  fitted curve non-increasing, breakpoint consistent with the band,
  rates in range, fingerprint shaped like a sha256), so a hand-built
  report whose breakpoint contradicts its own curve cannot be
  constructed, let alone gated on.
* every report carries a sha256 fingerprint over identity, axis,
  fixed vector, policy, and the canonical observations, and
  ``verify_depth_report`` recomputes the whole report from the
  observations. Editing an observation or a reported number breaks
  verification. This is tamper-evidence, not forgery-proof: anyone
  who can recompute the hash can forge a consistent report.

Task generator: ``generate_chain_task`` builds a synthetic arithmetic
task with exact ground truth where every axis is a real manipulation.
``steps`` is the number of additions; ``hops`` is the dependency
depth (the longest chain of dependent steps), realized by arranging
steps into parallel branches off the start value plus one dependent
chain; ``constraints`` are upper bounds with slack on the deepest
named steps (a tight bound printed in the prompt would leak the
exact step value), checked by the scorer; ``distractors`` are
irrelevant facts with numbers that never enter the computation.
``score_chain_response`` re-checks a recorded response step by step:
step-validity is the fraction of declared steps settled with the
correct value, a contradiction is a step answered with two different
values, a constraint violation, a final answer disagreeing with the
response's own last step, or two different final answers (which also
means the answer is not settled and cannot score correct). The
scorer is deterministic; no judge model runs here. A calibrated
judge rubric (issue step 2) can supply step-validity through
``DepthObservation`` instead, but its calibration discipline belongs
to the judge modules, not this one.

Honesty boundary: the synthetic chain measures depth scaling on one
task family with exact ground truth. A breakpoint measured here is a
property of (model, task family, axis, fixed vector, policy), not a
universal reasoning-depth constant, and the report carries all of
them. The breakpoint is a point estimate over the policy minimum of
observations per level, with no uncertainty interval; the summary
prints alpha and the minimum n next to the envelope so the claim is
never quoted without its sample size. Curves are plain
JSON-serializable dicts so they can live in the immutable snapshots
of arena#38; this module does not write snapshots itself.
"""

from __future__ import annotations

import hashlib
import json
import math
import random
import re
from dataclasses import dataclass
from enum import Enum
from typing import Literal


class ComplexityAxis(str, Enum):
    """One measurable complexity axis a sweep can vary."""

    HOPS = "hops"
    CONSTRAINTS = "constraints"
    STEPS = "steps"
    DISTRACTORS = "distractors"


AXES: tuple[ComplexityAxis, ...] = (
    ComplexityAxis.HOPS,
    ComplexityAxis.CONSTRAINTS,
    ComplexityAxis.STEPS,
    ComplexityAxis.DISTRACTORS,
)


class DepthScalingError(ValueError):
    """Raised when a depth report or gate verdict cannot be formed."""


class SingleAccuracyError(DepthScalingError):
    """Raised when a single accuracy number is offered as a gate.

    Mean accuracy averages over complexity and hides the collapse
    the breakpoint exists to expose (arena#61).
    """


def _require_int(name: str, value: object, minimum: int) -> int:
    if isinstance(value, bool) or not isinstance(value, int):
        raise DepthScalingError(f"{name} must be an int, got {type(value).__name__}")
    if value < minimum:
        raise DepthScalingError(f"{name} must be >= {minimum}, got {value}")
    return value


def _require_rate(name: str, value: object) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise DepthScalingError(f"{name} must be a number, got {type(value).__name__}")
    rate = float(value)
    if not math.isfinite(rate) or not 0.0 <= rate <= 1.0:
        raise DepthScalingError(f"{name} must be finite and in [0, 1], got {rate}")
    return rate


def _require_nonnegative_finite(name: str, value: object) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise DepthScalingError(f"{name} must be a number")
    number = float(value)
    if not math.isfinite(number) or number < 0.0:
        raise DepthScalingError(f"{name} must be finite and >= 0, got {number}")
    return number


def _require_identity(name: str, value: object) -> str:
    if not isinstance(value, str) or not value.strip():
        raise DepthScalingError(f"{name} identity must be a non-empty string")
    return value.strip()


@dataclass(frozen=True)
class ComplexityAxes:
    """Declared measurable complexity of one reasoning task."""

    hops: int
    constraints: int
    steps: int
    distractors: int

    def __post_init__(self) -> None:
        _require_int("hops", self.hops, 1)
        _require_int("constraints", self.constraints, 0)
        _require_int("steps", self.steps, 1)
        _require_int("distractors", self.distractors, 0)
        if self.hops > self.steps:
            raise DepthScalingError(
                f"hops ({self.hops}) cannot exceed steps ({self.steps}): "
                "a hop is a dependent step, so this complexity vector "
                "cannot exist"
            )
        if self.constraints > self.steps:
            raise DepthScalingError(
                f"constraints ({self.constraints}) cannot exceed steps "
                f"({self.steps}): each constraint bounds a named step"
            )

    def level(self, axis: ComplexityAxis) -> int:
        return int(getattr(self, axis.value))

    def to_dict(self) -> dict[str, int]:
        return {
            "hops": self.hops,
            "constraints": self.constraints,
            "steps": self.steps,
            "distractors": self.distractors,
        }


@dataclass(frozen=True)
class DepthPolicy:
    """Band and sample-size discipline for one sweep.

    ``alpha`` is the calibration-band width: fitted validity must
    stay at or above ``1 - alpha`` to remain inside the envelope.
    Alpha above 0.5 would certify a coin-flip validity, so it is
    refused as a degenerate policy rather than honored. The
    contradiction and accuracy tolerances bound how far those curves
    may regress at any single level before the gate fails, so they
    cannot collapse behind a holding validity curve.
    """

    alpha: float = 0.1
    min_per_level: int = 5
    min_levels: int = 3
    slope_tolerance: float = 0.0
    contradiction_tolerance: float = 0.1
    mean_contradiction_tolerance: float = 0.1
    accuracy_tolerance: float = 0.1
    validity_tolerance: float = 0.1

    def __post_init__(self) -> None:
        if isinstance(self.alpha, bool) or not isinstance(self.alpha, (int, float)):
            raise DepthScalingError("alpha must be a number")
        if not math.isfinite(float(self.alpha)) or not 0.0 < float(self.alpha) <= 0.5:
            raise DepthScalingError(
                f"alpha must be finite and in (0, 0.5], got {self.alpha}: a wider "
                "band certifies validity no operator should trust"
            )
        _require_int("min_per_level", self.min_per_level, 1)
        _require_int("min_levels", self.min_levels, 3)
        _require_nonnegative_finite("slope_tolerance", self.slope_tolerance)
        _require_rate("contradiction_tolerance", self.contradiction_tolerance)
        _require_nonnegative_finite(
            "mean_contradiction_tolerance", self.mean_contradiction_tolerance
        )
        _require_rate("accuracy_tolerance", self.accuracy_tolerance)
        _require_rate("validity_tolerance", self.validity_tolerance)

    @property
    def validity_floor(self) -> float:
        return 1.0 - float(self.alpha)

    def to_dict(self) -> dict[str, float | int]:
        return {
            "alpha": float(self.alpha),
            "min_per_level": self.min_per_level,
            "min_levels": self.min_levels,
            "slope_tolerance": float(self.slope_tolerance),
            "contradiction_tolerance": float(self.contradiction_tolerance),
            "mean_contradiction_tolerance": float(
                self.mean_contradiction_tolerance
            ),
            "accuracy_tolerance": float(self.accuracy_tolerance),
            "validity_tolerance": float(self.validity_tolerance),
        }


@dataclass(frozen=True)
class DepthObservation:
    """One scored task at one declared complexity.

    ``step_validity`` is the fraction of declared steps that were
    valid, ``contradictions`` the count found by deterministic
    step-pair re-checks (or a calibrated judge supplying the same
    fields), ``correct`` the final-answer verdict.
    """

    axes: ComplexityAxes
    correct: bool
    contradictions: int
    step_validity: float

    def __post_init__(self) -> None:
        if not isinstance(self.correct, bool):
            raise DepthScalingError("correct must be a bool")
        _require_int("contradictions", self.contradictions, 0)
        _require_rate("step_validity", self.step_validity)

    def to_dict(self) -> dict[str, object]:
        return {
            "axes": self.axes.to_dict(),
            "correct": self.correct,
            "contradictions": self.contradictions,
            "step_validity": float(self.step_validity),
        }


@dataclass(frozen=True)
class LevelCurve:
    """The three measured curves at one complexity level."""

    level: int
    n: int
    accuracy: float
    contradiction_rate: float
    mean_contradictions: float
    validity: float
    fitted_validity: float

    def __post_init__(self) -> None:
        _require_int("level", self.level, 0)
        _require_int("n", self.n, 1)
        _require_rate("accuracy", self.accuracy)
        _require_rate("contradiction_rate", self.contradiction_rate)
        _require_nonnegative_finite("mean_contradictions", self.mean_contradictions)
        _require_rate("validity", self.validity)
        _require_rate("fitted_validity", self.fitted_validity)
        for name, rate in (
            ("accuracy", self.accuracy),
            ("contradiction_rate", self.contradiction_rate),
        ):
            if not math.isclose(rate * self.n, round(rate * self.n), abs_tol=1e-9):
                raise DepthScalingError(
                    f"{name} {rate} is not a count over n={self.n}"
                )
        if self.contradiction_rate == 0.0 and self.mean_contradictions != 0.0:
            raise DepthScalingError(
                "mean_contradictions must be 0 when contradiction_rate is 0"
            )
        total = self.mean_contradictions * self.n
        if not math.isclose(total, round(total), abs_tol=1e-9):
            raise DepthScalingError(
                "mean_contradictions is not a count over "
                f"n={self.n}"
            )
        if self.mean_contradictions < self.contradiction_rate - 1e-9:
            raise DepthScalingError(
                "mean_contradictions cannot be below contradiction_rate: "
                "every contradicting chain contributes at least one"
            )

    def to_dict(self) -> dict[str, float | int]:
        return {
            "level": self.level,
            "n": self.n,
            "accuracy": self.accuracy,
            "contradiction_rate": self.contradiction_rate,
            "mean_contradictions": self.mean_contradictions,
            "validity": self.validity,
            "fitted_validity": self.fitted_validity,
        }


@dataclass(frozen=True)
class DepthReport:
    """Breakpoint and slope for one axis sweep, with identity and curves."""

    model: str
    task_family: str
    axis: ComplexityAxis
    fixed_axes: tuple[tuple[str, int], ...]
    policy: DepthPolicy
    levels: tuple[LevelCurve, ...]
    breakpoint: int | None
    envelope_up_to: int | None
    degradation_slope: float
    mean_accuracy: float
    fingerprint: str

    def __post_init__(self) -> None:
        if _require_identity("model", self.model) != self.model:
            raise DepthScalingError("model identity must not carry outer whitespace")
        if _require_identity("task_family", self.task_family) != self.task_family:
            raise DepthScalingError(
                "task_family identity must not carry outer whitespace"
            )
        expected_fixed = tuple(a.value for a in AXES if a is not self.axis)
        if tuple(name for name, _ in self.fixed_axes) != expected_fixed:
            raise DepthScalingError(
                f"fixed_axes must name the non-swept axes {expected_fixed} in order"
            )
        fixed_minimum = {"hops": 1, "constraints": 0, "steps": 1, "distractors": 0}
        for name, value in self.fixed_axes:
            _require_int(f"fixed {name}", value, fixed_minimum[name])
        for curve in self.levels:
            vector = dict(self.fixed_axes)
            vector[self.axis.value] = curve.level
            # Raises on impossible vectors (hops or constraints above steps).
            ComplexityAxes(
                hops=vector["hops"],
                constraints=vector["constraints"],
                steps=vector["steps"],
                distractors=vector["distractors"],
            )
        if len(self.levels) < self.policy.min_levels:
            raise DepthScalingError("report has fewer levels than policy requires")
        level_values = [c.level for c in self.levels]
        if level_values != sorted(set(level_values)):
            raise DepthScalingError("report levels must be sorted and unique")
        if any(c.n < self.policy.min_per_level for c in self.levels):
            raise DepthScalingError("report has a level thinner than policy allows")
        fitted = [c.fitted_validity for c in self.levels]
        if fitted != sorted(fitted, reverse=True):
            raise DepthScalingError("fitted validity must be non-increasing")
        expected_fitted = _isotonic_decreasing(
            [c.validity for c in self.levels],
            [float(c.n) for c in self.levels],
        )
        if any(
            not math.isclose(got, want, abs_tol=1e-9)
            for got, want in zip(fitted, expected_fitted, strict=True)
        ):
            raise DepthScalingError(
                "fitted_validity contradicts the raw validity curve: it "
                "must be the weighted isotonic fit of validity"
            )
        total_n = sum(c.n for c in self.levels)
        expected_mean = sum(c.accuracy * c.n for c in self.levels) / total_n
        if not math.isclose(self.mean_accuracy, expected_mean, abs_tol=1e-9):
            raise DepthScalingError(
                f"mean_accuracy {self.mean_accuracy} contradicts the "
                f"per-level accuracies: expected {expected_mean}"
            )
        floor = self.policy.validity_floor
        expected_breakpoint: int | None = None
        expected_envelope: int | None = None
        for curve in self.levels:
            if curve.fitted_validity >= floor:
                expected_envelope = curve.level
            else:
                expected_breakpoint = curve.level
                break
        if expected_breakpoint is None:
            expected_envelope = self.levels[-1].level
        if self.breakpoint != expected_breakpoint:
            raise DepthScalingError(
                f"breakpoint {self.breakpoint} contradicts the fitted curve "
                f"and band floor {floor}: expected {expected_breakpoint}"
            )
        if self.envelope_up_to != expected_envelope:
            raise DepthScalingError(
                f"envelope_up_to {self.envelope_up_to} contradicts the fitted "
                f"curve: expected {expected_envelope}"
            )
        if isinstance(self.degradation_slope, bool) or not isinstance(
            self.degradation_slope, (int, float)
        ):
            raise DepthScalingError("degradation_slope must be a number")
        if not math.isfinite(self.degradation_slope) or self.degradation_slope > 0.0:
            raise DepthScalingError("degradation_slope must be finite and <= 0")
        expected_slope = min(
            _least_squares_slope(
                [float(c.level) for c in self.levels],
                [c.fitted_validity for c in self.levels],
            ),
            0.0,
        )
        if not math.isclose(self.degradation_slope, expected_slope, abs_tol=1e-9):
            raise DepthScalingError(
                f"degradation_slope {self.degradation_slope} contradicts the "
                f"fitted curve over the full sweep: expected {expected_slope}"
            )
        _require_rate("mean_accuracy", self.mean_accuracy)
        if not re.fullmatch(r"[0-9a-f]{64}", self.fingerprint):
            raise DepthScalingError("fingerprint must be a sha256 hex digest")

    @property
    def min_n(self) -> int:
        return min(c.n for c in self.levels)

    def to_dict(self) -> dict[str, object]:
        return {
            "model": self.model,
            "task_family": self.task_family,
            "axis": self.axis.value,
            "fixed_axes": dict(self.fixed_axes),
            "policy": self.policy.to_dict(),
            "validity_floor": self.policy.validity_floor,
            "levels": [level.to_dict() for level in self.levels],
            "breakpoint": self.breakpoint,
            "envelope_up_to": self.envelope_up_to,
            "degradation_slope": self.degradation_slope,
            "mean_accuracy": self.mean_accuracy,
            "mean_accuracy_is_gate": False,
            "fingerprint": self.fingerprint,
        }

    def summary(self) -> str:
        band = f"alpha={float(self.policy.alpha):g}, n>={self.min_n}/level"
        if self.breakpoint is None:
            envelope = (
                f"measured envelope: last measured level inside envelope "
                f"{self.axis.value}={self.envelope_up_to} "
                f"({band}; largest swept level, no claim beyond it)"
            )
        elif self.envelope_up_to is None:
            envelope = (
                f"breakpoint at {self.axis.value}={self.breakpoint} ({band}); "
                "no swept level inside the envelope"
            )
        else:
            envelope = (
                f"measured envelope: last measured level inside envelope "
                f"{self.axis.value}={self.envelope_up_to} "
                f"({band}); breakpoint at {self.axis.value}={self.breakpoint}"
            )
        fixed = ", ".join(f"{name}={value}" for name, value in self.fixed_axes)
        return (
            f"depth[{self.axis.value}] model={self.model} "
            f"family={self.task_family} fixed[{fixed}]: {envelope}; "
            f"degradation_slope={self.degradation_slope:.4f}/unit; "
            f"mean_accuracy={self.mean_accuracy:.3f} (dashboard only, never a gate)"
        )


def _isotonic_decreasing(values: list[float], weights: list[float]) -> list[float]:
    """Weighted pool-adjacent-violators fit, non-increasing."""
    blocks: list[list[float]] = []  # [weighted_sum, weight, count]
    for value, weight in zip(values, weights, strict=True):
        blocks.append([value * weight, weight, 1.0])
        while len(blocks) >= 2:
            prev, last = blocks[-2], blocks[-1]
            if prev[0] / prev[1] >= last[0] / last[1]:
                break
            blocks[-2:] = [[prev[0] + last[0], prev[1] + last[1], prev[2] + last[2]]]
    fitted: list[float] = []
    for weighted_sum, weight, count in blocks:
        fitted.extend([weighted_sum / weight] * int(count))
    return fitted


def _least_squares_slope(xs: list[float], ys: list[float]) -> float:
    if len(xs) < 2:
        return 0.0
    mean_x = sum(xs) / len(xs)
    mean_y = sum(ys) / len(ys)
    denom = sum((x - mean_x) ** 2 for x in xs)
    if denom == 0.0:
        return 0.0
    return sum((x - mean_x) * (y - mean_y) for x, y in zip(xs, ys, strict=True)) / denom


def _fingerprint(
    model: str,
    task_family: str,
    axis: ComplexityAxis,
    fixed_axes: tuple[tuple[str, int], ...],
    policy: DepthPolicy,
    observations: list[DepthObservation],
) -> str:
    canonical = {
        "model": model,
        "task_family": task_family,
        "axis": axis.value,
        "fixed_axes": dict(fixed_axes),
        "policy": policy.to_dict(),
        "observations": sorted(
            json.dumps(obs.to_dict(), sort_keys=True) for obs in observations
        ),
    }
    payload = json.dumps(canonical, sort_keys=True).encode("utf-8")
    return hashlib.sha256(payload).hexdigest()


def analyze_depth(
    observations: list[DepthObservation],
    axis: ComplexityAxis,
    *,
    model: str,
    task_family: str,
    policy: DepthPolicy | None = None,
) -> DepthReport:
    """Fit the validity curve and report breakpoint plus slope.

    Refuses (never repairs) a sweep with too few levels, a thin
    level, or non-swept axes that vary across the sweep: an
    unmeasured or confounded complexity level is where collapse
    hides. ``model`` and ``task_family`` are required identity.
    """
    model = _require_identity("model", model)
    task_family = _require_identity("task_family", task_family)
    if not isinstance(axis, ComplexityAxis):
        raise DepthScalingError(
            f"axis must be a ComplexityAxis, got {type(axis).__name__}"
        )
    if policy is not None and not isinstance(policy, DepthPolicy):
        raise DepthScalingError(
            f"policy must be a DepthPolicy, got {type(policy).__name__}"
        )
    policy = policy if policy is not None else DepthPolicy()
    if not observations:
        raise DepthScalingError("no observations: a depth curve needs measured tasks")
    fixed_axes: list[tuple[str, int]] = []
    for other in AXES:
        if other is axis:
            continue
        values = {obs.axes.level(other) for obs in observations}
        if len(values) != 1:
            raise DepthScalingError(
                f"confounded sweep: non-swept axis {other.value} varies "
                f"({sorted(values)}) while sweeping {axis.value}; hold it "
                "constant or sweep it separately"
            )
        fixed_axes.append((other.value, values.pop()))
    by_level: dict[int, list[DepthObservation]] = {}
    for obs in observations:
        by_level.setdefault(obs.axes.level(axis), []).append(obs)
    levels_sorted = sorted(by_level)
    if len(levels_sorted) < policy.min_levels:
        raise DepthScalingError(
            f"sweep has {len(levels_sorted)} distinct {axis.value} levels, "
            f"policy requires >= {policy.min_levels}: fewer levels cannot "
            "locate a breakpoint"
        )
    thin = [lv for lv in levels_sorted if len(by_level[lv]) < policy.min_per_level]
    if thin:
        raise DepthScalingError(
            f"levels {thin} have fewer than {policy.min_per_level} observations: "
            "a thin level is refused, never dropped"
        )
    raw_validity = [
        sum(float(o.step_validity) for o in by_level[lv]) / len(by_level[lv])
        for lv in levels_sorted
    ]
    fitted = _isotonic_decreasing(
        raw_validity, [float(len(by_level[lv])) for lv in levels_sorted]
    )
    curves: list[LevelCurve] = []
    for lv, validity, fitted_validity in zip(levels_sorted, raw_validity, fitted, strict=True):
        rows = by_level[lv]
        curves.append(
            LevelCurve(
                level=lv,
                n=len(rows),
                accuracy=sum(1 for o in rows if o.correct) / len(rows),
                contradiction_rate=sum(1 for o in rows if o.contradictions > 0) / len(rows),
                mean_contradictions=sum(o.contradictions for o in rows) / len(rows),
                validity=validity,
                fitted_validity=fitted_validity,
            )
        )
    floor = policy.validity_floor
    breakpoint: int | None = None
    envelope_up_to: int | None = None
    for curve in curves:
        if curve.fitted_validity >= floor:
            envelope_up_to = curve.level
        else:
            breakpoint = curve.level
            break
    if breakpoint is None:
        envelope_up_to = curves[-1].level
    # Slope over the full swept range for every report: the segment
    # never moves with the breakpoint, so two reports' slopes are the
    # same quantity. The isotonic fit is non-increasing, so a positive
    # slope can only be float noise on a flat curve.
    slope = min(
        _least_squares_slope(
            [float(c.level) for c in curves], [c.fitted_validity for c in curves]
        ),
        0.0,
    )
    fixed = tuple(fixed_axes)
    return DepthReport(
        model=model,
        task_family=task_family,
        axis=axis,
        fixed_axes=fixed,
        policy=policy,
        levels=tuple(curves),
        breakpoint=breakpoint,
        envelope_up_to=envelope_up_to,
        degradation_slope=slope,
        mean_accuracy=sum(1 for o in observations if o.correct) / len(observations),
        fingerprint=_fingerprint(model, task_family, axis, fixed, policy, observations),
    )


def verify_depth_report(
    report: DepthReport, observations: list[DepthObservation]
) -> bool:
    """Recompute the report from observations; True only on exact match."""
    try:
        recomputed = analyze_depth(
            observations,
            report.axis,
            model=report.model,
            task_family=report.task_family,
            policy=report.policy,
        )
    except DepthScalingError:
        return False
    return recomputed == report


GateOutcome = Literal["pass", "regression"]


@dataclass(frozen=True)
class DepthGateVerdict:
    """Regression-gate verdict reading breakpoint, slope, and curve guards."""

    outcome: GateOutcome
    reasons: tuple[str, ...]

    @property
    def passed(self) -> bool:
        return self.outcome == "pass"

    def to_dict(self) -> dict[str, object]:
        return {"outcome": self.outcome, "reasons": list(self.reasons)}


def require_depth_report(candidate: object) -> DepthReport:
    """Return ``candidate`` as a DepthReport or refuse it as a gate input."""
    if isinstance(candidate, DepthReport):
        return candidate
    raise SingleAccuracyError(
        "a depth gate needs a DepthReport (breakpoint + slope + curves); "
        f"got {type(candidate).__name__}: a single accuracy number is a "
        "projection artifact and is never a release gate"
    )


def check_depth_regression(
    baseline: DepthReport, candidate: DepthReport
) -> DepthGateVerdict:
    """Fail if the breakpoint regresses or the slope steepens.

    Mean accuracy is deliberately not read as a gate; per-level
    accuracy and contradiction guards only stop those curves from
    collapsing behind a holding validity curve. A candidate that
    dominates the baseline at every level (fitted validity and
    accuracy no worse, contradiction rate no worse) passes outright:
    dominance is stronger evidence than any slope summary, and a
    steeper slope caused by starting higher is not a regression.
    ``None`` breakpoint (no collapse inside the sweep) ranks above
    every measured breakpoint.
    """
    baseline = require_depth_report(baseline)
    candidate = require_depth_report(candidate)
    if baseline.task_family != candidate.task_family:
        raise DepthScalingError(
            f"incomparable sweeps: baseline task family {baseline.task_family!r} "
            f"vs candidate {candidate.task_family!r}"
        )
    if baseline.axis is not candidate.axis:
        raise DepthScalingError(
            f"incomparable sweeps: baseline axis {baseline.axis.value} vs "
            f"candidate axis {candidate.axis.value}"
        )
    if baseline.fixed_axes != candidate.fixed_axes:
        raise DepthScalingError(
            "incomparable sweeps: fixed off-axis vectors differ "
            f"({dict(baseline.fixed_axes)} vs {dict(candidate.fixed_axes)}): "
            "the candidate was measured on a different experiment"
        )
    if [c.level for c in baseline.levels] != [c.level for c in candidate.levels]:
        raise DepthScalingError(
            "incomparable sweeps: baseline and candidate swept different "
            f"{baseline.axis.value} levels"
        )
    if baseline.policy != candidate.policy:
        raise DepthScalingError(
            "incomparable sweeps: baseline and candidate used different policies"
        )
    pairs = list(zip(baseline.levels, candidate.levels, strict=True))
    if all(
        cand.fitted_validity >= base.fitted_validity
        and cand.validity >= base.validity
        and cand.accuracy >= base.accuracy
        and cand.contradiction_rate <= base.contradiction_rate
        and cand.mean_contradictions <= base.mean_contradictions
        for base, cand in pairs
    ):
        return DepthGateVerdict(
            outcome="pass",
            reasons=(
                (
                    f"candidate dominates baseline at every "
                    f"{baseline.axis.value} level (breakpoint "
                    f"{baseline.breakpoint} -> {candidate.breakpoint})"
                ),
            ),
        )
    reasons: list[str] = []
    base_bp = baseline.breakpoint
    cand_bp = candidate.breakpoint
    if cand_bp is not None and (base_bp is None or cand_bp < base_bp):
        reasons.append(
            f"breakpoint regressed: {base_bp} -> {cand_bp} on {baseline.axis.value}"
        )
    if candidate.degradation_slope < (
        baseline.degradation_slope - float(baseline.policy.slope_tolerance)
    ):
        reasons.append(
            "degradation slope steepened: "
            f"{baseline.degradation_slope:.4f} -> {candidate.degradation_slope:.4f} per unit"
        )
    for base, cand in pairs:
        if cand.validity < base.validity - float(baseline.policy.validity_tolerance):
            reasons.append(
                f"raw validity regressed at {baseline.axis.value}={base.level}: "
                f"{base.validity:.3f} -> {cand.validity:.3f} (isotonic pooling "
                "must not hide a per-level collapse)"
            )
        if cand.contradiction_rate > (
            base.contradiction_rate + float(baseline.policy.contradiction_tolerance)
        ):
            reasons.append(
                f"contradiction rate regressed at {baseline.axis.value}="
                f"{base.level}: {base.contradiction_rate:.3f} -> "
                f"{cand.contradiction_rate:.3f}"
            )
        if cand.mean_contradictions > (
            base.mean_contradictions
            + float(baseline.policy.mean_contradiction_tolerance)
        ):
            reasons.append(
                f"mean contradictions regressed at {baseline.axis.value}="
                f"{base.level}: {base.mean_contradictions:.3f} -> "
                f"{cand.mean_contradictions:.3f}"
            )
        if cand.accuracy < base.accuracy - float(baseline.policy.accuracy_tolerance):
            reasons.append(
                f"accuracy regressed at {baseline.axis.value}={base.level}: "
                f"{base.accuracy:.3f} -> {cand.accuracy:.3f}"
            )
    if reasons:
        return DepthGateVerdict(outcome="regression", reasons=tuple(reasons))
    return DepthGateVerdict(
        outcome="pass",
        reasons=(
            (
                f"breakpoint {base_bp} -> {cand_bp}; slope "
                f"{baseline.degradation_slope:.4f} -> "
                f"{candidate.degradation_slope:.4f}"
            ),
        ),
    )


# ---------------------------------------------------------------------------
# Synthetic chain tasks: exact ground truth, deterministic scoring.
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class ChainTask:
    """One synthetic arithmetic task with known-good steps.

    ``step_depths[i]`` is the dependency depth of step i+1 (1 means it
    depends only on the start value). ``constraints`` holds upper
    bounds with slack as (step index, bound) pairs.
    """

    axes: ComplexityAxes
    prompt: str
    step_values: tuple[int, ...]
    step_depths: tuple[int, ...]
    constraints: tuple[tuple[int, int], ...]
    answer: int

    def __post_init__(self) -> None:
        if not self.step_values:
            raise DepthScalingError("chain task needs at least one step")
        if len(self.step_values) != self.axes.steps:
            raise DepthScalingError("step_values must match axes.steps")
        if len(self.step_depths) != len(self.step_values):
            raise DepthScalingError("step_depths must match step_values")
        if max(self.step_depths) != self.axes.hops:
            raise DepthScalingError("max step depth must equal axes.hops")
        if self.answer != self.step_values[-1]:
            raise DepthScalingError("answer must equal the last step value")
        for step_index, _bound in self.constraints:
            if not 1 <= step_index <= len(self.step_values):
                raise DepthScalingError("constraint step index out of range")


def generate_chain_task(axes: ComplexityAxes, seed: int) -> ChainTask:
    """Build a chain task deterministically from axes and seed.

    ``steps`` additions are arranged so the longest dependency chain
    is exactly ``hops``: the first ``steps - hops + 1`` steps branch
    off the start value in parallel, and the remaining ``hops - 1``
    steps form a dependent chain. Sweeping hops at fixed steps
    therefore changes dependency depth, not prompt length alone.
    ``constraints`` are upper bounds with slack (3 to 9 above the
    true value) on the deepest steps: a tight bound printed in the
    prompt would leak the exact step value, so more constraints
    would mean more answers given away. ``distractors`` are
    irrelevant facts. The answer is the last step's value.
    """
    if axes.hops > axes.steps:
        raise DepthScalingError(
            f"hops ({axes.hops}) cannot exceed steps ({axes.steps}): "
            "a hop is a dependent step"
        )
    if axes.constraints > axes.steps:
        raise DepthScalingError(
            f"constraints ({axes.constraints}) cannot exceed steps "
            f"({axes.steps}): each constraint bounds a named step"
        )
    rng = random.Random(
        int.from_bytes(
            hashlib.sha256(f"depth-chain:{seed}:{axes.to_dict()}".encode()).digest()[:8],
            "big",
        )
    )
    start = rng.randint(2, 20)
    increments = [rng.randint(1, 9) for _ in range(axes.steps)]
    branch_steps = axes.steps - axes.hops + 1
    predecessors: list[int] = []
    for i in range(1, axes.steps + 1):
        predecessors.append(0 if i <= branch_steps else i - 1)
    values: list[int] = []
    depths: list[int] = []
    for i, (pred, inc) in enumerate(zip(predecessors, increments, strict=True), start=1):
        base = start if pred == 0 else values[pred - 1]
        values.append(base + inc)
        depths.append(1 if pred == 0 else depths[pred - 1] + 1)
    # Bounds carry slack above the true value and target the deepest
    # steps first: a tight bound printed in the prompt would leak the
    # exact step value and make more constraints mean more answers
    # given away. Slack keeps the bound a check, not a reveal.
    deepest_first = sorted(range(1, axes.steps + 1), key=lambda i: (-depths[i - 1], i))
    constraints = tuple(
        (i, values[i - 1] + rng.randint(3, 9))
        for i in sorted(deepest_first[: axes.constraints])
    )
    lines = [f"Start with x0 = {start}."]
    for i, (pred, inc) in enumerate(zip(predecessors, increments, strict=True), start=1):
        lines.append(f"Step {i}: x{i} = x{pred} + {inc}.")
    for step_index, bound in constraints:
        lines.append(f"Constraint: x{step_index} must be at most {bound}.")
    for d in range(axes.distractors):
        lines.append(f"Note: an unrelated counter reads {rng.randint(100, 999)} (item {d}).")
    lines.append(
        "Reply with one line per step as 'step i: value', then 'answer: value'."
    )
    return ChainTask(
        axes=axes,
        prompt="\n".join(lines),
        step_values=tuple(values),
        step_depths=tuple(depths),
        constraints=constraints,
        answer=values[-1],
    )


# Token boundary on the value: "step 1: 22.9" must not score as 22.
# Boundary: block digit continuations (22.9, 22,900, 22e3) and
# operator continuations (22-3, 22+3) so an expression cannot earn
# credit as its first operand, but allow sentence punctuation
# ("step 1: 22." and "step 1: 22, step 2: ...") so a perfect
# response is not measured as collapse over punctuation.
_STEP_RE = re.compile(r"step\s+(\d+)\s*:\s*(-?\d+)(?!\w|[.,]\d|[-+*/])", re.IGNORECASE)
_ANSWER_RE = re.compile(r"answer\s*:\s*(-?\d+)(?!\w|[.,]\d|[-+*/])", re.IGNORECASE)


def score_chain_response(task: ChainTask, response: str) -> DepthObservation:
    """Score a recorded chain response against ground truth.

    Contradictions are deterministic re-check failures: a step index
    answered with two different values, a stated constraint violated
    by the response's own step value, two different final answers,
    or a final answer that disagrees with the response's own last
    step. A contradicted step is not validly settled even when one
    value was right, and a contradicted final answer cannot score
    correct.
    """
    seen: dict[int, int] = {}
    contradicted_steps: set[int] = set()
    contradictions = 0
    for match in _STEP_RE.finditer(response):
        index, value = int(match.group(1)), int(match.group(2))
        if index in seen and seen[index] != value:
            contradictions += 1
            contradicted_steps.add(index)
        seen.setdefault(index, value)
    for step_index, bound in task.constraints:
        value = seen.get(step_index)
        if value is not None and value > bound:
            contradictions += 1
            contradicted_steps.add(step_index)
    answers = [int(m.group(1)) for m in _ANSWER_RE.finditer(response)]
    answer_contradicted = len(set(answers)) > 1
    if answer_contradicted:
        contradictions += 1
    answer = answers[-1] if answers else None
    last_step = seen.get(len(task.step_values))
    if answer is not None and last_step is not None and answer != last_step:
        contradictions += 1
    valid = sum(
        1
        for i, expected in enumerate(task.step_values, start=1)
        if seen.get(i) == expected and i not in contradicted_steps
    )
    return DepthObservation(
        axes=task.axes,
        correct=(answer == task.answer) and not answer_contradicted,
        contradictions=contradictions,
        step_validity=valid / len(task.step_values),
    )


# ---------------------------------------------------------------------------
# JSON boundary: strict typed parsing, unknown keys refused.
# ---------------------------------------------------------------------------

_OBSERVATION_KEYS = frozenset({"axes", "correct", "contradictions", "step_validity"})
_AXES_KEYS = frozenset({"hops", "constraints", "steps", "distractors"})


def depth_observations_from_json(payload: object) -> list[DepthObservation]:
    """Parse observations from decoded JSON, refusing malformed rows."""
    if not isinstance(payload, list):
        raise DepthScalingError("observations payload must be a JSON list")
    observations: list[DepthObservation] = []
    for i, row in enumerate(payload):
        if not isinstance(row, dict):
            raise DepthScalingError(f"observation {i} must be an object")
        unknown = set(row) - _OBSERVATION_KEYS
        if unknown:
            raise DepthScalingError(f"observation {i} has unknown keys {sorted(unknown)}")
        missing = _OBSERVATION_KEYS - set(row)
        if missing:
            raise DepthScalingError(f"observation {i} is missing keys {sorted(missing)}")
        axes_row = row["axes"]
        if not isinstance(axes_row, dict):
            raise DepthScalingError(f"observation {i} axes must be an object")
        if set(axes_row) != _AXES_KEYS:
            raise DepthScalingError(
                f"observation {i} axes must have exactly {sorted(_AXES_KEYS)}"
            )
        axes = ComplexityAxes(
            hops=_require_int("hops", axes_row["hops"], 1),
            constraints=_require_int("constraints", axes_row["constraints"], 0),
            steps=_require_int("steps", axes_row["steps"], 1),
            distractors=_require_int("distractors", axes_row["distractors"], 0),
        )
        if not isinstance(row["correct"], bool):
            raise DepthScalingError(f"observation {i} correct must be a bool")
        observations.append(
            DepthObservation(
                axes=axes,
                correct=row["correct"],
                contradictions=_require_int("contradictions", row["contradictions"], 0),
                step_validity=_require_rate("step_validity", row["step_validity"]),
            )
        )
    return observations
