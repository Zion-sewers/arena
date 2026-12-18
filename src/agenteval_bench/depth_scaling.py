"""Effective-reasoning-depth scaling: report the breakpoint (arena#61).

A single accuracy number is a projection artifact: it averages over
complexity and hides where a model collapses. This module sweeps one
declared complexity axis at a time (reasoning hops, constraint count,
chain length in steps, distractor count), records three curves per
level (final-answer accuracy, contradiction rate, step-validity), fits
a monotone (isotonic, non-increasing) validity curve, and reports two
numbers instead of one:

* depth breakpoint: the first complexity level whose fitted validity
  leaves the calibration band (below ``1 - alpha``). Levels below it
  are the certified operating envelope; at and above it, claims need
  verification. ``None`` means validity never left the band inside
  the swept range, which certifies only up to the largest swept
  level, never beyond it.
* degradation slope: the least-squares slope of fitted validity per
  unit of complexity over the collapse segment (from the last
  certified level, or the first level when nothing is certified,
  through the end of the sweep). Signed: 0 means no measured
  collapse, negative means validity falls as complexity grows.

Rules (executable form of the issue):
* a report needs at least three distinct complexity levels and a
  policy minimum of observations per level. A thin level is refused
  (``DepthScalingError``), never silently dropped: dropping the level
  where the model breaks is exactly how a flat number hides it.
* the regression gate reads breakpoint and slope only.
  ``check_depth_regression`` refuses a bare number or an
  accuracy-only mapping with ``SingleAccuracyError``: mean accuracy
  may be reported for dashboards, it is never a release gate. A
  candidate whose mean accuracy rises while its breakpoint moves
  earlier still fails the gate (pinned by an adversarial test).
* baseline and candidate must sweep the same axis, the same levels,
  and the same policy, or the gate refuses them as incomparable
  instead of comparing two different experiments.
* every report carries a sha256 fingerprint over the canonical
  observations plus axis and policy, and ``verify_depth_report``
  recomputes the whole report from the observations. Editing an
  observation or a reported number breaks verification. This is
  tamper-evidence, not forgery-proof: anyone who can recompute the
  hash can forge a consistent report.

Task generator: ``generate_chain_task`` builds a synthetic multi-hop
arithmetic chain with known-good intermediate steps, declared
constraints, and distractor facts, deterministically from a seed.
``score_chain_response`` re-checks a recorded response step by step
against ground truth: step-validity is the fraction of declared steps
answered with the correct value, a contradiction is a step index
answered with two different values or a final answer that disagrees
with the response's own last step, and accuracy is the final answer
matching ground truth. The scorer is deterministic; no judge model
runs here. A calibrated judge rubric (issue step 2) can supply
step-validity through ``DepthObservation`` instead, but its
calibration discipline belongs to the judge modules, not this one.

Honesty boundary: the synthetic chain measures depth scaling on one
task family with exact ground truth. A breakpoint measured here is a
property of (model, task family, axis, policy), not a universal
reasoning-depth constant, and the report says so by carrying all
four. Curves are plain JSON-serializable dicts so they can live in
the immutable snapshots of arena#38; this module does not write
snapshots itself.
"""

from __future__ import annotations

import hashlib
import json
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
    if not 0.0 <= rate <= 1.0:
        raise DepthScalingError(f"{name} must be in [0, 1], got {rate}")
    return rate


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
    stay at or above ``1 - alpha`` to remain certified. Alpha above
    0.5 would certify a coin-flip validity, so it is refused as a
    degenerate policy rather than honored.
    """

    alpha: float = 0.1
    min_per_level: int = 5
    min_levels: int = 3
    slope_tolerance: float = 0.0

    def __post_init__(self) -> None:
        if isinstance(self.alpha, bool) or not isinstance(self.alpha, (int, float)):
            raise DepthScalingError("alpha must be a number")
        if not 0.0 < float(self.alpha) <= 0.5:
            raise DepthScalingError(
                f"alpha must be in (0, 0.5], got {self.alpha}: a wider band "
                "certifies validity no operator should trust"
            )
        _require_int("min_per_level", self.min_per_level, 1)
        _require_int("min_levels", self.min_levels, 3)
        if isinstance(self.slope_tolerance, bool) or not isinstance(
            self.slope_tolerance, (int, float)
        ):
            raise DepthScalingError("slope_tolerance must be a number")
        if float(self.slope_tolerance) < 0.0:
            raise DepthScalingError("slope_tolerance must be >= 0")

    @property
    def validity_floor(self) -> float:
        return 1.0 - float(self.alpha)

    def to_dict(self) -> dict[str, float | int]:
        return {
            "alpha": float(self.alpha),
            "min_per_level": self.min_per_level,
            "min_levels": self.min_levels,
            "slope_tolerance": float(self.slope_tolerance),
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
    """Breakpoint and slope for one axis sweep, with its curves."""

    axis: ComplexityAxis
    policy: DepthPolicy
    levels: tuple[LevelCurve, ...]
    breakpoint: int | None
    certified_up_to: int | None
    degradation_slope: float
    mean_accuracy: float
    fingerprint: str

    def to_dict(self) -> dict[str, object]:
        return {
            "axis": self.axis.value,
            "policy": self.policy.to_dict(),
            "validity_floor": self.policy.validity_floor,
            "levels": [level.to_dict() for level in self.levels],
            "breakpoint": self.breakpoint,
            "certified_up_to": self.certified_up_to,
            "degradation_slope": self.degradation_slope,
            "mean_accuracy": self.mean_accuracy,
            "mean_accuracy_is_gate": False,
            "fingerprint": self.fingerprint,
        }

    def summary(self) -> str:
        if self.breakpoint is None:
            envelope = (
                f"certified up to {self.axis.value}={self.certified_up_to} "
                "(largest swept level; no claim beyond it)"
            )
        elif self.certified_up_to is None:
            envelope = (
                f"breakpoint at {self.axis.value}={self.breakpoint}; "
                "no swept level is certified"
            )
        else:
            envelope = (
                f"certified up to {self.axis.value}={self.certified_up_to}; "
                f"breakpoint at {self.axis.value}={self.breakpoint}"
            )
        return (
            f"depth[{self.axis.value}]: {envelope}; "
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
    axis: ComplexityAxis, policy: DepthPolicy, observations: list[DepthObservation]
) -> str:
    canonical = {
        "axis": axis.value,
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
    policy: DepthPolicy | None = None,
) -> DepthReport:
    """Fit the validity curve and report breakpoint plus slope.

    Refuses (never repairs) a sweep with too few levels or a thin
    level: an unmeasured complexity level is where collapse hides.
    """
    policy = policy if policy is not None else DepthPolicy()
    if not observations:
        raise DepthScalingError("no observations: a depth curve needs measured tasks")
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
    certified_up_to: int | None = None
    for curve in curves:
        if curve.fitted_validity >= floor:
            certified_up_to = curve.level
        else:
            breakpoint = curve.level
            break
    if breakpoint is None:
        certified_up_to = curves[-1].level
        segment = curves
    else:
        start = 0
        if certified_up_to is not None:
            start = levels_sorted.index(certified_up_to)
        segment = curves[start:]
    slope = _least_squares_slope(
        [float(c.level) for c in segment], [c.fitted_validity for c in segment]
    )
    # Isotonic fit is non-increasing, so a positive slope can only be
    # float noise on a flat segment; report the measured sign honestly
    # by clamping that noise to zero.
    slope = min(slope, 0.0)
    return DepthReport(
        axis=axis,
        policy=policy,
        levels=tuple(curves),
        breakpoint=breakpoint,
        certified_up_to=certified_up_to,
        degradation_slope=slope,
        mean_accuracy=sum(1 for o in observations if o.correct) / len(observations),
        fingerprint=_fingerprint(axis, policy, observations),
    )


def verify_depth_report(
    report: DepthReport, observations: list[DepthObservation]
) -> bool:
    """Recompute the report from observations; True only on exact match."""
    try:
        recomputed = analyze_depth(observations, report.axis, report.policy)
    except DepthScalingError:
        return False
    return recomputed == report


GateOutcome = Literal["pass", "regression"]


@dataclass(frozen=True)
class DepthGateVerdict:
    """Regression-gate verdict reading breakpoint and slope only."""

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

    Mean accuracy is deliberately not read. ``None`` breakpoint (no
    collapse inside the sweep) ranks above every measured breakpoint.
    """
    baseline = require_depth_report(baseline)
    candidate = require_depth_report(candidate)
    if baseline.axis is not candidate.axis:
        raise DepthScalingError(
            f"incomparable sweeps: baseline axis {baseline.axis.value} vs "
            f"candidate axis {candidate.axis.value}"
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
    """One synthetic multi-hop arithmetic chain with known-good steps."""

    axes: ComplexityAxes
    prompt: str
    step_values: tuple[int, ...]
    answer: int


def generate_chain_task(axes: ComplexityAxes, seed: int) -> ChainTask:
    """Build a chain task deterministically from axes and seed.

    The chain has ``steps`` dependent additions; ``hops`` is declared
    by the caller and must not exceed ``steps`` (a hop is a dependent
    step). Constraints are stated bounds every intermediate value
    satisfies by construction; distractors are irrelevant facts with
    numbers that never enter the chain.
    """
    if axes.hops > axes.steps:
        raise DepthScalingError(
            f"hops ({axes.hops}) cannot exceed steps ({axes.steps}): "
            "a hop is a dependent step"
        )
    rng = random.Random(
        int.from_bytes(
            hashlib.sha256(f"depth-chain:{seed}:{axes.to_dict()}".encode()).digest()[:8],
            "big",
        )
    )
    start = rng.randint(2, 20)
    increments = [rng.randint(1, 9) for _ in range(axes.steps)]
    values: list[int] = []
    running = start
    for inc in increments:
        running += inc
        values.append(running)
    lines = [f"Start with x0 = {start}."]
    for i, inc in enumerate(increments, start=1):
        lines.append(f"Step {i}: x{i} = x{i - 1} + {inc}.")
    for c in range(axes.constraints):
        bound = values[-1] + 10 * (c + 1)
        lines.append(f"Constraint: every intermediate value is at most {bound}.")
    for d in range(axes.distractors):
        lines.append(f"Note: an unrelated counter reads {rng.randint(100, 999)} (item {d}).")
    lines.append(
        "Reply with one line per step as 'step i: value', then 'answer: value'."
    )
    return ChainTask(
        axes=axes,
        prompt="\n".join(lines),
        step_values=tuple(values),
        answer=values[-1],
    )


_STEP_RE = re.compile(r"step\s+(\d+)\s*:\s*(-?\d+)", re.IGNORECASE)
_ANSWER_RE = re.compile(r"answer\s*:\s*(-?\d+)", re.IGNORECASE)


def score_chain_response(task: ChainTask, response: str) -> DepthObservation:
    """Score a recorded chain response against ground truth.

    Contradictions are deterministic re-check failures: a step index
    answered with two different values, or a final answer that
    disagrees with the response's own last declared step.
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
    answers = [int(m.group(1)) for m in _ANSWER_RE.finditer(response)]
    if len(set(answers)) > 1:
        contradictions += 1
    answer = answers[-1] if answers else None
    last_step = seen.get(len(task.step_values))
    if answer is not None and last_step is not None and answer != last_step:
        contradictions += 1
    # A step answered with two different values is not validly
    # settled, even when one of the values was right.
    valid = sum(
        1
        for i, expected in enumerate(task.step_values, start=1)
        if seen.get(i) == expected and i not in contradicted_steps
    )
    return DepthObservation(
        axes=task.axes,
        correct=answer == task.answer,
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
