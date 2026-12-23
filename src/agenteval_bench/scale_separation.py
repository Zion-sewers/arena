"""Scale-separated eval reporting (arena#101).

A single end-to-end score is a global invariant with no local
stability: two traces that differ only by a benign deformation (two
independent steps swapped, a tool output reflowed with different
whitespace) can score far apart under a presentation-sensitive
judge, while a real local regression hides inside a healthy global
number. Premature global aggregation destroys the failure signal,
which lives at finer scales.

This module reports a trace at three scales instead, each with its
own metric and its own declared floor:

- STEP: mean local step quality, every step weighted equally.
- SUBTASK: mean of per-subtask means (coarsening: every subtask
  weighted equally, however many steps it contains), with the worst
  subtask named.
- TRAJECTORY: the declared outcome score (final-state judgment),
  kept separate from the step evidence that produced it.

Aggregation is invariant by construction: steps are aggregated in
canonical step-id order, so a benign reorder yields bit-identical
strata, not merely close ones. The release gate reads the
stratified report only. It takes no end-to-end score argument, so
an end-to-end-only number cannot gate a release through this
module; the positional end-to-end baseline is computed for context
and labelled as context wherever it is rendered.

Stability is measured, not assumed. A deformation is benign only
when it preserves every step's identity, subtask, score, and
dependencies, keeps dependency order, and changes tool outputs at
most by whitespace. Anything else is refused as a deformation, so
a real regression cannot be laundered into the stability battery.
The gate requires at least one benign deformation in the battery:
stability that was never measured is UNKNOWN, and UNKNOWN blocks
exactly like FAIL.

Honesty boundary: step scores and the outcome score are recorded
judgments supplied by the caller. This module separates scales,
checks deformation stability, and gates; it does not judge steps
itself and it does not certify that the supplied scores were
honestly produced.

Evidence: adaptation (Bronstein et al., Geometric Deep Learning,
sec. 3.4, scale separation and stability under small deformations;
the strata, floors, and verdict rules here are this module's own
and are pinned by its tests).
"""

from __future__ import annotations

import json
import math
from collections.abc import Mapping, Sequence
from collections.abc import Set as AbstractSet
from dataclasses import dataclass
from enum import Enum
from types import MappingProxyType

SCHEMA_VERSION = "1.0"


class ScaleSeparationError(ValueError):
    """Raised when scale-separated inputs are malformed or unusable."""


class Scale(Enum):
    STEP = "step"
    SUBTASK = "subtask"
    TRAJECTORY = "trajectory"


# Canonical stratum order: fine to coarse. A report carries exactly
# these three strata in this order, never a subset.
SCALES: tuple[Scale, ...] = (Scale.STEP, Scale.SUBTASK, Scale.TRAJECTORY)


class ScaleVerdict(Enum):
    PASS = "PASS"
    FAIL = "FAIL"
    UNKNOWN = "UNKNOWN"


def _check_id(name: str, value: object) -> str:
    # Exact type: a str subclass can carry a second identity through
    # equality and hashing tricks; ids are plain strings or refused.
    if type(value) is not str:
        raise ScaleSeparationError(f"{name} must be a string, got {value!r}")
    if not value or value != value.strip() or any(c.isspace() for c in value):
        raise ScaleSeparationError(
            f"{name} must be a single whitespace-free token, got {value!r}"
        )
    return value


def _check_score(name: str, value: object) -> float:
    # Exact numeric type: bool is an int subclass and a float
    # subclass can lie about its value; both are refused.
    if type(value) not in (int, float):
        raise ScaleSeparationError(f"{name} must be a number, got {value!r}")
    result = float(value)  # type: ignore[arg-type]
    if not math.isfinite(result) or not 0.0 <= result <= 1.0:
        raise ScaleSeparationError(f"{name} must be in [0, 1], got {value!r}")
    return result


def _check_text(name: str, value: object) -> str:
    if type(value) is not str:
        raise ScaleSeparationError(f"{name} must be a string, got {value!r}")
    return value


def canonical_output(text: str) -> str:
    """Whitespace-canonical form of a tool output.

    Two outputs that differ only by whitespace runs (reflowed
    lines, padded columns, trailing blanks) canonicalize equal.
    Any other difference survives canonicalization.
    """
    _check_text("output", text)
    return " ".join(text.split())


@dataclass(frozen=True)
class StepRecord:
    """One locally judged step of a trace.

    ``score`` is the local judgment of this step alone, in [0, 1].
    ``depends_on`` names steps that must precede this one; a
    reorder that violates it is not a benign deformation.
    ``output`` is the recorded tool output, used only for
    whitespace-equivalence checks in the stability battery.
    """

    step_id: str
    subtask_id: str
    score: float
    depends_on: tuple[str, ...] = ()
    output: str = ""

    def __post_init__(self) -> None:
        _check_id("step_id", self.step_id)
        _check_id("subtask_id", self.subtask_id)
        object.__setattr__(self, "score", _check_score("step score", self.score))
        _check_text("output", self.output)
        # Copy caller sequences into a tuple so later caller
        # mutation cannot rewrite a validated record.
        if type(self.depends_on) not in (tuple, list):
            raise ScaleSeparationError(
                f"depends_on for step {self.step_id!r} must be a sequence of ids"
            )
        deps = tuple(_check_id("depends_on entry", d) for d in self.depends_on)
        if len(set(deps)) != len(deps):
            raise ScaleSeparationError(
                f"step {self.step_id!r} declares a duplicate dependency"
            )
        if self.step_id in deps:
            raise ScaleSeparationError(f"step {self.step_id!r} depends on itself")
        object.__setattr__(self, "depends_on", deps)


@dataclass(frozen=True)
class TraceRecord:
    """A recorded trace: ordered steps plus the outcome judgment.

    Step order is preserved as recorded (the positional baseline
    reads it); strata aggregation ignores it. The recorded order
    must respect declared dependencies: a trace that ran a step
    before its dependency is malformed evidence, not a low score.
    """

    trace_id: str
    steps: tuple[StepRecord, ...]
    outcome_score: float

    def __post_init__(self) -> None:
        _check_id("trace_id", self.trace_id)
        object.__setattr__(
            self, "outcome_score", _check_score("outcome_score", self.outcome_score)
        )
        if type(self.steps) not in (tuple, list):
            raise ScaleSeparationError("steps must be a sequence of StepRecord")
        steps = tuple(self.steps)
        if not steps:
            raise ScaleSeparationError("a trace with no steps proves nothing")
        for step in steps:
            if type(step) is not StepRecord:
                raise ScaleSeparationError(
                    f"steps must be StepRecord values, got {step!r}"
                )
        object.__setattr__(self, "steps", steps)
        ids = [s.step_id for s in steps]
        if len(set(ids)) != len(ids):
            raise ScaleSeparationError("duplicate step_id in trace")
        # Respelled ids (case variants) are a second identity for
        # the same step; refuse the collision, not just the dupe.
        folded = [i.casefold() for i in ids]
        if len(set(folded)) != len(folded):
            raise ScaleSeparationError(
                "step ids collide under case folding; respelled ids are refused"
            )
        subtasks = {s.subtask_id for s in steps}
        folded_sub = [s.casefold() for s in subtasks]
        if len(set(folded_sub)) != len(folded_sub):
            raise ScaleSeparationError(
                "subtask ids collide under case folding; respelled ids are refused"
            )
        known = set(ids)
        for step in steps:
            unknown = [d for d in step.depends_on if d not in known]
            if unknown:
                raise ScaleSeparationError(
                    f"step {step.step_id!r} depends on unknown steps {unknown}"
                )
        _require_dependency_order(steps)

    def step(self, step_id: str) -> StepRecord:
        for step in self.steps:
            if step.step_id == step_id:
                return step
        raise ScaleSeparationError(f"unknown step_id {step_id!r}")


def _require_dependency_order(steps: Sequence[StepRecord]) -> None:
    position = {s.step_id: i for i, s in enumerate(steps)}
    for step in steps:
        for dep in step.depends_on:
            if position[dep] > position[step.step_id]:
                raise ScaleSeparationError(
                    f"step {step.step_id!r} runs before its dependency {dep!r}"
                )


@dataclass(frozen=True)
class ScalePolicy:
    """Declared floors per stratum and the stability bound.

    Every value is required: a gate with an undeclared floor is a
    gate that cannot fail, so there are no defaults to inherit.
    """

    step_floor: float
    subtask_floor: float
    trajectory_floor: float
    stability_bound: float

    def __post_init__(self) -> None:
        for name in ("step_floor", "subtask_floor", "trajectory_floor",
                     "stability_bound"):
            object.__setattr__(
                self, name, _check_score(name, getattr(self, name))
            )

    def floor_for(self, scale: Scale) -> float:
        if scale is Scale.STEP:
            return self.step_floor
        if scale is Scale.SUBTASK:
            return self.subtask_floor
        if scale is Scale.TRAJECTORY:
            return self.trajectory_floor
        raise ScaleSeparationError(f"unknown scale {scale!r}")


@dataclass(frozen=True)
class StratumResult:
    """One stratum of a report: score judged against its floor."""

    scale: Scale
    score: float
    floor: float
    count: int
    worst_id: str | None = None
    worst_score: float | None = None

    def __post_init__(self) -> None:
        if type(self.scale) is not Scale:
            raise ScaleSeparationError(f"scale must be a Scale, got {self.scale!r}")
        object.__setattr__(self, "score", _check_score("stratum score", self.score))
        object.__setattr__(self, "floor", _check_score("stratum floor", self.floor))
        if type(self.count) is not int or self.count < 1:
            raise ScaleSeparationError("stratum count must be a positive integer")
        if (self.worst_id is None) != (self.worst_score is None):
            raise ScaleSeparationError(
                "worst_id and worst_score are declared together or not at all"
            )
        if self.worst_id is not None:
            _check_id("worst_id", self.worst_id)
            object.__setattr__(
                self, "worst_score", _check_score("worst_score", self.worst_score)
            )

    @property
    def passed(self) -> bool:
        return self.score >= self.floor

    def to_dict(self) -> dict[str, object]:
        return {
            "scale": self.scale.value,
            "score": self.score,
            "floor": self.floor,
            "count": self.count,
            "worst_id": self.worst_id,
            "worst_score": self.worst_score,
            "passed": self.passed,
        }


@dataclass(frozen=True)
class StratifiedReport:
    """The three strata of one trace, fine to coarse.

    ``end_to_end_score`` is dashboard context only. It is carried
    so a reader can see the brittle global number beside the
    strata; no verdict in this module reads it.
    """

    trace_id: str
    strata: tuple[StratumResult, ...]
    end_to_end_score: float | None = None

    def __post_init__(self) -> None:
        _check_id("trace_id", self.trace_id)
        if type(self.strata) not in (tuple, list):
            raise ScaleSeparationError("strata must be a sequence of StratumResult")
        strata = tuple(self.strata)
        for entry in strata:
            if type(entry) is not StratumResult:
                raise ScaleSeparationError(
                    f"strata must be StratumResult values, got {entry!r}"
                )
        if tuple(s.scale for s in strata) != SCALES:
            raise ScaleSeparationError(
                "a stratified report carries exactly the step, subtask, and "
                "trajectory strata in that order; a partial report cannot gate"
            )
        object.__setattr__(self, "strata", strata)
        if self.end_to_end_score is not None:
            object.__setattr__(
                self,
                "end_to_end_score",
                _check_score("end_to_end_score", self.end_to_end_score),
            )

    def stratum(self, scale: Scale) -> StratumResult:
        for entry in self.strata:
            if entry.scale is scale:
                return entry
        raise ScaleSeparationError(f"report has no {scale!r} stratum")

    @property
    def all_strata_green(self) -> bool:
        return all(s.passed for s in self.strata)

    def to_dict(self) -> dict[str, object]:
        return {
            "trace_id": self.trace_id,
            "strata": [s.to_dict() for s in self.strata],
            "end_to_end_score_context_only": self.end_to_end_score,
            "all_strata_green": self.all_strata_green,
        }


def _mean(values: Sequence[float]) -> float:
    # Callers pass values in canonical (id-sorted) order, so the
    # floating-point sum is bit-identical under any benign reorder.
    return sum(values) / len(values)


def stratified_report(
    trace: TraceRecord,
    policy: ScalePolicy,
    expected_order: Sequence[str] | None = None,
) -> StratifiedReport:
    """Compute the three strata for a trace under a declared policy.

    ``expected_order``, when given, only feeds the positional
    end-to-end context score; it never enters a stratum.
    """
    if type(trace) is not TraceRecord:
        raise ScaleSeparationError(f"trace must be a TraceRecord, got {trace!r}")
    if type(policy) is not ScalePolicy:
        raise ScaleSeparationError(f"policy must be a ScalePolicy, got {policy!r}")
    by_id = sorted(trace.steps, key=lambda s: s.step_id)
    step_score = _mean([s.score for s in by_id])
    worst_step = min(by_id, key=lambda s: (s.score, s.step_id))

    subtask_steps: dict[str, list[StepRecord]] = {}
    for step in by_id:
        subtask_steps.setdefault(step.subtask_id, []).append(step)
    subtask_means = {
        subtask_id: _mean([s.score for s in members])
        for subtask_id, members in sorted(subtask_steps.items())
    }
    subtask_score = _mean(list(subtask_means.values()))
    worst_subtask_id, worst_subtask_score = min(
        subtask_means.items(), key=lambda item: (item[1], item[0])
    )

    strata = (
        StratumResult(
            scale=Scale.STEP,
            score=step_score,
            floor=policy.step_floor,
            count=len(by_id),
            worst_id=worst_step.step_id,
            worst_score=worst_step.score,
        ),
        StratumResult(
            scale=Scale.SUBTASK,
            score=subtask_score,
            floor=policy.subtask_floor,
            count=len(subtask_means),
            worst_id=worst_subtask_id,
            worst_score=worst_subtask_score,
        ),
        StratumResult(
            scale=Scale.TRAJECTORY,
            score=trace.outcome_score,
            floor=policy.trajectory_floor,
            count=1,
        ),
    )
    end_to_end = (
        positional_end_to_end_score(trace, expected_order)
        if expected_order is not None
        else None
    )
    return StratifiedReport(
        trace_id=trace.trace_id, strata=strata, end_to_end_score=end_to_end
    )


def verify_stratified_report(
    report: StratifiedReport,
    trace: TraceRecord,
    policy: ScalePolicy,
) -> bool:
    """Recompute the strata and compare exactly.

    A report is evidence only when it recomputes from the trace
    and policy it claims. The end-to-end context score is not
    verified here because it decides nothing.
    """
    if type(report) is not StratifiedReport:
        raise ScaleSeparationError(f"report must be a StratifiedReport, got {report!r}")
    recomputed = stratified_report(trace, policy)
    return report.trace_id == recomputed.trace_id and report.strata == recomputed.strata


def positional_end_to_end_score(
    trace: TraceRecord, expected_order: Sequence[str]
) -> float:
    """The brittle global baseline: longest-prefix order credit.

    Credit accrues only up to the first step that diverges from
    the expected order, the way exact-trajectory graders score.
    One benign swap of independent steps near the head collapses
    the number while capability is unchanged. This score is
    context for the stratified report; it cannot gate.
    """
    if type(trace) is not TraceRecord:
        raise ScaleSeparationError(f"trace must be a TraceRecord, got {trace!r}")
    if type(expected_order) not in (tuple, list):
        raise ScaleSeparationError("expected_order must be a sequence of step ids")
    expected = tuple(_check_id("expected_order entry", e) for e in expected_order)
    if sorted(expected) != sorted(s.step_id for s in trace.steps):
        raise ScaleSeparationError(
            "expected_order must be a permutation of the trace step ids"
        )
    prefix = 0
    for recorded, wanted in zip(trace.steps, expected, strict=True):
        if recorded.step_id != wanted:
            break
        prefix += 1
    return prefix / len(expected)


def reorder_trace(trace: TraceRecord, new_order: Sequence[str]) -> TraceRecord:
    """The same trace with steps in a new order.

    Refused when the new order is not a permutation of the step
    ids or when it runs a step before a declared dependency:
    that reorder is not benign, whatever it does to the scores.
    """
    if type(trace) is not TraceRecord:
        raise ScaleSeparationError(f"trace must be a TraceRecord, got {trace!r}")
    if type(new_order) not in (tuple, list):
        raise ScaleSeparationError("new_order must be a sequence of step ids")
    order = tuple(_check_id("new_order entry", e) for e in new_order)
    if sorted(order) != sorted(s.step_id for s in trace.steps):
        raise ScaleSeparationError("new_order must be a permutation of the step ids")
    by_id = {s.step_id: s for s in trace.steps}
    return TraceRecord(
        trace_id=trace.trace_id,
        steps=tuple(by_id[step_id] for step_id in order),
        outcome_score=trace.outcome_score,
    )


def _require_benign(original: TraceRecord, deformed: TraceRecord) -> None:
    """Refuse anything that is not a benign deformation.

    Same trace, same outcome, same steps by identity with the
    same subtask, score, and dependencies, and tool outputs equal
    up to whitespace. Order may differ; dependency order is
    already enforced by TraceRecord construction.
    """
    if deformed.trace_id != original.trace_id:
        raise ScaleSeparationError("deformed trace has a different trace_id")
    if deformed.outcome_score != original.outcome_score:
        raise ScaleSeparationError(
            "deformation changed the outcome score; that is a different "
            "result, not a benign deformation"
        )
    original_by_id = {s.step_id: s for s in original.steps}
    deformed_by_id = {s.step_id: s for s in deformed.steps}
    if set(original_by_id) != set(deformed_by_id):
        raise ScaleSeparationError("deformation changed the step identity set")
    for step_id, before in original_by_id.items():
        after = deformed_by_id[step_id]
        if (
            after.subtask_id != before.subtask_id
            or after.score != before.score
            or set(after.depends_on) != set(before.depends_on)
        ):
            raise ScaleSeparationError(
                f"deformation changed step {step_id!r} itself; only order "
                "and output whitespace may change"
            )
        if canonical_output(after.output) != canonical_output(before.output):
            raise ScaleSeparationError(
                f"deformation changed the output of step {step_id!r} beyond "
                "whitespace; that is a different result"
            )


@dataclass(frozen=True)
class StabilityResult:
    """Per-stratum movement under one benign deformation."""

    diffs: Mapping[Scale, float]
    bound: float

    def __post_init__(self) -> None:
        if type(self.diffs) is not dict and not isinstance(self.diffs, Mapping):
            raise ScaleSeparationError("diffs must be a mapping of Scale to diff")
        diffs = dict(self.diffs)
        if set(diffs) != set(SCALES):
            raise ScaleSeparationError(
                "stability diffs cover exactly the step, subtask, and "
                "trajectory strata"
            )
        for scale, diff in diffs.items():
            if type(scale) is not Scale:
                raise ScaleSeparationError(f"diff key must be a Scale, got {scale!r}")
            diffs[scale] = _check_score(f"stability diff for {scale.value}", diff)
        object.__setattr__(self, "diffs", MappingProxyType(diffs))
        object.__setattr__(self, "bound", _check_score("stability bound", self.bound))

    @property
    def max_diff(self) -> float:
        return max(self.diffs.values())

    @property
    def within_bound(self) -> bool:
        return self.max_diff <= self.bound

    def to_dict(self) -> dict[str, object]:
        return {
            "diffs": {scale.value: self.diffs[scale] for scale in SCALES},
            "max_diff": self.max_diff,
            "bound": self.bound,
            "within_bound": self.within_bound,
        }


def check_stability(
    original: TraceRecord, deformed: TraceRecord, policy: ScalePolicy
) -> StabilityResult:
    """Measure per-stratum movement under a benign deformation.

    A non-benign deformation is refused, never measured: the
    battery demonstrates stability, it does not absorb change.
    """
    if type(original) is not TraceRecord or type(deformed) is not TraceRecord:
        raise ScaleSeparationError("stability checks take TraceRecord values")
    if type(policy) is not ScalePolicy:
        raise ScaleSeparationError(f"policy must be a ScalePolicy, got {policy!r}")
    _require_benign(original, deformed)
    before = stratified_report(original, policy)
    after = stratified_report(deformed, policy)
    diffs = {
        scale: abs(before.stratum(scale).score - after.stratum(scale).score)
        for scale in SCALES
    }
    return StabilityResult(diffs=diffs, bound=policy.stability_bound)


@dataclass(frozen=True)
class ScaleGateResult:
    """The release-gate verdict over a stratified report.

    The result carries the trace, policy, and deformation battery
    it was computed from and recomputes its evidence at
    construction: a PASS assembled from invented strata or invented
    stability diffs does not construct.
    """

    report: StratifiedReport
    stability: tuple[StabilityResult, ...]
    verdict: ScaleVerdict
    reasons: tuple[str, ...]
    trace: TraceRecord
    policy: ScalePolicy
    deformed_traces: tuple[TraceRecord, ...] = ()

    def __post_init__(self) -> None:
        if type(self.report) is not StratifiedReport:
            raise ScaleSeparationError("report must be a StratifiedReport")
        if type(self.stability) not in (tuple, list):
            raise ScaleSeparationError("stability must be a sequence")
        stability = tuple(self.stability)
        for entry in stability:
            if type(entry) is not StabilityResult:
                raise ScaleSeparationError(
                    f"stability entries must be StabilityResult, got {entry!r}"
                )
        object.__setattr__(self, "stability", stability)
        if type(self.verdict) is not ScaleVerdict:
            raise ScaleSeparationError(f"verdict must be a ScaleVerdict, got {self.verdict!r}")
        if type(self.reasons) not in (tuple, list):
            raise ScaleSeparationError("reasons must be a sequence of strings")
        reasons = tuple(_check_text("reason", r) for r in self.reasons)
        if not reasons or any(not r.strip() for r in reasons):
            raise ScaleSeparationError("a gate verdict carries at least one reason")
        object.__setattr__(self, "reasons", reasons)
        if type(self.trace) is not TraceRecord:
            raise ScaleSeparationError("trace must be a TraceRecord")
        if type(self.policy) is not ScalePolicy:
            raise ScaleSeparationError("policy must be a ScalePolicy")
        if type(self.deformed_traces) not in (tuple, list):
            raise ScaleSeparationError("deformed_traces must be a sequence")
        deformed = tuple(self.deformed_traces)
        for deformed_entry in deformed:
            if type(deformed_entry) is not TraceRecord:
                raise ScaleSeparationError(
                    "deformed_traces must be TraceRecord values, "
                    f"got {deformed_entry!r}"
                )
        object.__setattr__(self, "deformed_traces", deformed)
        # Recompute the evidence from the carried inputs. The
        # end-to-end context score decides nothing and is the one
        # field not recomputed; strata and stability must match
        # exactly, and the verdict must be the one the evidence
        # derives.
        recomputed = stratified_report(self.trace, self.policy)
        if (
            self.report.trace_id != recomputed.trace_id
            or self.report.strata != recomputed.strata
        ):
            raise ScaleSeparationError(
                "report does not recompute from the carried trace and policy"
            )
        expected_stability = tuple(
            check_stability(self.trace, entry, self.policy) for entry in deformed
        )
        if stability != expected_stability:
            raise ScaleSeparationError(
                "stability results do not recompute from the carried "
                "deformation battery"
            )
        if not self.report.all_strata_green or not all(
            s.within_bound for s in stability
        ):
            derived = ScaleVerdict.FAIL
        elif not stability:
            derived = ScaleVerdict.UNKNOWN
        else:
            derived = ScaleVerdict.PASS
        if self.verdict is not derived:
            raise ScaleSeparationError(
                f"verdict {self.verdict.value} does not match the carried "
                f"evidence, which derives {derived.value}"
            )

    @property
    def max_stratum_diff(self) -> float | None:
        if not self.stability:
            return None
        return max(s.max_diff for s in self.stability)

    def to_dict(self) -> dict[str, object]:
        return {
            "schema_version": SCHEMA_VERSION,
            "verdict": self.verdict.value,
            "reasons": list(self.reasons),
            "report": self.report.to_dict(),
            "stability": [s.to_dict() for s in self.stability],
            "max_stratum_diff": self.max_stratum_diff,
        }


def check_release_gate(
    trace: TraceRecord,
    policy: ScalePolicy,
    deformed_traces: Sequence[TraceRecord] = (),
    expected_order: Sequence[str] | None = None,
) -> ScaleGateResult:
    """Gate a release on the stratified report, never the global.

    PASS requires every stratum at or above its declared floor
    and every benign deformation in the battery inside the
    declared stability bound. A red stratum or an out-of-bound
    deformation is FAIL. An empty deformation battery is UNKNOWN:
    stability was not measured, and unmeasured blocks.
    """
    if type(deformed_traces) not in (tuple, list):
        raise ScaleSeparationError("deformed_traces must be a sequence")
    report = stratified_report(trace, policy, expected_order=expected_order)
    stability = tuple(
        check_stability(trace, deformed, policy) for deformed in deformed_traces
    )
    reasons: list[str] = []
    failed = [s for s in report.strata if not s.passed]
    for stratum in failed:
        reasons.append(
            f"{stratum.scale.value} stratum {stratum.score:.4f} below "
            f"declared floor {stratum.floor:.4f}"
        )
    for index, result in enumerate(stability):
        if not result.within_bound:
            reasons.append(
                f"deformation {index} moved a stratum by "
                f"{result.max_diff:.4f}, beyond the declared bound "
                f"{result.bound:.4f}"
            )
    if reasons:
        return ScaleGateResult(
            report=report,
            stability=stability,
            verdict=ScaleVerdict.FAIL,
            reasons=tuple(reasons),
            trace=trace,
            policy=policy,
            deformed_traces=tuple(deformed_traces),
        )
    if not stability:
        return ScaleGateResult(
            report=report,
            stability=stability,
            verdict=ScaleVerdict.UNKNOWN,
            trace=trace,
            policy=policy,
            deformed_traces=tuple(deformed_traces),
            reasons=(
                (
                    "no benign deformation battery supplied; per-stratum "
                    "stability is unmeasured and unmeasured cannot gate"
                ),
            ),
        )
    return ScaleGateResult(
        report=report,
        stability=stability,
        verdict=ScaleVerdict.PASS,
        trace=trace,
        policy=policy,
        deformed_traces=tuple(deformed_traces),
        reasons=(
            (
                "every stratum at or above its declared floor and every "
                "benign deformation inside the declared stability bound"
            ),
        ),
    )


# --- JSON case boundary -------------------------------------------------
#
# The recorded-case format mirrors the other gate commands. The
# boundary is exact: duplicate keys, unknown keys, wrong types,
# and casing variants are refused, and a case carrying only an
# end-to-end score is refused by name.


@dataclass(frozen=True)
class ScaleSeparationCase:
    """A recorded gate case: trace, policy, deformation battery."""

    trace: TraceRecord
    policy: ScalePolicy
    deformed_traces: tuple[TraceRecord, ...] = ()
    expected_order: tuple[str, ...] | None = None

    def run(self) -> ScaleGateResult:
        return check_release_gate(
            self.trace,
            self.policy,
            deformed_traces=self.deformed_traces,
            expected_order=self.expected_order,
        )


def _reject_duplicate_keys(pairs: list[tuple[str, object]]) -> dict[str, object]:
    result: dict[str, object] = {}
    for key, value in pairs:
        if key in result:
            raise ScaleSeparationError(f"duplicate key {key!r} in case JSON")
        result[key] = value
    return result


def _exact_keys(where: str, value: object, required: set[str],
                optional: AbstractSet[str] = frozenset()) -> dict[str, object]:
    if type(value) is not dict:
        raise ScaleSeparationError(f"{where} must be a JSON object")
    keys = set(value)
    missing = required - keys
    unknown = keys - required - set(optional)
    if missing:
        raise ScaleSeparationError(f"{where} is missing keys {sorted(missing)}")
    if unknown:
        raise ScaleSeparationError(f"{where} has unknown keys {sorted(unknown)}")
    return value


def _step_from_json(value: object) -> StepRecord:
    data = _exact_keys(
        "step", value,
        {"step_id", "subtask_id", "score"},
        {"depends_on", "output"},
    )
    depends_on = data.get("depends_on", [])
    if type(depends_on) is not list:
        raise ScaleSeparationError("step depends_on must be a JSON array")
    return StepRecord(
        step_id=_check_id("step_id", data["step_id"]),
        subtask_id=_check_id("subtask_id", data["subtask_id"]),
        score=_check_score("step score", data["score"]),
        depends_on=tuple(_check_id("depends_on entry", d) for d in depends_on),
        output=_check_text("output", data.get("output", "")),
    )


def _trace_from_json(value: object) -> TraceRecord:
    data = _exact_keys(
        "trace", value, {"trace_id", "steps", "outcome_score"}
    )
    if type(data["steps"]) is not list:
        raise ScaleSeparationError("trace steps must be a JSON array")
    return TraceRecord(
        trace_id=_check_id("trace_id", data["trace_id"]),
        steps=tuple(_step_from_json(s) for s in data["steps"]),
        outcome_score=_check_score("outcome_score", data["outcome_score"]),
    )


def _policy_from_json(value: object) -> ScalePolicy:
    data = _exact_keys(
        "policy", value,
        {"step_floor", "subtask_floor", "trajectory_floor", "stability_bound"},
    )
    return ScalePolicy(
        step_floor=_check_score("step_floor", data["step_floor"]),
        subtask_floor=_check_score("subtask_floor", data["subtask_floor"]),
        trajectory_floor=_check_score("trajectory_floor", data["trajectory_floor"]),
        stability_bound=_check_score("stability_bound", data["stability_bound"]),
    )


def _deformation_from_json(trace: TraceRecord, value: object) -> TraceRecord:
    """One battery entry: a reorder and/or whitespace reflow.

    ``order`` permutes the steps; ``outputs`` replaces recorded
    outputs (the benign check refuses anything beyond whitespace).
    """
    data = _exact_keys("deformation", value, set(), {"order", "outputs"})
    if not data:
        raise ScaleSeparationError(
            "a deformation declares an order, outputs, or both"
        )
    deformed = trace
    if "order" in data:
        if type(data["order"]) is not list:
            raise ScaleSeparationError("deformation order must be a JSON array")
        deformed = reorder_trace(
            deformed, tuple(_check_id("order entry", e) for e in data["order"])
        )
    if "outputs" in data:
        if type(data["outputs"]) is not dict:
            raise ScaleSeparationError("deformation outputs must be a JSON object")
        replacements = {
            _check_id("outputs key", k): _check_text("outputs value", v)
            for k, v in data["outputs"].items()
        }
        unknown = set(replacements) - {s.step_id for s in deformed.steps}
        if unknown:
            raise ScaleSeparationError(
                f"deformation outputs name unknown steps {sorted(unknown)}"
            )
        deformed = TraceRecord(
            trace_id=deformed.trace_id,
            steps=tuple(
                StepRecord(
                    step_id=s.step_id,
                    subtask_id=s.subtask_id,
                    score=s.score,
                    depends_on=s.depends_on,
                    output=replacements.get(s.step_id, s.output),
                )
                for s in deformed.steps
            ),
            outcome_score=deformed.outcome_score,
        )
    # Refuse a non-benign battery entry at load, not at gate time.
    _require_benign(trace, deformed)
    return deformed


def case_from_json(text: str) -> ScaleSeparationCase:
    """Parse a recorded scale-separation gate case."""
    _check_text("case JSON", text)
    try:
        data = json.loads(text, object_pairs_hook=_reject_duplicate_keys)
    except json.JSONDecodeError as exc:
        raise ScaleSeparationError(f"case is not valid JSON: {exc}") from None
    if type(data) is dict and "trace" not in data and (
        "end_to_end_score" in data or "score" in data
    ):
        raise ScaleSeparationError(
            "an end-to-end-only score cannot gate a release; supply the "
            "trace and policy so the gate reads the stratified report"
        )
    case = _exact_keys(
        "case", data, {"trace", "policy"}, {"deformations", "expected_order"}
    )
    trace = _trace_from_json(case["trace"])
    policy = _policy_from_json(case["policy"])
    deformations = case.get("deformations", [])
    if type(deformations) is not list:
        raise ScaleSeparationError("deformations must be a JSON array")
    deformed = tuple(_deformation_from_json(trace, d) for d in deformations)
    expected_order: tuple[str, ...] | None = None
    if "expected_order" in case:
        if type(case["expected_order"]) is not list:
            raise ScaleSeparationError("expected_order must be a JSON array")
        expected_order = tuple(
            _check_id("expected_order entry", e) for e in case["expected_order"]
        )
        # Validate the permutation at load so a bad case fails here.
        positional_end_to_end_score(trace, expected_order)
    return ScaleSeparationCase(
        trace=trace,
        policy=policy,
        deformed_traces=deformed,
        expected_order=expected_order,
    )


def render_gate_summary(result: ScaleGateResult) -> str:
    """Human-readable gate summary; strata first, global last."""
    if type(result) is not ScaleGateResult:
        raise ScaleSeparationError(f"result must be a ScaleGateResult, got {result!r}")
    lines = [f"scale-separated gate: {result.verdict.value}"]
    for stratum in result.report.strata:
        mark = "ok" if stratum.passed else "BREACH"
        worst = ""
        if stratum.worst_id is not None and stratum.worst_score is not None:
            worst = f" worst {stratum.worst_id} {stratum.worst_score:.4f}"
        lines.append(
            f"  [{mark}] {stratum.scale.value} {stratum.score:.4f} "
            f"(floor {stratum.floor:.4f}, n={stratum.count}){worst}"
        )
    if result.stability:
        lines.append(
            f"  stability: {len(result.stability)} benign deformation(s), "
            f"max stratum diff {result.max_stratum_diff:.4f}"
        )
    else:
        lines.append("  stability: unmeasured (no deformation battery)")
    if result.report.end_to_end_score is not None:
        lines.append(
            "  end-to-end score (context only, never gates): "
            f"{result.report.end_to_end_score:.4f}"
        )
    for reason in result.reasons:
        lines.append(f"  reason: {reason}")
    return "\n".join(lines)
