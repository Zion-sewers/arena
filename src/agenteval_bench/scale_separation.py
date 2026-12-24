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
when it preserves every step's identity, subtask, and
dependencies, keeps dependency order, and changes tool outputs at
most by whitespace. The deformed trace carries re-judged scores:
the same trace, presented differently, judged again. Score
movement under a benign presentation change is exactly what the
battery measures, and movement beyond the declared bound fails
the gate. Anything that changes the trace itself (identity,
subtask, dependencies, output content) is refused as a
deformation, so a different result cannot be laundered into the
battery. The battery must exercise both deformation classes, an
independent-step reorder and a whitespace reflow; an identity
entry exercises neither. Stability that was never measured is
UNKNOWN, and UNKNOWN blocks exactly like FAIL.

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


class DeformationKind(Enum):
    REORDER = "reorder"
    WHITESPACE = "whitespace"


# Both classes must be exercised before stability counts as
# measured; one class says nothing about the other.
DEFORMATION_KINDS: tuple[DeformationKind, ...] = (
    DeformationKind.REORDER,
    DeformationKind.WHITESPACE,
)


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
    if type(value) is int and not 0 <= value <= 1:
        raise ScaleSeparationError(f"{name} must be in [0, 1], got {value!r}")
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
    # Identity of the judgment that produced these scores. A
    # deformed trace counts as re-judged only when its judgment
    # identity differs from the original's: copied scores carry
    # the original identity and measure nothing.
    judgment_id: str = ""

    def __post_init__(self) -> None:
        _check_id("trace_id", self.trace_id)
        if self.judgment_id:
            _check_id("judgment_id", self.judgment_id)
        elif type(self.judgment_id) is not str:
            raise ScaleSeparationError(
                f"judgment_id must be a string, got {self.judgment_id!r}"
            )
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
    # Worst-member floors: a stratum mean can stay green while one
    # member collapses (nine subtasks at 1.0, one at 0.0). The
    # worst step and worst subtask are gated separately, against
    # floors the caller declares for exactly that tolerance.
    worst_step_floor: float
    worst_subtask_floor: float

    def __post_init__(self) -> None:
        for name in ("step_floor", "subtask_floor", "trajectory_floor",
                     "stability_bound", "worst_step_floor",
                     "worst_subtask_floor"):
            object.__setattr__(
                self, name, _check_score(name, getattr(self, name))
            )



@dataclass(frozen=True)
class StratumResult:
    """One stratum of a report: score judged against its floor."""

    scale: Scale
    score: float
    floor: float
    count: int
    worst_id: str | None = None
    worst_score: float | None = None
    worst_floor: float | None = None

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
        if self.worst_floor is not None:
            if self.worst_id is None:
                raise ScaleSeparationError(
                    "worst_floor without a worst member gates nothing"
                )
            object.__setattr__(
                self, "worst_floor", _check_score("worst_floor", self.worst_floor)
            )

    @property
    def passed(self) -> bool:
        if self.score < self.floor:
            return False
        if self.worst_floor is not None:
            assert self.worst_score is not None
            return self.worst_score >= self.worst_floor
        return True

    def to_dict(self) -> dict[str, object]:
        return {
            "scale": self.scale.value,
            "score": self.score,
            "floor": self.floor,
            "count": self.count,
            "worst_id": self.worst_id,
            "worst_score": self.worst_score,
            "worst_floor": self.worst_floor,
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
            worst_floor=policy.worst_step_floor,
        ),
        StratumResult(
            scale=Scale.SUBTASK,
            score=subtask_score,
            floor=policy.subtask_floor,
            count=len(subtask_means),
            worst_id=worst_subtask_id,
            worst_score=worst_subtask_score,
            worst_floor=policy.worst_subtask_floor,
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
    expected_order: Sequence[str] | None = None,
) -> bool:
    """Recompute the strata and compare exactly.

    A report is evidence only when it recomputes from the trace
    and policy it claims. A carried end-to-end context score must
    also recompute from the expected order; without the order it
    is unverifiable and the report does not verify.
    """
    if type(report) is not StratifiedReport:
        raise ScaleSeparationError(f"report must be a StratifiedReport, got {report!r}")
    recomputed = stratified_report(trace, policy)
    if report.trace_id != recomputed.trace_id or report.strata != recomputed.strata:
        return False
    if report.end_to_end_score is None:
        return True
    if expected_order is None:
        return False
    return report.end_to_end_score == positional_end_to_end_score(
        trace, expected_order
    )


def positional_end_to_end_score(
    trace: TraceRecord, expected_order: Sequence[str]
) -> float:
    """The brittle global baseline: longest-prefix order credit.

    Credit accrues only up to the first step that diverges from
    the expected order: a first-divergence, prefix-credit grader,
    the presentation-sensitive end of the trajectory-grader
    family (exact-match graders are binary; per-position and
    edit-distance graders move less). It is a worst-case baseline
    for what a global number can do under a benign presentation
    change, not a claim about a typical judge. One benign swap of
    independent steps near the head collapses the number while
    capability is unchanged. This score is context for the
    stratified report; it cannot gate.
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
        judgment_id=trace.judgment_id,
    )


def rejudge_trace(
    trace: TraceRecord,
    judgment_id: str,
    scores: Mapping[str, float],
    outcome_score: float,
) -> TraceRecord:
    """Record a fresh judgment of the same trace presentation.

    The score set must be complete: every step named exactly
    once. A partial set would record the unlisted steps as
    unmoved by omission, which is absence dressed as measurement.
    The new judgment identity is what separates a measured
    re-judgment from copied scores.
    """
    if type(trace) is not TraceRecord:
        raise ScaleSeparationError(f"trace must be a TraceRecord, got {trace!r}")
    _check_id("judgment_id", judgment_id)
    if judgment_id == trace.judgment_id:
        raise ScaleSeparationError(
            "a re-judgment carries a new judgment_id; the original "
            "identity records copied scores, not a second judgment"
        )
    if not isinstance(scores, Mapping):
        raise ScaleSeparationError("scores must be a mapping of step id to score")
    recorded = {
        _check_id("scores key", k): _check_score("scores value", v)
        for k, v in scores.items()
    }
    if set(recorded) != {step.step_id for step in trace.steps}:
        raise ScaleSeparationError(
            "re-judged scores must name every step exactly once; "
            f"got {sorted(recorded)}"
        )
    return TraceRecord(
        trace_id=trace.trace_id,
        steps=tuple(
            StepRecord(
                step_id=step.step_id,
                subtask_id=step.subtask_id,
                score=recorded[step.step_id],
                depends_on=step.depends_on,
                output=step.output,
            )
            for step in trace.steps
        ),
        outcome_score=_check_score("outcome_score", outcome_score),
        judgment_id=judgment_id,
    )


def _require_benign(original: TraceRecord, deformed: TraceRecord) -> None:
    """Refuse anything that is not a benign deformation.

    Same trace, same steps by identity with the same subtask and
    dependencies, and tool outputs equal up to whitespace. Order
    may differ; dependency order is already enforced by
    TraceRecord construction. Scores may differ: the deformed
    trace is the same trace judged again under the new
    presentation, and score movement is what the battery
    measures.
    """
    if deformed.trace_id != original.trace_id:
        raise ScaleSeparationError("deformed trace has a different trace_id")
    original_by_id = {s.step_id: s for s in original.steps}
    deformed_by_id = {s.step_id: s for s in deformed.steps}
    if set(original_by_id) != set(deformed_by_id):
        raise ScaleSeparationError("deformation changed the step identity set")
    for step_id, before in original_by_id.items():
        after = deformed_by_id[step_id]
        if (
            after.subtask_id != before.subtask_id
            or set(after.depends_on) != set(before.depends_on)
        ):
            raise ScaleSeparationError(
                f"deformation changed step {step_id!r} itself; only order, "
                "output whitespace, and re-judged scores may change"
            )
        if canonical_output(after.output) != canonical_output(before.output):
            raise ScaleSeparationError(
                f"deformation changed the output of step {step_id!r} beyond "
                "whitespace; that is a different result"
            )


def deformation_kinds(
    original: TraceRecord, deformed: TraceRecord
) -> tuple[DeformationKind, ...]:
    """Which deformation classes an entry actually exercises.

    Derived from the difference itself, never declared: a reorder
    is a different step order, a whitespace deformation is a raw
    output that differs while canonicalizing equal. An identity
    entry exercises neither class.
    """
    if type(original) is not TraceRecord or type(deformed) is not TraceRecord:
        raise ScaleSeparationError("deformation kinds take TraceRecord values")
    _require_benign(original, deformed)
    kinds: list[DeformationKind] = []
    if [s.step_id for s in deformed.steps] != [s.step_id for s in original.steps]:
        kinds.append(DeformationKind.REORDER)
    original_by_id = {s.step_id: s for s in original.steps}
    if any(
        s.output != original_by_id[s.step_id].output
        and canonical_output(s.output)
        for s in deformed.steps
    ):
        # A whitespace change on empty output presents no content
        # differently; it exercises nothing.
        kinds.append(DeformationKind.WHITESPACE)
    return tuple(kinds)


@dataclass(frozen=True)
class StabilityResult:
    """Per-stratum movement under one benign deformation."""

    diffs: Mapping[Scale, float]
    bound: float
    kinds: tuple[DeformationKind, ...] = ()
    # Movement below the mean: worst step, worst subtask, and the
    # largest single-step movement. Mean-only diffs let one
    # collapsed member, or two members swapping scores, dilute
    # or cancel into a green bound.
    worst_step_diff: float = 0.0
    worst_subtask_diff: float = 0.0
    max_member_diff: float = 0.0
    deformed_green: bool = True
    # True only when the deformed trace carries a different
    # judgment identity than the original: a second judgment was
    # recorded, not the first one copied.
    measured: bool = False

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
        if type(self.kinds) not in (tuple, list):
            raise ScaleSeparationError("kinds must be a sequence of DeformationKind")
        kinds = tuple(self.kinds)
        for kind in kinds:
            if type(kind) is not DeformationKind:
                raise ScaleSeparationError(
                    f"kinds must be DeformationKind values, got {kind!r}"
                )
        if len(set(kinds)) != len(kinds):
            raise ScaleSeparationError("duplicate deformation kind")
        object.__setattr__(self, "kinds", kinds)
        for name in ("worst_step_diff", "worst_subtask_diff", "max_member_diff"):
            object.__setattr__(
                self, name, _check_score(name, getattr(self, name))
            )
        for name in ("deformed_green", "measured"):
            if type(getattr(self, name)) is not bool:
                raise ScaleSeparationError(f"{name} must be a boolean")

    @property
    def max_diff(self) -> float:
        return max(
            *self.diffs.values(),
            self.worst_step_diff,
            self.worst_subtask_diff,
            self.max_member_diff,
        )

    @property
    def within_bound(self) -> bool:
        return self.max_diff <= self.bound and self.deformed_green

    def to_dict(self) -> dict[str, object]:
        return {
            "diffs": {scale.value: self.diffs[scale] for scale in SCALES},
            "max_diff": self.max_diff,
            "bound": self.bound,
            "within_bound": self.within_bound,
            "kinds": [kind.value for kind in self.kinds],
            "worst_step_diff": self.worst_step_diff,
            "worst_subtask_diff": self.worst_subtask_diff,
            "max_member_diff": self.max_member_diff,
            "deformed_green": self.deformed_green,
            "measured": self.measured,
        }


def check_stability(
    original: TraceRecord, deformed: TraceRecord, policy: ScalePolicy
) -> StabilityResult:
    """Measure per-stratum movement under a benign deformation.

    A non-benign deformation is refused, never measured. A benign
    one is measured with its re-judged scores, so movement beyond
    the bound is a real, reachable outcome.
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

    def worst_diff(scale: Scale) -> float:
        before_worst = before.stratum(scale).worst_score
        after_worst = after.stratum(scale).worst_score
        assert before_worst is not None and after_worst is not None
        return abs(before_worst - after_worst)

    original_by_id = {s.step_id: s for s in original.steps}
    return StabilityResult(
        diffs=diffs,
        bound=policy.stability_bound,
        kinds=deformation_kinds(original, deformed),
        worst_step_diff=worst_diff(Scale.STEP),
        worst_subtask_diff=worst_diff(Scale.SUBTASK),
        max_member_diff=max(
            abs(s.score - original_by_id[s.step_id].score)
            for s in deformed.steps
        ),
        deformed_green=after.all_strata_green,
        measured=bool(deformed.judgment_id)
        and deformed.judgment_id != original.judgment_id,
    )


def _coarsening_is_identity(trace: TraceRecord) -> bool:
    """True when subtask coarsening cannot differ from step mean.

    One subtask, or every subtask a singleton, makes the subtask
    stratum the step stratum under another name; scale separation
    was not exercised whatever the numbers say.
    """
    sizes: dict[str, int] = {}
    for step in trace.steps:
        sizes[step.subtask_id] = sizes.get(step.subtask_id, 0) + 1
    return len(sizes) < 2 or max(sizes.values()) < 2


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
    expected_order: tuple[str, ...] | None = None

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
        if self.expected_order is not None:
            if type(self.expected_order) not in (tuple, list):
                raise ScaleSeparationError("expected_order must be a sequence")
            object.__setattr__(
                self, "expected_order", tuple(self.expected_order)
            )
        if self.report.end_to_end_score is not None and (
            self.expected_order is None
            or self.report.end_to_end_score
            != positional_end_to_end_score(self.trace, self.expected_order)
        ):
            raise ScaleSeparationError(
                "end-to-end context score does not recompute from the "
                "carried trace and expected order"
            )
        expected_stability = tuple(
            check_stability(self.trace, entry, self.policy) for entry in deformed
        )
        if stability != expected_stability:
            raise ScaleSeparationError(
                "stability results do not recompute from the carried "
                "deformation battery"
            )
        exercised = {
            kind
            for entry in stability
            if entry.measured
            for kind in entry.kinds
        }
        if not self.report.all_strata_green or not all(
            s.within_bound for s in stability
        ):
            derived = ScaleVerdict.FAIL
        elif exercised != set(DEFORMATION_KINDS) or _coarsening_is_identity(
            self.trace
        ):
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
    (worst member included), every benign deformation in the
    battery inside the declared stability bound, and both
    deformation classes exercised. A red stratum or an
    out-of-bound deformation is FAIL. A battery missing a class
    is UNKNOWN: that stability was not measured, and unmeasured
    blocks.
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
        if stratum.score < stratum.floor:
            reasons.append(
                f"{stratum.scale.value} stratum {stratum.score:.4f} below "
                f"declared floor {stratum.floor:.4f}"
            )
        if (
            stratum.worst_floor is not None
            and stratum.worst_score is not None
            and stratum.worst_score < stratum.worst_floor
        ):
            reasons.append(
                f"{stratum.scale.value} worst member {stratum.worst_id} "
                f"{stratum.worst_score:.4f} below declared worst floor "
                f"{stratum.worst_floor:.4f}"
            )
    for index, result in enumerate(stability):
        if result.max_diff > result.bound:
            reasons.append(
                f"deformation {index} moved a stratum or member by "
                f"{result.max_diff:.4f}, beyond the declared bound "
                f"{result.bound:.4f}"
            )
        if not result.deformed_green:
            reasons.append(
                f"deformation {index} left a stratum below its declared "
                "floor under re-judgment"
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
            expected_order=(
                tuple(expected_order) if expected_order is not None else None
            ),
        )
    exercised = {
        kind for entry in stability if entry.measured for kind in entry.kinds
    }
    if exercised != set(DEFORMATION_KINDS) or _coarsening_is_identity(trace):
        if _coarsening_is_identity(trace):
            unknown_reason = (
                "subtask coarsening is the identity on this trace (one "
                "subtask, or every subtask a singleton); scale "
                "separation was not exercised"
            )
        else:
            missing = sorted(
                kind.value
                for kind in DEFORMATION_KINDS
                if kind not in exercised
            )
            unknown_reason = (
                "deformation battery does not exercise "
                + ", ".join(missing)
                + " under a recorded re-judgment; that stability is "
                "unmeasured and unmeasured cannot gate"
            )
        return ScaleGateResult(
            report=report,
            stability=stability,
            verdict=ScaleVerdict.UNKNOWN,
            trace=trace,
            policy=policy,
            deformed_traces=tuple(deformed_traces),
            expected_order=(
                tuple(expected_order) if expected_order is not None else None
            ),
            reasons=(unknown_reason,),
        )
    return ScaleGateResult(
        report=report,
        stability=stability,
        verdict=ScaleVerdict.PASS,
        trace=trace,
        policy=policy,
        deformed_traces=tuple(deformed_traces),
        expected_order=(
            tuple(expected_order) if expected_order is not None else None
        ),
        reasons=(
            (
                "every stratum at or above its declared floor and every "
                "benign deformation, both classes exercised, inside the "
                "declared stability bound"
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

    def __post_init__(self) -> None:
        if type(self.trace) is not TraceRecord:
            raise ScaleSeparationError("trace must be a TraceRecord")
        if type(self.policy) is not ScalePolicy:
            raise ScaleSeparationError("policy must be a ScalePolicy")
        if type(self.deformed_traces) not in (tuple, list):
            raise ScaleSeparationError("deformed_traces must be a sequence")
        deformed = tuple(self.deformed_traces)
        for entry in deformed:
            if type(entry) is not TraceRecord:
                raise ScaleSeparationError(
                    f"deformed_traces must be TraceRecord values, got {entry!r}"
                )
            _require_benign(self.trace, entry)
        object.__setattr__(self, "deformed_traces", deformed)
        if self.expected_order is not None:
            if type(self.expected_order) not in (tuple, list):
                raise ScaleSeparationError("expected_order must be a sequence")
            object.__setattr__(
                self,
                "expected_order",
                tuple(
                    _check_id("expected_order entry", e)
                    for e in self.expected_order
                ),
            )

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
        "trace", value, {"trace_id", "steps", "outcome_score"},
        {"judgment_id"},
    )
    if type(data["steps"]) is not list:
        raise ScaleSeparationError("trace steps must be a JSON array")
    return TraceRecord(
        trace_id=_check_id("trace_id", data["trace_id"]),
        steps=tuple(_step_from_json(s) for s in data["steps"]),
        outcome_score=_check_score("outcome_score", data["outcome_score"]),
        judgment_id=(
            _check_id("judgment_id", data["judgment_id"])
            if "judgment_id" in data
            else ""
        ),
    )


def _policy_from_json(value: object) -> ScalePolicy:
    data = _exact_keys(
        "policy", value,
        {"step_floor", "subtask_floor", "trajectory_floor", "stability_bound",
         "worst_step_floor", "worst_subtask_floor"},
    )
    return ScalePolicy(
        step_floor=_check_score("step_floor", data["step_floor"]),
        subtask_floor=_check_score("subtask_floor", data["subtask_floor"]),
        trajectory_floor=_check_score("trajectory_floor", data["trajectory_floor"]),
        stability_bound=_check_score("stability_bound", data["stability_bound"]),
        worst_step_floor=_check_score(
            "worst_step_floor", data["worst_step_floor"]
        ),
        worst_subtask_floor=_check_score(
            "worst_subtask_floor", data["worst_subtask_floor"]
        ),
    )


def _deformation_from_json(trace: TraceRecord, value: object) -> TraceRecord:
    """One battery entry: a reorder and/or whitespace reflow.

    ``order`` permutes the steps; ``outputs`` replaces recorded
    outputs (the benign check refuses anything beyond
    whitespace); ``judgment_id``, a complete ``scores`` map, and
    ``outcome_score`` carry the re-judgment under the new
    presentation, which is the movement the battery measures.
    All three are required: omitted scores would record the
    original judgment as its own re-judgment.
    """
    data = _exact_keys(
        "deformation", value,
        {"judgment_id", "scores", "outcome_score"},
        {"order", "outputs"},
    )
    if not ({"order", "outputs"} & set(data)):
        raise ScaleSeparationError(
            "a deformation declares an order, outputs, or both; "
            "re-judged scores alone deform nothing"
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
            judgment_id=deformed.judgment_id,
        )
    if type(data["scores"]) is not dict:
        raise ScaleSeparationError("deformation scores must be a JSON object")
    scores = {
        _check_id("scores key", k): _check_score("scores value", v)
        for k, v in data["scores"].items()
    }
    if set(scores) != {s.step_id for s in deformed.steps}:
        raise ScaleSeparationError(
            "deformation scores must name every step exactly once; "
            "an omitted step would record the original judgment as "
            "its own re-judgment"
        )
    deformed = rejudge_trace(
        deformed,
        _check_id("judgment_id", data["judgment_id"]),
        scores,
        _check_score("outcome_score", data["outcome_score"]),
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
            if stratum.worst_floor is not None:
                worst += f" (worst floor {stratum.worst_floor:.4f})"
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
