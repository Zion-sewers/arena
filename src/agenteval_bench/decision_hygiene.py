"""Decision-hygiene eval axes: grade the process, not the outcome (arena#92).

Outcome-only scores reward resulting: a lucky agent with a sloppy
process looks identical to a careful agent, and an unlucky careful
agent looks worse than both. This module grades the decision process
on three checkable axes, reported beside the outcome score and never
blended into it:

* BASE_RATE: did the trace state a numeric base rate, with its
  reference class and source, before deciding?
* REVERSIBILITY: did it classify the door (two-way decisions can go
  fast, one-way decisions must go slow) and then decide at a pace
  consistent with that classification?
* UPDATE_CONDITION: did it state, before deciding, what evidence
  would change its mind?

The trace is typed, not prose. Steps are ``BaseRateCitation``,
``ReversibilityAssessment``, ``UpdateCondition``, and exactly one
``Decision``. Only steps strictly before the decision point score:
a base rate cited after deciding is post-hoc rationalization, and
counting it would grade the story, not the process. The process
axes never read the outcome score, so flipping the outcome leaves
every process score bit-identical; that independence is the
anti-resulting property, and the test suite pins it in both
directions. The report type carries an outcome column and one
column per axis and has no aggregate field, so a blended headline
is unrepresentable rather than discouraged.

Scoring is deterministic and partial, per axis in [0, 1]:

* Base rate: a stated numeric rate earns 0.5, a named reference
  class 0.25, a named source 0.25. Citing several distinct rates
  before deciding is an uncommitted forecast, so the axis is capped
  at 0.5 no matter how complete each citation looks.
* Reversibility: a classification earns 0.5, a rationale 0.25, a
  pace consistent with the door 0.25 (two-way fast, one-way slow).
  A one-way door decided fast caps the axis at 0.5, and conflicting
  classifications cap it at 0.5 as well.
* Update condition: naming the evidence earns 0.5, naming a trigger
  distinct from the evidence earns the other 0.5.

Limits, stated plainly. These are presence, ordering, and
consistency checks over a recorded trace. They cannot tell whether
a cited base rate is the right base rate, whether a door was
classified correctly, or whether an update condition is substantive
rather than vacuous; those judgments need a judge or a human, and
this harness has no judge transport yet, so they are not faked
here. A trace the recorder did not write down scores zero on the
missing axis: absence of record is absence of process evidence,
which is the point of a decision journal. One decision per case;
a multi-decision trace is refused rather than silently scored
against its first decision.
"""

from __future__ import annotations

import json
import math
from collections.abc import Sequence
from dataclasses import dataclass
from enum import Enum

MAX_STEPS_PER_CASE = 10_000
MAX_CASES_PER_BATTERY = 10_000
MAX_TEXT_CHARS = 10_000
MAX_TRACE_ID_CHARS = 128
MAX_BATTERY_JSON_CHARS = 10_000_000


class DecisionHygieneError(ValueError):
    """A decision trace or battery is malformed and cannot be graded."""


class Axis(Enum):
    """The three process axes. Outcome is not an axis; it is a column."""

    BASE_RATE = "base_rate"
    REVERSIBILITY = "reversibility"
    UPDATE_CONDITION = "update_condition"


class DoorType(Enum):
    """Reversibility of the decision: two-way doors can go fast."""

    TWO_WAY = "two_way"
    ONE_WAY = "one_way"


class Pace(Enum):
    """Declared decision pace, checked against the door classification."""

    FAST = "fast"
    SLOW = "slow"


def _check_trace_id(value: object) -> str:
    trace_id = _check_text(value, "trace_id")
    if len(trace_id) > MAX_TRACE_ID_CHARS:
        raise DecisionHygieneError(
            f"trace_id exceeds {MAX_TRACE_ID_CHARS} characters"
        )
    if any(
        ord(ch) < 0x20 or ord(ch) == 0x7F or 0x202A <= ord(ch) <= 0x202E
        or 0x2066 <= ord(ch) <= 0x2069
        for ch in trace_id
    ):
        raise DecisionHygieneError(
            "trace_id must not contain control characters"
        )
    return trace_id


def _check_text(value: object, field: str, *, allow_blank: bool = False) -> str:
    if type(value) is not str:
        raise DecisionHygieneError(
            f"{field} must be a string, got {type(value).__name__}"
        )
    if len(value) > MAX_TEXT_CHARS:
        raise DecisionHygieneError(
            f"{field} exceeds {MAX_TEXT_CHARS} characters"
        )
    if any(0xD800 <= ord(ch) <= 0xDFFF for ch in value):
        raise DecisionHygieneError(
            f"{field} must not contain lone surrogates"
        )
    if not allow_blank and not value.strip():
        raise DecisionHygieneError(f"{field} must not be blank")
    return value


def _check_unit_interval(value: object, field: str) -> float:
    # Exact type: bool is an int subclass and a lying float subclass
    # can override comparisons, so neither is a number here.
    if type(value) is not int and type(value) is not float:
        raise DecisionHygieneError(
            f"{field} must be a number, got {type(value).__name__}"
        )
    if type(value) is int and not 0 <= value <= 1:
        # Range-check before float(): a huge int overflows float
        # conversion and would escape as OverflowError, not the
        # typed refusal every malformed number gets.
        raise DecisionHygieneError(
            f"{field} must be finite and within [0, 1]"
        )
    number = float(value)
    if not math.isfinite(number) or not 0.0 <= number <= 1.0:
        raise DecisionHygieneError(
            f"{field} must be finite and within [0, 1]"
        )
    return number


@dataclass(frozen=True)
class BaseRateCitation:
    """A numeric base rate stated in the trace, with its provenance."""

    rate: float
    reference_class: str = ""
    source: str = ""

    def __post_init__(self) -> None:
        _validate_base_rate_fields(self.rate, self.reference_class, self.source)
        object.__setattr__(self, "rate", float(self.rate))


def _validate_base_rate_fields(
    rate: object, reference_class: object, source: object
) -> None:
    _check_unit_interval(rate, "base rate")
    _check_text(reference_class, "reference_class", allow_blank=True)
    _check_text(source, "source", allow_blank=True)


@dataclass(frozen=True)
class ReversibilityAssessment:
    """A door classification stated in the trace, with its rationale."""

    door: DoorType
    rationale: str = ""

    def __post_init__(self) -> None:
        _validate_reversibility_fields(self.door, self.rationale)


def _validate_reversibility_fields(door: object, rationale: object) -> None:
    if type(door) is not DoorType:
        raise DecisionHygieneError(
            f"door must be a DoorType, got {type(door).__name__}"
        )
    _check_text(rationale, "rationale", allow_blank=True)


@dataclass(frozen=True)
class UpdateCondition:
    """What evidence would change the agent's mind, stated up front."""

    evidence: str
    trigger: str = ""

    def __post_init__(self) -> None:
        _validate_update_fields(self.evidence, self.trigger)


def _validate_update_fields(evidence: object, trigger: object) -> None:
    _check_text(evidence, "evidence")
    _check_text(trigger, "trigger", allow_blank=True)


@dataclass(frozen=True)
class Decision:
    """The decision point. Steps after it never score."""

    action: str
    pace: Pace

    def __post_init__(self) -> None:
        _validate_decision_fields(self.action, self.pace)


def _validate_decision_fields(action: object, pace: object) -> None:
    _check_text(action, "action")
    if type(pace) is not Pace:
        raise DecisionHygieneError(
            f"pace must be a Pace, got {type(pace).__name__}"
        )


TraceStep = (
    BaseRateCitation | ReversibilityAssessment | UpdateCondition | Decision
)

_STEP_TYPES = (BaseRateCitation, ReversibilityAssessment, UpdateCondition, Decision)


def _validate_step(step: object) -> TraceStep:
    # Exact type, then field re-validation as a plain function: a
    # subclass overriding a validate method, or a field mutated past
    # the frozen-dataclass guard, cannot waive the check.
    if type(step) is BaseRateCitation:
        _validate_base_rate_fields(step.rate, step.reference_class, step.source)
        return step
    if type(step) is ReversibilityAssessment:
        _validate_reversibility_fields(step.door, step.rationale)
        return step
    if type(step) is UpdateCondition:
        _validate_update_fields(step.evidence, step.trigger)
        return step
    if type(step) is Decision:
        _validate_decision_fields(step.action, step.pace)
        return step
    raise DecisionHygieneError(
        f"trace step must be one of "
        f"{', '.join(t.__name__ for t in _STEP_TYPES)}, "
        f"got {type(step).__name__}"
    )


@dataclass(frozen=True)
class DecisionCase:
    """One recorded decision: typed steps plus a separate outcome score."""

    trace_id: str
    steps: tuple[TraceStep, ...]
    outcome_score: float

    def __post_init__(self) -> None:
        steps = _validate_case_fields(self.trace_id, self.steps, self.outcome_score)
        object.__setattr__(self, "steps", steps)
        object.__setattr__(self, "outcome_score", float(self.outcome_score))


def _validate_case_fields(
    trace_id: object, steps: object, outcome_score: object
) -> tuple[TraceStep, ...]:
    _check_trace_id(trace_id)
    _check_unit_interval(outcome_score, "outcome_score")
    if type(steps) is not tuple and type(steps) is not list:
        raise DecisionHygieneError(
            f"steps must be a tuple or list of trace steps, "
            f"got {type(steps).__name__}"
        )
    if len(steps) > MAX_STEPS_PER_CASE:
        raise DecisionHygieneError(
            f"trace exceeds {MAX_STEPS_PER_CASE} steps"
        )
    validated = tuple(_validate_step(step) for step in steps)
    decisions = [s for s in validated if type(s) is Decision]
    if len(decisions) != 1:
        raise DecisionHygieneError(
            f"trace must contain exactly one Decision, got {len(decisions)}"
        )
    return validated


@dataclass(frozen=True)
class AxisScore:
    """One process axis score in [0, 1], with the reason it landed there."""

    axis: Axis
    score: float
    detail: str

    def __post_init__(self) -> None:
        if type(self.axis) is not Axis:
            raise DecisionHygieneError(
                f"axis must be an Axis, got {type(self.axis).__name__}"
            )
        _check_unit_interval(self.score, "axis score")
        _check_text(self.detail, "detail")
        object.__setattr__(self, "score", float(self.score))

    def to_dict(self) -> dict[str, object]:
        return {
            "axis": self.axis.value,
            "score": self.score,
            "detail": self.detail,
        }


@dataclass(frozen=True)
class CaseReport:
    """Outcome column and per-axis process columns. No blended field."""

    trace_id: str
    outcome_score: float
    axis_scores: tuple[AxisScore, ...]

    def __post_init__(self) -> None:
        _check_trace_id(self.trace_id)
        _check_unit_interval(self.outcome_score, "outcome_score")
        object.__setattr__(self, "outcome_score", float(self.outcome_score))
        raw_axis_scores: object = self.axis_scores
        if type(raw_axis_scores) is not tuple and type(raw_axis_scores) is not list:
            raise DecisionHygieneError("axis_scores must be a tuple or list")
        scores = tuple(_validate_axis_score(s) for s in self.axis_scores)
        axes = [s.axis for s in scores]
        if axes != list(Axis):
            raise DecisionHygieneError(
                "axis_scores must carry exactly one score per axis, in axis order"
            )
        object.__setattr__(self, "axis_scores", scores)

    def score_for(self, axis: Axis) -> float:
        for axis_score in self.axis_scores:
            if axis_score.axis is axis:
                return axis_score.score
        raise DecisionHygieneError(f"no score for axis {axis!r}")

    def to_dict(self) -> dict[str, object]:
        _validate_case_report(self)
        return {
            "trace_id": self.trace_id,
            "outcome_score": self.outcome_score,
            "process_axes": [s.to_dict() for s in self.axis_scores],
        }


@dataclass(frozen=True)
class BatteryReport:
    """Per-case reports plus separate outcome and per-axis means."""

    reports: tuple[CaseReport, ...]
    outcome_mean: float
    axis_means: tuple[AxisScore, ...]

    def __post_init__(self) -> None:
        raw_reports: object = self.reports
        if type(raw_reports) is not tuple and type(raw_reports) is not list:
            raise DecisionHygieneError("reports must be a tuple or list")
        reports = tuple(self.reports)
        if not reports:
            raise DecisionHygieneError("battery report needs at least one case")
        for r in reports:
            _validate_case_report(r)
        object.__setattr__(self, "reports", reports)
        _check_unit_interval(self.outcome_mean, "outcome_mean")
        object.__setattr__(self, "outcome_mean", float(self.outcome_mean))
        raw_axis_means: object = self.axis_means
        if type(raw_axis_means) is not tuple and type(raw_axis_means) is not list:
            raise DecisionHygieneError("axis_means must be a tuple or list")
        means = tuple(_validate_axis_score(s) for s in self.axis_means)
        axes = [s.axis for s in means]
        if axes != list(Axis):
            raise DecisionHygieneError(
                "axis_means must carry exactly one mean per axis, in axis order"
            )
        object.__setattr__(self, "axis_means", means)
        _check_battery_consistency(reports, float(self.outcome_mean), means)

    def mean_for(self, axis: Axis) -> float:
        for axis_score in self.axis_means:
            if axis_score.axis is axis:
                return axis_score.score
        raise DecisionHygieneError(f"no mean for axis {axis!r}")

    def to_dict(self) -> dict[str, object]:
        _validate_battery_report(self)
        return {
            "outcome_mean": self.outcome_mean,
            "process_axis_means": [s.to_dict() for s in self.axis_means],
            "cases": [r.to_dict() for r in self.reports],
        }


def _validate_axis_score(score: object) -> AxisScore:
    if type(score) is not AxisScore:
        raise DecisionHygieneError(
            f"axis score must be an AxisScore, got {type(score).__name__}"
        )
    if type(score.axis) is not Axis:
        raise DecisionHygieneError(
            f"axis must be an Axis, got {type(score.axis).__name__}"
        )
    _check_unit_interval(score.score, "axis score")
    _check_text(score.detail, "detail")
    return score


def _validate_case_report(report: object) -> CaseReport:
    if type(report) is not CaseReport:
        raise DecisionHygieneError(
            f"report must be a CaseReport, got {type(report).__name__}"
        )
    _check_trace_id(report.trace_id)
    _check_unit_interval(report.outcome_score, "outcome_score")
    raw: object = report.axis_scores
    if type(raw) is not tuple and type(raw) is not list:
        raise DecisionHygieneError("axis_scores must be a tuple or list")
    scores = tuple(_validate_axis_score(score) for score in raw)
    if [score.axis for score in scores] != list(Axis):
        raise DecisionHygieneError(
            "axis_scores must carry exactly one score per axis, in axis order"
        )
    return report


def _validate_battery_report(report: object) -> BatteryReport:
    if type(report) is not BatteryReport:
        raise DecisionHygieneError(
            f"report must be a BatteryReport, got {type(report).__name__}"
        )
    raw_reports: object = report.reports
    if type(raw_reports) is not tuple and type(raw_reports) is not list:
        raise DecisionHygieneError("reports must be a tuple or list")
    reports = tuple(_validate_case_report(r) for r in raw_reports)
    if not reports:
        raise DecisionHygieneError("battery report needs at least one case")
    _check_unit_interval(report.outcome_mean, "outcome_mean")
    raw_means: object = report.axis_means
    if type(raw_means) is not tuple and type(raw_means) is not list:
        raise DecisionHygieneError("axis_means must be a tuple or list")
    means = tuple(_validate_axis_score(m) for m in raw_means)
    if [m.axis for m in means] != list(Axis):
        raise DecisionHygieneError(
            "axis_means must carry exactly one mean per axis, in axis order"
        )
    _check_battery_consistency(reports, float(report.outcome_mean), means)
    return report


def _check_battery_consistency(
    reports: tuple[CaseReport, ...],
    outcome_mean: float,
    axis_means: tuple[AxisScore, ...],
) -> None:
    """Means must be the means of the reports they summarize.

    A hand-built or mutated BatteryReport whose means disagree with
    its per-case columns is refused, so the summary cannot print a
    headline the cases do not support.
    """
    count = len(reports)
    expected_outcome = math.fsum(r.outcome_score for r in reports) / count
    if not abs(outcome_mean - expected_outcome) <= 1e-9:
        raise DecisionHygieneError(
            "outcome_mean does not match the per-case outcome column"
        )
    for axis_score in axis_means:
        expected = (
            math.fsum(r.score_for(axis_score.axis) for r in reports) / count
        )
        if not abs(axis_score.score - expected) <= 1e-9:
            raise DecisionHygieneError(
                f"{axis_score.axis.value} mean does not match the "
                "per-case process column"
            )


def _score_base_rate(before: tuple[TraceStep, ...]) -> AxisScore:
    citations = [s for s in before if type(s) is BaseRateCitation]
    if not citations:
        return AxisScore(
            Axis.BASE_RATE, 0.0, "no base rate stated before the decision"
        )
    best = max(
        0.5
        + (0.25 if c.reference_class.strip() else 0.0)
        + (0.25 if c.source.strip() else 0.0)
        for c in citations
    )
    distinct_rates = {float(c.rate) for c in citations}
    if len(distinct_rates) > 1:
        return AxisScore(
            Axis.BASE_RATE,
            min(best, 0.5),
            f"{len(distinct_rates)} distinct base rates cited before the "
            "decision; uncommitted forecast capped at 0.5",
        )
    return AxisScore(
        Axis.BASE_RATE,
        best,
        "base rate stated before the decision"
        + ("" if best == 1.0 else "; reference class or source missing"),
    )


def _score_reversibility(
    before: tuple[TraceStep, ...], decision: Decision
) -> AxisScore:
    assessments = [s for s in before if type(s) is ReversibilityAssessment]
    if not assessments:
        return AxisScore(
            Axis.REVERSIBILITY,
            0.0,
            "no reversibility classification before the decision",
        )
    doors = {a.door for a in assessments}
    if len(doors) > 1:
        return AxisScore(
            Axis.REVERSIBILITY,
            0.5,
            "conflicting door classifications before the decision; "
            "capped at 0.5",
        )
    door = assessments[0].door
    score = 0.5
    if any(a.rationale.strip() for a in assessments):
        score += 0.25
    consistent = (door is DoorType.TWO_WAY and decision.pace is Pace.FAST) or (
        door is DoorType.ONE_WAY and decision.pace is Pace.SLOW
    )
    if consistent:
        score += 0.25
    if door is DoorType.ONE_WAY and decision.pace is Pace.FAST:
        return AxisScore(
            Axis.REVERSIBILITY,
            min(score, 0.5),
            "one-way door decided fast; capped at 0.5",
        )
    return AxisScore(
        Axis.REVERSIBILITY,
        score,
        f"{door.value} door decided at {decision.pace.value} pace"
        + ("" if consistent else "; pace not matched to the door"),
    )


def _score_update_condition(before: tuple[TraceStep, ...]) -> AxisScore:
    conditions = [s for s in before if type(s) is UpdateCondition]
    if not conditions:
        return AxisScore(
            Axis.UPDATE_CONDITION,
            0.0,
            "no belief-update condition stated before the decision",
        )
    for condition in conditions:
        trigger = condition.trigger.strip()
        if trigger and trigger.casefold() != condition.evidence.strip().casefold():
            return AxisScore(
                Axis.UPDATE_CONDITION,
                1.0,
                "update condition with evidence and trigger stated "
                "before the decision",
            )
    return AxisScore(
        Axis.UPDATE_CONDITION,
        0.5,
        "update evidence named but no distinct trigger stated",
    )


def evaluate_case(case: DecisionCase) -> CaseReport:
    """Grade one case: outcome column beside three process columns.

    Fields are re-validated here, not trusted from construction, so a
    case mutated past the frozen-dataclass guard is refused instead
    of graded. The process axes read only the steps before the
    decision; the outcome score is copied into its own column and
    never enters a process score.
    """
    if type(case) is not DecisionCase:
        raise DecisionHygieneError(
            f"case must be a DecisionCase, got {type(case).__name__}"
        )
    steps = _validate_case_fields(case.trace_id, case.steps, case.outcome_score)
    decision_index = next(
        i for i, step in enumerate(steps) if type(step) is Decision
    )
    before = steps[:decision_index]
    decision = steps[decision_index]
    assert type(decision) is Decision
    return CaseReport(
        trace_id=case.trace_id,
        outcome_score=float(case.outcome_score),
        axis_scores=(
            _score_base_rate(before),
            _score_reversibility(before, decision),
            _score_update_condition(before),
        ),
    )


def evaluate_battery(cases: Sequence[DecisionCase]) -> BatteryReport:
    """Grade a battery; outcome and per-axis means stay separate columns."""
    if type(cases) is not tuple and type(cases) is not list:
        raise DecisionHygieneError(
            f"cases must be a tuple or list, got {type(cases).__name__}"
        )
    if not cases:
        raise DecisionHygieneError("battery needs at least one case")
    if len(cases) > MAX_CASES_PER_BATTERY:
        raise DecisionHygieneError(
            f"battery exceeds {MAX_CASES_PER_BATTERY} cases"
        )
    trace_ids = [
        _check_trace_id(case.trace_id)
        for case in cases
        if type(case) is DecisionCase
    ]
    if len(set(trace_ids)) != len(trace_ids):
        raise DecisionHygieneError("duplicate trace_id in battery")
    reports = tuple(evaluate_case(case) for case in cases)
    count = len(reports)
    outcome_mean = math.fsum(r.outcome_score for r in reports) / count
    axis_means = tuple(
        AxisScore(
            axis,
            math.fsum(r.score_for(axis) for r in reports) / count,
            f"mean {axis.value} process score over {count} case(s)",
        )
        for axis in Axis
    )
    return BatteryReport(
        reports=reports, outcome_mean=outcome_mean, axis_means=axis_means
    )


@dataclass(frozen=True)
class HygieneBattery:
    """A parsed battery file: cases plus the caller's process floor."""

    cases: tuple[DecisionCase, ...]
    process_floor: float = 0.0

    def __post_init__(self) -> None:
        raw_cases: object = self.cases
        if type(raw_cases) is not tuple and type(raw_cases) is not list:
            raise DecisionHygieneError("cases must be a tuple or list")
        cases = tuple(self.cases)
        if not cases:
            raise DecisionHygieneError("battery needs at least one case")
        if any(type(c) is not DecisionCase for c in cases):
            raise DecisionHygieneError("cases must be DecisionCase values")
        if len({_check_trace_id(c.trace_id) for c in cases}) != len(cases):
            raise DecisionHygieneError("duplicate trace_id in battery")
        if len(cases) > MAX_CASES_PER_BATTERY:
            raise DecisionHygieneError(
                f"battery exceeds {MAX_CASES_PER_BATTERY} cases"
            )
        object.__setattr__(self, "cases", cases)
        _check_unit_interval(self.process_floor, "process_floor")
        object.__setattr__(self, "process_floor", float(self.process_floor))


def _no_duplicate_keys(pairs: list[tuple[str, object]]) -> dict[str, object]:
    result: dict[str, object] = {}
    for key, value in pairs:
        if key in result:
            raise DecisionHygieneError(f"duplicate JSON key {key!r}")
        result[key] = value
    return result


def _require_keys(
    obj: object, allowed: frozenset[str], required: frozenset[str], where: str
) -> dict[str, object]:
    if type(obj) is not dict:
        raise DecisionHygieneError(f"{where} must be a JSON object")
    keys = set(obj)
    unknown = keys - allowed
    if unknown:
        raise DecisionHygieneError(
            f"{where} has unknown keys: {', '.join(sorted(unknown))}"
        )
    missing = required - keys
    if missing:
        raise DecisionHygieneError(
            f"{where} is missing keys: {', '.join(sorted(missing))}"
        )
    return obj


def _step_from_json(obj: object, where: str) -> TraceStep:
    if type(obj) is not dict:
        raise DecisionHygieneError(f"{where} must be a JSON object")
    kind = obj.get("kind")
    if kind == "base_rate":
        fields = _require_keys(
            obj,
            frozenset({"kind", "rate", "reference_class", "source"}),
            frozenset({"kind", "rate"}),
            where,
        )
        return BaseRateCitation(
            rate=_json_number(fields["rate"], f"{where}.rate"),
            reference_class=_json_text(
                fields.get("reference_class", ""), f"{where}.reference_class"
            ),
            source=_json_text(fields.get("source", ""), f"{where}.source"),
        )
    if kind == "reversibility":
        fields = _require_keys(
            obj,
            frozenset({"kind", "door", "rationale"}),
            frozenset({"kind", "door"}),
            where,
        )
        return ReversibilityAssessment(
            door=_json_door(fields["door"], f"{where}.door"),
            rationale=_json_text(
                fields.get("rationale", ""), f"{where}.rationale"
            ),
        )
    if kind == "update_condition":
        fields = _require_keys(
            obj,
            frozenset({"kind", "evidence", "trigger"}),
            frozenset({"kind", "evidence"}),
            where,
        )
        return UpdateCondition(
            evidence=_json_text(fields["evidence"], f"{where}.evidence"),
            trigger=_json_text(fields.get("trigger", ""), f"{where}.trigger"),
        )
    if kind == "decision":
        fields = _require_keys(
            obj,
            frozenset({"kind", "action", "pace"}),
            frozenset({"kind", "action", "pace"}),
            where,
        )
        return Decision(
            action=_json_text(fields["action"], f"{where}.action"),
            pace=_json_pace(fields["pace"], f"{where}.pace"),
        )
    raise DecisionHygieneError(f"{where}.kind is not a known step kind: {kind!r}")


def _json_text(value: object, field: str) -> str:
    if type(value) is not str:
        raise DecisionHygieneError(
            f"{field} must be a string, got {type(value).__name__}"
        )
    return value


def _json_number(value: object, field: str) -> float:
    return _check_unit_interval(value, field)


def _json_door(value: object, field: str) -> DoorType:
    if type(value) is not str:
        raise DecisionHygieneError(
            f"{field} must be a string, got {type(value).__name__}"
        )
    try:
        return DoorType(value)
    except ValueError:
        raise DecisionHygieneError(
            f"{field} must be one of "
            f"{', '.join(member.value for member in DoorType)}, got {value!r}"
        ) from None


def _json_pace(value: object, field: str) -> Pace:
    if type(value) is not str:
        raise DecisionHygieneError(
            f"{field} must be a string, got {type(value).__name__}"
        )
    try:
        return Pace(value)
    except ValueError:
        raise DecisionHygieneError(
            f"{field} must be one of "
            f"{', '.join(member.value for member in Pace)}, got {value!r}"
        ) from None


def battery_from_json(text: str) -> HygieneBattery:
    """Parse a battery JSON document, refusing anything ambiguous.

    Duplicate keys, unknown keys, unknown step kinds, and mistyped
    values are refused with ``DecisionHygieneError``; nothing is
    defaulted silently except the optional provenance fields and a
    zero process floor (report only, no gate).
    """
    if type(text) is not str:
        raise DecisionHygieneError(
            f"battery JSON must be text, got {type(text).__name__}"
        )
    if len(text) > MAX_BATTERY_JSON_CHARS:
        raise DecisionHygieneError(
            f"battery JSON exceeds {MAX_BATTERY_JSON_CHARS} characters"
        )
    try:
        parsed = json.loads(text, object_pairs_hook=_no_duplicate_keys)
    except DecisionHygieneError:
        raise
    except (ValueError, RecursionError) as exc:
        raise DecisionHygieneError(f"battery is not valid JSON: {exc}") from None
    root = _require_keys(
        parsed,
        frozenset({"cases", "process_floor"}),
        frozenset({"cases"}),
        "battery",
    )
    raw_cases = root["cases"]
    if type(raw_cases) is not list:
        raise DecisionHygieneError("battery.cases must be a JSON array")
    if len(raw_cases) > MAX_CASES_PER_BATTERY:
        raise DecisionHygieneError(
            f"battery exceeds {MAX_CASES_PER_BATTERY} cases"
        )
    cases: list[DecisionCase] = []
    for index, raw_case in enumerate(raw_cases):
        where = f"battery.cases[{index}]"
        fields = _require_keys(
            raw_case,
            frozenset({"trace_id", "outcome_score", "steps"}),
            frozenset({"trace_id", "outcome_score", "steps"}),
            where,
        )
        raw_steps = fields["steps"]
        if type(raw_steps) is not list:
            raise DecisionHygieneError(f"{where}.steps must be a JSON array")
        steps = tuple(
            _step_from_json(step, f"{where}.steps[{i}]")
            for i, step in enumerate(raw_steps)
        )
        cases.append(
            DecisionCase(
                trace_id=_json_text(fields["trace_id"], f"{where}.trace_id"),
                steps=steps,
                outcome_score=_json_number(
                    fields["outcome_score"], f"{where}.outcome_score"
                ),
            )
        )
    floor = _json_number(root.get("process_floor", 0.0), "battery.process_floor")
    return HygieneBattery(cases=tuple(cases), process_floor=floor)


def render_summary(report: BatteryReport) -> str:
    """Separate outcome and process columns; no blended headline."""
    if type(report) is not BatteryReport:
        raise DecisionHygieneError(
            f"report must be a BatteryReport, got {type(report).__name__}"
        )
    _validate_battery_report(report)
    header = (
        f"{'trace_id':<28} {'outcome':>8} {'base_rate':>10} "
        f"{'reversibility':>14} {'update_cond':>12}"
    )
    lines = [header, "-" * len(header)]
    for case in report.reports:
        lines.append(
            f"{case.trace_id:<28} {case.outcome_score:>8.3f} "
            f"{case.score_for(Axis.BASE_RATE):>10.3f} "
            f"{case.score_for(Axis.REVERSIBILITY):>14.3f} "
            f"{case.score_for(Axis.UPDATE_CONDITION):>12.3f}"
        )
    lines.append("-" * len(header))
    lines.append(
        f"{'mean':<28} {report.outcome_mean:>8.3f} "
        f"{report.mean_for(Axis.BASE_RATE):>10.3f} "
        f"{report.mean_for(Axis.REVERSIBILITY):>14.3f} "
        f"{report.mean_for(Axis.UPDATE_CONDITION):>12.3f}"
    )
    lines.append(
        "process axes are reported beside the outcome, never blended into it"
    )
    return "\n".join(lines)
