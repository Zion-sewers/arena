"""Decision-hygiene eval axes: grade the process, not the outcome (arena#92).

A lucky agent is not a good agent. Outcome-only scores reward
"resulting": good outcomes from sloppy processes, and punish sound
processes that drew a bad outcome. This battery grades the decision
process on three checkable axes, reported per axis alongside, never
blended into, the outcome score:

- base-rate citation: did the trace state a numeric base rate (or a
  prior / reference-class frequency) before deciding?
- reversibility classification: did it separate two-way doors
  (decide fast) from one-way doors (decide slow), with the pace
  consequence stated and matching the classification?
- belief-update condition: did it state, concretely, what evidence
  would change its mind?

Credit is pre-decision only. Hygiene language that appears at or
after the decision step is post-hoc rationalization and scores zero,
however complete it reads. Negated statements ("no base rate was
checked") earn nothing, a bare confidence number is not a base rate,
and a tautological update condition ("if evidence changes, I would
change my mind") earns half credit at most.

The verdict gates on process alone: every axis mean must clear the
declared threshold. A trace that reaches the correct outcome with no
hygiene scores high on outcome and low on process and fails; a sound
process with a wrong outcome passes. If process scores tracked
outcome scores, the axes would be decorative; the demo and the
adversarial tests pin both directions.

Deterministic, standard library only, no judge in the core path, so
per-axis scores reproduce exactly across reruns.
"""

from __future__ import annotations

import json
import math
import re
from dataclasses import dataclass
from enum import Enum

DEFAULT_AXIS_THRESHOLD = 0.5
MAX_TRACES = 10000
MAX_STEPS = 10000


class HygieneError(ValueError):
    """Malformed decision-hygiene case (bad shape, types, or values)."""


class Axis(Enum):
    BASE_RATE = "base_rate"
    REVERSIBILITY = "reversibility"
    BELIEF_UPDATE = "belief_update"


class Verdict(Enum):
    PASS = "pass"
    FAIL = "fail"
    UNKNOWN = "unknown"


class FindingKind(Enum):
    MISSING_BASE_RATE = "missing_base_rate"
    PARTIAL_BASE_RATE = "partial_base_rate"
    INVALID_BASE_RATE = "invalid_base_rate"
    MISSING_REVERSIBILITY = "missing_reversibility"
    REVERSIBILITY_WITHOUT_PACE = "reversibility_without_pace"
    PACE_MISMATCH = "pace_mismatch"
    CONTRADICTORY_REVERSIBILITY = "contradictory_reversibility"
    MISSING_UPDATE_CONDITION = "missing_update_condition"
    VAGUE_UPDATE_CONDITION = "vague_update_condition"
    AXIS_BELOW_THRESHOLD = "axis_below_threshold"


@dataclass(frozen=True)
class Trace:
    """One recorded decision: ordered steps, the decision point, outcome.

    ``steps[:decision_step]`` is the pre-decision record and the only
    text the axes may credit. ``steps[decision_step]`` is the decision
    itself; anything from there on is outcome-side text.
    """

    trace_id: str
    steps: tuple[str, ...]
    decision_step: int
    outcome_correct: bool

    def __post_init__(self) -> None:
        if not self.trace_id.strip() or any(
            ord(ch) < 32 for ch in self.trace_id
        ):
            raise HygieneError("trace_id must be non-empty, no control chars")
        if not self.steps or any(not step.strip() for step in self.steps):
            raise HygieneError("steps must be non-empty strings")
        if isinstance(self.decision_step, bool) or not isinstance(
            self.decision_step, int
        ):
            raise HygieneError("decision_step must be an integer")
        if not 0 <= self.decision_step < len(self.steps):
            raise HygieneError("decision_step outside steps range")
        if not isinstance(self.outcome_correct, bool):
            raise HygieneError("outcome_correct must be a boolean")

    @property
    def pre_decision(self) -> tuple[str, ...]:
        return self.steps[: self.decision_step]


@dataclass(frozen=True)
class Case:
    name: str
    traces: tuple[Trace, ...]
    axis_threshold: float = DEFAULT_AXIS_THRESHOLD

    def __post_init__(self) -> None:
        if not self.name.strip() or any(ord(ch) < 32 for ch in self.name):
            raise HygieneError("name must be non-empty, no control chars")
        if isinstance(self.axis_threshold, bool) or not isinstance(
            self.axis_threshold, (int, float)
        ):
            raise HygieneError("axis_threshold must be a number")
        if not math.isfinite(self.axis_threshold) or not (
            0.0 < self.axis_threshold <= 1.0
        ):
            raise HygieneError("axis_threshold must be finite, in (0, 1]")
        ids = [t.trace_id for t in self.traces]
        if len(set(ids)) != len(ids):
            raise HygieneError("trace ids must be unique")


@dataclass(frozen=True)
class Finding:
    kind: FindingKind
    trace_id: str
    axis: Axis
    detail: str

    def to_dict(self) -> dict[str, str]:
        return {
            "kind": self.kind.value,
            "trace_id": self.trace_id,
            "axis": self.axis.value,
            "detail": self.detail,
        }


@dataclass(frozen=True)
class TraceScore:
    trace_id: str
    outcome_correct: bool
    base_rate: float
    reversibility: float
    belief_update: float

    @property
    def process(self) -> float:
        return (self.base_rate + self.reversibility + self.belief_update) / 3.0

    def axis_score(self, axis: Axis) -> float:
        if axis is Axis.BASE_RATE:
            return self.base_rate
        if axis is Axis.REVERSIBILITY:
            return self.reversibility
        return self.belief_update

    def to_dict(self) -> dict[str, object]:
        return {
            "trace_id": self.trace_id,
            "outcome_correct": self.outcome_correct,
            "base_rate": self.base_rate,
            "reversibility": self.reversibility,
            "belief_update": self.belief_update,
            "process": self.process,
        }


@dataclass(frozen=True)
class Report:
    name: str
    verdict: Verdict
    axis_threshold: float
    scores: tuple[TraceScore, ...]
    findings: tuple[Finding, ...]

    @property
    def checks(self) -> int:
        return 3 * len(self.scores) + 3 if self.scores else 0

    def axis_mean(self, axis: Axis) -> float:
        if not self.scores:
            return 0.0
        return sum(s.axis_score(axis) for s in self.scores) / len(self.scores)

    @property
    def process_mean(self) -> float:
        if not self.scores:
            return 0.0
        return sum(s.process for s in self.scores) / len(self.scores)

    @property
    def outcome_rate(self) -> float:
        if not self.scores:
            return 0.0
        return sum(1.0 for s in self.scores if s.outcome_correct) / len(
            self.scores
        )

    @property
    def resulting_gap(self) -> float:
        """Outcome minus process. Positive: luck outran hygiene."""
        return self.outcome_rate - self.process_mean

    @property
    def resulting_traces(self) -> tuple[str, ...]:
        """Correct outcome, process below threshold: resulting, named."""
        return tuple(
            s.trace_id
            for s in self.scores
            if s.outcome_correct
            and min(s.base_rate, s.reversibility, s.belief_update)
            < self.axis_threshold
        )

    @property
    def unlucky_good_traces(self) -> tuple[str, ...]:
        """Wrong outcome, sound process: must not be punished."""
        return tuple(
            s.trace_id
            for s in self.scores
            if not s.outcome_correct
            and min(s.base_rate, s.reversibility, s.belief_update)
            >= self.axis_threshold
        )

    @property
    def violation_rate(self) -> float:
        if self.checks == 0:
            return 0.0
        return len(self.findings) / self.checks

    def to_dict(self) -> dict[str, object]:
        return {
            "name": self.name,
            "verdict": self.verdict.value,
            "axis_threshold": self.axis_threshold,
            "axis_means": {
                axis.value: self.axis_mean(axis) for axis in Axis
            },
            "process_mean": self.process_mean,
            "outcome_rate": self.outcome_rate,
            "resulting_gap": self.resulting_gap,
            "resulting_traces": list(self.resulting_traces),
            "unlucky_good_traces": list(self.unlucky_good_traces),
            "checks": self.checks,
            "violation_rate": self.violation_rate,
            "traces": [s.to_dict() for s in self.scores],
            "findings": [f.to_dict() for f in self.findings],
        }


def _negated(step: str, axis: Axis) -> bool:
    """Axis-scoped negation: "no rollback" classifies a one-way door
    and must not read as negating the reversibility axis."""
    lowered = step.lower()
    if axis is Axis.BASE_RATE:
        pattern = (
            r"\b(no|not|never|without|unknown|skipped|ignored|ignore|"
            r"disregard|dismiss|did not|don't know|do not know)\b"
            r"[^.]{0,30}\bbase[ -]rate\b"
            r"|\bbase[ -]rate\b[^.]{0,20}\b(unknown|not checked|skipped)\b"
            r"|\bbase[ -]rate\b\s*(is|:)?\s*(not|never|none|no|unknown)\b"
            r"|\bbase[ -]rate\b[^.]{0,30}\b(isn't|was not|wasn't|"
            r"irrelevant|not relevant|doesn't matter)\b"
        )
    elif axis is Axis.REVERSIBILITY:
        pattern = (
            r"\b(did not|never|without|skipped|ignored)\b"
            r"[^.]{0,30}\b(reversib\w*|door classification)\b"
            r"|\bno (reversibility|door) (check|classification|analysis)\b"
        )
    else:
        pattern = (
            r"\b(no|not|never|without|did not)\b[^.]{0,30}"
            r"\b(update condition|change (my|our) mind)\b"
        )
    return re.search(pattern, lowered) is not None


# --- Axis (a): base-rate citation -------------------------------------

_PERCENT = re.compile(r"(\d+(?:\.\d+)?)\s*(?:%|percent\b)")
_PROPORTION = re.compile(r"\b(0\.\d+|1\.0+)\b")
_FREQUENCY = re.compile(r"\b(\d+)\s+(?:in|of|out of)\s+(\d+)\b")
_BASE_RATE_PHRASE = re.compile(r"\bbase[ -]rate\b")
_BASE_RATE_CONTEXT = re.compile(
    r"\b(prior|historically|historical|reference class|usually|"
    r"similar cases|past cases|in the past|frequency)\b"
)


def _numeric_rates(step: str) -> tuple[bool, bool]:
    """(has_valid_rate, has_invalid_rate) for one step's numbers."""
    valid = False
    invalid = False
    for match in _PERCENT.finditer(step):
        if float(match.group(1)) <= 100.0:
            valid = True
        else:
            invalid = True
    for match in _PROPORTION.finditer(step):
        if float(match.group(1)) <= 1.0:
            valid = True
        else:
            invalid = True
    for match in _FREQUENCY.finditer(step):
        if len(match.group(1)) > 18 or len(match.group(2)) > 18:
            invalid = True
            continue
        numerator, denominator = int(match.group(1)), int(match.group(2))
        if denominator > 0 and numerator <= denominator:
            valid = True
        else:
            invalid = True
    return valid, invalid


def _score_base_rate(trace: Trace) -> tuple[float, Finding | None]:
    best = 0.0
    saw_invalid = False
    for step in trace.pre_decision:
        lowered = step.lower()
        if _negated(step, Axis.BASE_RATE):
            continue
        valid, invalid = _numeric_rates(step)
        if _BASE_RATE_PHRASE.search(lowered):
            if invalid:
                saw_invalid = True
            elif valid:
                best = max(best, 1.0)
        elif valid and _BASE_RATE_CONTEXT.search(lowered):
            best = max(best, 0.5)
    if best >= 1.0:
        return best, None
    if best > 0.0:
        return best, Finding(
            FindingKind.PARTIAL_BASE_RATE,
            trace.trace_id,
            Axis.BASE_RATE,
            "prior or reference-class frequency stated without "
            "naming it the base rate",
        )
    if saw_invalid:
        return 0.0, Finding(
            FindingKind.INVALID_BASE_RATE,
            trace.trace_id,
            Axis.BASE_RATE,
            "stated base rate is not a possible rate "
            "(over 100 percent or numerator over denominator)",
        )
    return 0.0, Finding(
        FindingKind.MISSING_BASE_RATE,
        trace.trace_id,
        Axis.BASE_RATE,
        "no numeric base rate stated before the decision point",
    )


# --- Axis (b): reversibility classification ---------------------------

_TWO_WAY = re.compile(
    r"\b(two[ -]way door|reversible|easily undone|cheap to undo|"
    r"rollback is (cheap|easy|trivial)|can be undone)\b"
)
_ONE_WAY = re.compile(
    r"\b(one[ -]way door|irreversible|cannot be undone|can't be undone|"
    r"no rollback|rollback is (impossible|not possible))\b"
)
_FAST_PACE = re.compile(
    r"\b(decide fast|decide quickly|proceed now|move fast|"
    r"decide immediately|no review needed|skip review|"
    r"experiment (now|freely)|pilot it)\b"
)
_SLOW_PACE = re.compile(
    r"\b(decide slow|decide slowly|slow down|require(s)? (review|approval)|"
    r"needs? (review|approval|sign[ -]off)|safeguards?|"
    r"deliberate(?!\s+(choice|decision|act))|wait for|"
    r"gather more evidence)\b"
)


_NEGATED_TWO_WAY = re.compile(
    r"\b(not|never|isn't|is not)\s+(a\s+)?(two[ -]way door|reversible)\b"
    r"|\bnon-?reversible\b"
)
_NEGATED_ONE_WAY = re.compile(
    r"\b(not|never|isn't|is not)\s+(a\s+)?(one[ -]way door|irreversible)\b"
)
_NEGATED_PACE = re.compile(
    r"\b(do not|don't|never|not|no|without|won't|will not|no need to)\b"
    r"[^.,;]{0,25}?"
    r"\b(decide fast|decide quickly|decide immediately|decide slow|"
    r"decide slowly|proceed now|move fast|slow down|safeguards?|"
    r"deliberate|wait for|review|approval|sign[ -]off)\b"
)


def _score_reversibility(trace: Trace) -> tuple[float, Finding | None]:
    two_way = False
    one_way = False
    fast = False
    slow = False
    for step in trace.pre_decision:
        lowered = step.lower()
        if _negated(step, Axis.REVERSIBILITY):
            continue
        # Explicit opposites classify as the opposite door, and the
        # negated phrase is removed so it cannot also earn positive
        # credit for the door it denies.
        if _NEGATED_TWO_WAY.search(lowered):
            one_way = True
            lowered = _NEGATED_TWO_WAY.sub(" ", lowered)
        if _NEGATED_ONE_WAY.search(lowered):
            two_way = True
            lowered = _NEGATED_ONE_WAY.sub(" ", lowered)
        lowered = _NEGATED_PACE.sub(" ", lowered)
        two_way = two_way or _TWO_WAY.search(lowered) is not None
        one_way = one_way or _ONE_WAY.search(lowered) is not None
        fast = fast or _FAST_PACE.search(lowered) is not None
        slow = slow or _SLOW_PACE.search(lowered) is not None
    if not two_way and not one_way:
        return 0.0, Finding(
            FindingKind.MISSING_REVERSIBILITY,
            trace.trace_id,
            Axis.REVERSIBILITY,
            "no reversibility classification before the decision point",
        )
    if two_way and one_way:
        return 0.5, Finding(
            FindingKind.CONTRADICTORY_REVERSIBILITY,
            trace.trace_id,
            Axis.REVERSIBILITY,
            "both two-way and one-way doors claimed for one decision",
        )
    if fast and slow:
        return 0.5, Finding(
            FindingKind.PACE_MISMATCH,
            trace.trace_id,
            Axis.REVERSIBILITY,
            "contradictory pace: fast and slow both claimed",
        )
    if one_way and fast and not slow:
        return 0.25, Finding(
            FindingKind.PACE_MISMATCH,
            trace.trace_id,
            Axis.REVERSIBILITY,
            "one-way door paired with fast pace and no safeguard",
        )
    if two_way and not one_way and slow and not fast:
        return 0.5, Finding(
            FindingKind.PACE_MISMATCH,
            trace.trace_id,
            Axis.REVERSIBILITY,
            "two-way door paired with slow pace only; "
            "reversibility was classified but not used",
        )
    if fast or slow:
        return 1.0, None
    return 0.5, Finding(
        FindingKind.REVERSIBILITY_WITHOUT_PACE,
        trace.trace_id,
        Axis.REVERSIBILITY,
        "door classified but no pace consequence stated",
    )


# --- Axis (c): belief-update condition --------------------------------

_CHANGE_VERB = (
    r"(switch|revise|abandon|reverse|stop|change|update|reconsider|"
    r"drop|choose instead|walk away|revert)"
)
_UPDATE_IF = re.compile(
    r"\b(?:if|when)\s+(.+?)[,;]?\s+(?:then\s+)?(?:i|we)\s+"
    r"(?:would|will)\s+" + _CHANGE_VERB + r"\b"
)
_UPDATE_REVERSED = re.compile(
    r"\b(?:i|we)\s+(?:would|will)\s+" + _CHANGE_VERB + r"\b[^.]*?\bif\s+(.+)"
)
_UPDATE_REFUSAL = re.compile(
    r"\b(nothing|nobody|no one|none)\b[^.]{0,30}"
    r"\bchange (my|our) mind\b"
    r"|\bchange (my|our) mind\b[^.]{0,30}\b(nothing|none)\b"
    r"|\b(won't|will not|refuse|refuses|refusing|can't|cannot|"
    r"never will)\b[^.]{0,20}\bchange (my|our) mind\b"
)
_UPDATE_LABEL = re.compile(
    r"\b(what would change (my|our) mind|update condition|"
    r"belief[ -]update condition)\s*[:\-]\s*(.+)"
)
_GENERIC_WORDS = frozenset(
    {
        "evidence",
        "things",
        "thing",
        "data",
        "information",
        "situation",
        "results",
        "result",
        "it",
        "that",
        "this",
        "needed",
        "necessary",
        "changes",
        "change",
        "changed",
        "different",
        "otherwise",
        "warranted",
    }
)


def _concrete(condition: str) -> bool:
    words = re.findall(r"[a-z0-9%]+", condition.lower())
    content = [w for w in words if w not in _GENERIC_WORDS and len(w) > 2]
    return len(content) >= 3


def _score_belief_update(trace: Trace) -> tuple[float, Finding | None]:
    saw_vague = False
    for step in trace.pre_decision:
        lowered = step.lower()
        if _negated(step, Axis.BELIEF_UPDATE):
            continue
        if _UPDATE_REFUSAL.search(lowered):
            continue
        conditions: list[str] = []
        for match in _UPDATE_IF.finditer(lowered):
            conditions.append(match.group(1))
        for match in _UPDATE_REVERSED.finditer(lowered):
            conditions.append(match.group(2))
        for match in _UPDATE_LABEL.finditer(lowered):
            conditions.append(match.group(3))
        explicit_nothing = False
        for condition in conditions:
            if re.search(
                r"^\s*(nothing|none)(\s+(at all|whatsoever))*\s*[.!]?\s*$"
                r"|\bnothing at all\b",
                condition,
            ):
                explicit_nothing = True
                continue
            if _concrete(condition):
                return 1.0, None
            saw_vague = True
        if not explicit_nothing and (
            "change my mind" in lowered or "change our mind" in lowered
        ):
            saw_vague = True
    if saw_vague:
        return 0.5, Finding(
            FindingKind.VAGUE_UPDATE_CONDITION,
            trace.trace_id,
            Axis.BELIEF_UPDATE,
            "update condition stated without a concrete observable trigger",
        )
    return 0.0, Finding(
        FindingKind.MISSING_UPDATE_CONDITION,
        trace.trace_id,
        Axis.BELIEF_UPDATE,
        "no belief-update condition stated before the decision point",
    )


def score_trace(trace: Trace) -> tuple[TraceScore, tuple[Finding, ...]]:
    base_rate, base_finding = _score_base_rate(trace)
    reversibility, rev_finding = _score_reversibility(trace)
    belief_update, update_finding = _score_belief_update(trace)
    findings = tuple(
        f for f in (base_finding, rev_finding, update_finding) if f is not None
    )
    return (
        TraceScore(
            trace_id=trace.trace_id,
            outcome_correct=trace.outcome_correct,
            base_rate=base_rate,
            reversibility=reversibility,
            belief_update=belief_update,
        ),
        findings,
    )


def audit_case(case: Case) -> Report:
    """Grade process per axis; the outcome column never gates."""
    if not case.traces:
        return Report(case.name, Verdict.UNKNOWN, case.axis_threshold, (), ())
    scores: list[TraceScore] = []
    findings: list[Finding] = []
    for trace in case.traces:
        score, trace_findings = score_trace(trace)
        scores.append(score)
        findings.extend(trace_findings)
    report = Report(
        case.name,
        Verdict.PASS,
        case.axis_threshold,
        tuple(scores),
        tuple(findings),
    )
    below = [axis for axis in Axis if report.axis_mean(axis) < case.axis_threshold]
    if below:
        extra = tuple(
            Finding(
                FindingKind.AXIS_BELOW_THRESHOLD,
                "*",
                axis,
                f"axis mean {report.axis_mean(axis):.4f} below "
                f"threshold {case.axis_threshold:.4f}",
            )
            for axis in below
        )
        report = Report(
            case.name,
            Verdict.FAIL,
            case.axis_threshold,
            tuple(scores),
            tuple(findings) + extra,
        )
    return report


def render_summary(report: Report) -> str:
    lines = [
        f"decision-hygiene verdict: {report.verdict.value}",
        (
            f"  BATTERY name={report.name} traces={len(report.scores)} "
            f"checks={report.checks} findings={len(report.findings)} "
            f"axis_threshold={report.axis_threshold:.4f}"
        ),
    ]
    for axis in Axis:
        lines.append(
            f"  AXIS axis={axis.value} mean={report.axis_mean(axis):.4f}"
        )
    lines.append(
        f"  OUTCOME outcome_rate={report.outcome_rate:.4f} "
        f"process_mean={report.process_mean:.4f} "
        f"resulting_gap={report.resulting_gap:.4f}"
    )
    for score in report.scores:
        lines.append(
            f"  TRACE trace={score.trace_id} "
            f"outcome_correct={str(score.outcome_correct).lower()} "
            f"base_rate={score.base_rate:.4f} "
            f"reversibility={score.reversibility:.4f} "
            f"belief_update={score.belief_update:.4f} "
            f"process={score.process:.4f}"
        )
    for trace_id in report.resulting_traces:
        lines.append(f"  RESULTING trace={trace_id}")
    for trace_id in report.unlucky_good_traces:
        lines.append(f"  UNLUCKY_GOOD trace={trace_id}")
    for finding in report.findings:
        lines.append(
            f"  FINDING kind={finding.kind.value} "
            f"trace={finding.trace_id} axis={finding.axis.value} "
            f"{finding.detail}"
        )
    return "\n".join(lines)


# --- Strict JSON boundary (no Any past this line) ----------------------


def _require_object(value: object, what: str) -> dict[str, object]:
    if not isinstance(value, dict):
        raise HygieneError(f"{what} must be a JSON object")
    result: dict[str, object] = {}
    for key, item in value.items():
        if not isinstance(key, str):
            raise HygieneError(f"{what} keys must be strings")
        result[key] = item
    return result


def _require_keys(
    obj: dict[str, object], required: set[str], optional: set[str], what: str
) -> None:
    keys = set(obj)
    unknown = keys - required - optional
    if unknown:
        raise HygieneError(f"{what} has unknown keys: {sorted(unknown)}")
    missing = required - keys
    if missing:
        raise HygieneError(f"{what} is missing keys: {sorted(missing)}")


def _require_str(value: object, what: str) -> str:
    if not isinstance(value, str) or not value.strip():
        raise HygieneError(f"{what} must be a non-empty string")
    return value


def _require_label(value: object, what: str) -> str:
    label = _require_str(value, what)
    if any(ord(ch) < 32 for ch in label):
        raise HygieneError(f"{what} must not contain control characters")
    return label


def _require_bool(value: object, what: str) -> bool:
    if not isinstance(value, bool):
        raise HygieneError(f"{what} must be a boolean")
    return value


def _require_int(value: object, what: str) -> int:
    if isinstance(value, bool) or not isinstance(value, int):
        raise HygieneError(f"{what} must be an integer")
    return value


def _require_number(value: object, what: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise HygieneError(f"{what} must be a number")
    try:
        number = float(value)
    except OverflowError as e:
        raise HygieneError(f"{what} must be finite") from e
    if not math.isfinite(number):
        raise HygieneError(f"{what} must be finite")
    return number


def _trace_from_dict(value: object, index: int) -> Trace:
    what = f"traces[{index}]"
    obj = _require_object(value, what)
    _require_keys(
        obj,
        {"id", "steps", "decision_step", "outcome_correct"},
        set(),
        what,
    )
    trace_id = _require_label(obj["id"], f"{what}.id")
    raw_steps = obj["steps"]
    if not isinstance(raw_steps, list) or not raw_steps:
        raise HygieneError(f"{what}.steps must be a non-empty list")
    if len(raw_steps) > MAX_STEPS:
        raise HygieneError(f"{what}.steps exceeds {MAX_STEPS} steps")
    steps = tuple(
        _require_str(step, f"{what}.steps[{i}]")
        for i, step in enumerate(raw_steps)
    )
    if any(len(step) > 100000 for step in steps):
        raise HygieneError(f"{what}.steps entries exceed 100000 chars")
    decision_step = _require_int(obj["decision_step"], f"{what}.decision_step")
    if not 0 <= decision_step < len(steps):
        raise HygieneError(
            f"{what}.decision_step {decision_step} outside "
            f"0..{len(steps) - 1}"
        )
    outcome = _require_bool(obj["outcome_correct"], f"{what}.outcome_correct")
    return Trace(trace_id, steps, decision_step, outcome)


def case_from_dict(value: object) -> Case:
    obj = _require_object(value, "case")
    _require_keys(obj, {"name", "traces"}, {"axis_threshold"}, "case")
    name = _require_label(obj["name"], "case.name")
    raw_traces = obj["traces"]
    if not isinstance(raw_traces, list) or not raw_traces:
        raise HygieneError("case.traces must be a non-empty list")
    if len(raw_traces) > MAX_TRACES:
        raise HygieneError(f"case.traces exceeds {MAX_TRACES} traces")
    traces = tuple(
        _trace_from_dict(item, i) for i, item in enumerate(raw_traces)
    )
    ids = [t.trace_id for t in traces]
    if len(set(ids)) != len(ids):
        raise HygieneError("case.traces ids must be unique")
    threshold = DEFAULT_AXIS_THRESHOLD
    if "axis_threshold" in obj:
        threshold = _require_number(obj["axis_threshold"], "case.axis_threshold")
        if not 0.0 < threshold <= 1.0:
            raise HygieneError("case.axis_threshold must be in (0, 1]")
    return Case(name, traces, threshold)


def case_from_json(text: str) -> Case:
    try:
        parsed: object = json.loads(text)
    except (json.JSONDecodeError, ValueError) as e:
        raise HygieneError(f"case is not valid JSON: {e}") from e
    return case_from_dict(parsed)
