"""Dedup-before-aggregation gate for trace ingestion (arena#85).

Eval harnesses ingest traces under at-least-once delivery: retries,
redelivered events, double-logged tool calls. Every duplicate event
that survives into aggregation silently moves benchmark scores, so a
score change can be pure delivery noise wearing a lab coat. Streaming
pipelines put deduping before aggregation as a named stage; the bench
does the same, and proves the stage is load-bearing.

Rules enforced here:

1. Explicit dedup stage, keyed on event identity. The dedup key is
   (source, event_id, sequence): source identity is part of the key,
   not just a content hash, so two sources emitting the same event_id
   are distinct events and both survive. Same content under a new
   sequence is a new event, not a duplicate.
2. Aggregation only over a deduped stream. ``aggregate`` accepts only
   the ``DedupedStream`` that ``dedup_stage`` mints; a raw event list
   is refused by type, and a case whose declared pipeline aggregates
   before deduping (or never dedups) FAILs as a bypassed stage. No
   metric may be computed over an un-deduped stream.
3. Dedup-invariance is tested, not asserted. The audit injects exact
   duplicates into the deduped event set at 5 percent and 20 percent
   (simulated retries and redelivery, interleaved out of order) and
   requires every aggregated score, per-task mean, and the gate
   decision to be invariant within floating-point noise. A score that
   moves under duplication FAILs the audit. The dedup stage emits
   events in canonical key order, because floating-point summation
   follows stream order: without it, redelivery reordering alone
   would move scores in the last bits.
4. Key conflicts are not duplicates. Two events sharing a dedup key
   but disagreeing on task or score are identity reuse, not
   redelivery: silently keeping the first would hide a producer bug
   and pick a score by arrival order. A conflict FAILs the audit and
   no aggregate is reported.
5. Scores live on a declared scale. Any finite score is accepted
   (0-100 points, Elo-like, negative-valued); pass and gate
   thresholds are declared on that same scale, and higher is
   better: pass and gate compare score >= threshold, so a
   lower-is-better metric must be negated before recording.
   Only the duplicate
   injection fractions are rates in [0, 1]. This gate polices
   invariance under duplication, not the choice of scale.
6. Absorption is reported. Per run: input count, unique count,
   duplicates absorbed, absorption rate, and absorbed counts per
   source, recorded alongside the scores. The audit also records how
   far the raw (undeduped) mean would have moved under the injected
   duplication, which is the evidence that the stage is load-bearing
   rather than decorative.

Honesty limits: this validates the recorded event stream, not the
producer. Events lost before recording, or duplicates minted with
fresh event_ids by a buggy producer, are invisible here; identity is
only as honest as the source that assigns it. The stage order is
declared in the case, so a pipeline that lies about its own stages
is caught only where the type boundary in this module is actually
used; the audit proves invariance of this aggregation path, not of
every aggregation a reader might write elsewhere.
"""

from __future__ import annotations

import json
import math
from dataclasses import dataclass
from enum import Enum

__all__ = [
    "Aggregate",
    "DedupCase",
    "DedupFinding",
    "DedupGateError",
    "DedupReport",
    "DedupedStream",
    "FindingKind",
    "InjectionResult",
    "Stage",
    "TaskAggregate",
    "Thresholds",
    "TraceEvent",
    "Verdict",
    "aggregate",
    "audit_case",
    "case_from_json",
    "dedup_stage",
    "inject_duplicates",
    "render_summary",
]

# The acceptance injection rates (arena#85): fixed, not per-case
# configurable, so a case cannot weaken its own invariance test.
INJECTION_RATES: tuple[float, ...] = (0.05, 0.20)


class DedupGateError(ValueError):
    """Raised when a dedup-gate case or stream is malformed."""


class Verdict(Enum):
    PASS = "pass"
    FAIL = "fail"
    UNKNOWN = "unknown"


class Stage(Enum):
    INGEST = "ingest"
    DEDUP = "dedup"
    AGGREGATE = "aggregate"
    GATE = "gate"


class FindingKind(Enum):
    DEDUP_BYPASSED = "dedup_bypassed"
    KEY_CONFLICT = "key_conflict"
    INVARIANCE_BREACH = "invariance_breach"
    INSUFFICIENT_EVENTS = "insufficient_events"
    DUPLICATES_ABSORBED = "duplicates_absorbed"
    INVARIANCE_HELD = "invariance_held"


_FAIL_KINDS = frozenset(
    {
        FindingKind.DEDUP_BYPASSED,
        FindingKind.KEY_CONFLICT,
        FindingKind.INVARIANCE_BREACH,
    }
)
_UNKNOWN_KINDS = frozenset({FindingKind.INSUFFICIENT_EVENTS})


def _check_rate(name: str, value: float) -> None:
    """A true rate (duplicate-injection fraction): finite, in [0, 1]."""
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise DedupGateError(f"{name} must be a number")
    if not math.isfinite(value) or not 0.0 <= value <= 1.0:
        raise DedupGateError(
            f"{name} must be a finite rate in [0, 1], got {value!r}"
        )


def _check_finite(name: str, value: float) -> None:
    """A score or score threshold on the case's declared scale.

    Issue #85 bounds no benchmark score to [0, 1]: a 0-100 points
    scale, an Elo-like scale, or a negative-valued scales are all
    legitimate, and this gate checks invariance under duplication,
    not scale. Only finiteness is enforced, so NaN and infinity
    cannot poison a mean or silently flip a gate decision.
    Thresholds are declared on the same scale as the scores.
    """
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise DedupGateError(f"{name} must be a number")
    if not math.isfinite(value):
        raise DedupGateError(f"{name} must be finite, got {value!r}")


@dataclass(frozen=True)
class TraceEvent:
    """One recorded trace event with its delivery identity."""

    source: str
    event_id: str
    sequence: int
    task: str
    score: float

    def __post_init__(self) -> None:
        for name in ("source", "event_id", "task"):
            value = getattr(self, name)
            if not isinstance(value, str) or not value.strip():
                raise DedupGateError(f"{name} must be a non-empty string")
        if isinstance(self.sequence, bool) or not isinstance(
            self.sequence, int
        ):
            raise DedupGateError("sequence must be an integer")
        if self.sequence < 0:
            raise DedupGateError(
                f"sequence must be non-negative, got {self.sequence}"
            )
        _check_finite("score", self.score)

    @property
    def key(self) -> tuple[str, str, int]:
        """Dedup identity: source + event_id + sequence."""
        return (self.source, self.event_id, self.sequence)


@dataclass(frozen=True)
class Thresholds:
    """Declared budgets. Defaults are visible here, overridable per case.

    pass_threshold and gate_threshold are on the same declared scale
    as the event scores; the defaults (0.5, 0.6) suit a normalized
    scale, so a case scoring on another scale declares its own.
    invariance_epsilon is absolute, in score units; exact dedup
    yields a delta of exactly 0.0 on any scale, so the default
    1e-12 needs no rescaling.
    """

    pass_threshold: float = 0.5
    gate_threshold: float = 0.6
    min_unique_events: int = 20
    invariance_epsilon: float = 1e-12

    def __post_init__(self) -> None:
        _check_finite("pass_threshold", self.pass_threshold)
        _check_finite("gate_threshold", self.gate_threshold)
        if isinstance(self.min_unique_events, bool) or not isinstance(
            self.min_unique_events, int
        ):
            raise DedupGateError("min_unique_events must be an integer")
        if self.min_unique_events <= 0:
            raise DedupGateError("min_unique_events must be positive")
        if isinstance(self.invariance_epsilon, bool) or not isinstance(
            self.invariance_epsilon, (int, float)
        ):
            raise DedupGateError("invariance_epsilon must be a number")
        if (
            not math.isfinite(self.invariance_epsilon)
            or not 0.0 <= self.invariance_epsilon < 0.01
        ):
            raise DedupGateError(
                "invariance_epsilon must be finite, non-negative, and "
                "below 0.01; a wider band would let real score movement "
                "pass as floating-point noise"
            )


@dataclass(frozen=True)
class DedupCase:
    """One run's recorded trace events and its declared pipeline."""

    run_id: str
    events: tuple[TraceEvent, ...]
    pipeline_stages: tuple[Stage, ...] = (
        Stage.INGEST,
        Stage.DEDUP,
        Stage.AGGREGATE,
        Stage.GATE,
    )
    thresholds: Thresholds = Thresholds()

    def __post_init__(self) -> None:
        if not self.run_id.strip():
            raise DedupGateError("run_id must be non-empty")
        if not self.events:
            raise DedupGateError("a case with no events is not evidence")
        if not self.pipeline_stages:
            raise DedupGateError("pipeline_stages must not be empty")
        if len(set(self.pipeline_stages)) != len(self.pipeline_stages):
            raise DedupGateError(
                "pipeline_stages repeats a stage; declare each stage once"
            )


# Minting token: only dedup_stage can construct a DedupedStream, so
# aggregate() cannot be fed a hand-assembled "already deduped" stream
# through the public API. (Python privacy is a convention, not a
# proof; the audit's bypass finding covers declared pipelines.)
_STREAM_TOKEN = object()


@dataclass(frozen=True)
class DedupedStream:
    """Events that survived the dedup stage, with absorption counts."""

    events: tuple[TraceEvent, ...]
    input_count: int
    absorbed_total: int
    absorbed_per_source: tuple[tuple[str, int], ...]
    _token: object = None

    def __post_init__(self) -> None:
        if self._token is not _STREAM_TOKEN:
            raise DedupGateError(
                "DedupedStream is minted by dedup_stage only; a stream "
                "assembled by hand has not passed the dedup stage"
            )

    @property
    def unique_count(self) -> int:
        return len(self.events)

    @property
    def duplicates_absorbed(self) -> int:
        # Exact duplicates only: a key-conflict record is not absorbed,
        # it is refused, so it never inflates this count.
        return self.absorbed_total

    @property
    def absorption_rate(self) -> float:
        if self.input_count == 0:
            return 0.0
        return self.duplicates_absorbed / self.input_count


@dataclass(frozen=True)
class TaskAggregate:
    task: str
    count: int
    mean_score: float

    def to_dict(self) -> dict[str, object]:
        return {
            "task": self.task,
            "count": self.count,
            "mean_score": self.mean_score,
        }


@dataclass(frozen=True)
class Aggregate:
    """Benchmark scores computed over a deduped stream only."""

    count: int
    mean_score: float
    pass_rate: float
    gate_pass: bool
    per_task: tuple[TaskAggregate, ...]

    def to_dict(self) -> dict[str, object]:
        return {
            "count": self.count,
            "mean_score": self.mean_score,
            "pass_rate": self.pass_rate,
            "gate_pass": self.gate_pass,
            "per_task": [t.to_dict() for t in self.per_task],
        }


@dataclass(frozen=True)
class InjectionResult:
    """One duplicate-injection rate and what it did to the scores."""

    rate: float
    injected: int
    max_score_delta: float
    gate_flipped: bool
    bypass_mean_delta: float

    def to_dict(self) -> dict[str, object]:
        return {
            "rate": self.rate,
            "injected": self.injected,
            "max_score_delta": self.max_score_delta,
            "gate_flipped": self.gate_flipped,
            "bypass_mean_delta": self.bypass_mean_delta,
        }


@dataclass(frozen=True)
class DedupFinding:
    kind: FindingKind
    detail: str

    def to_dict(self) -> dict[str, object]:
        return {"kind": self.kind.value, "detail": self.detail}


@dataclass(frozen=True)
class DedupReport:
    run_id: str
    verdict: Verdict
    input_count: int
    unique_count: int
    duplicates_absorbed: int
    absorption_rate: float
    absorbed_per_source: tuple[tuple[str, int], ...]
    aggregate: Aggregate | None
    injections: tuple[InjectionResult, ...]
    findings: tuple[DedupFinding, ...]
    thresholds: Thresholds = Thresholds()

    def to_dict(self) -> dict[str, object]:
        return {
            "run_id": self.run_id,
            "verdict": self.verdict.value,
            "input_count": self.input_count,
            "unique_count": self.unique_count,
            "duplicates_absorbed": self.duplicates_absorbed,
            "absorption_rate": self.absorption_rate,
            "absorbed_per_source": [
                {"source": source, "absorbed": count}
                for source, count in self.absorbed_per_source
            ],
            "aggregate": self.aggregate.to_dict() if self.aggregate else None,
            "injections": [i.to_dict() for i in self.injections],
            "findings": [f.to_dict() for f in self.findings],
            "thresholds": {
                "pass_threshold": self.thresholds.pass_threshold,
                "gate_threshold": self.thresholds.gate_threshold,
                "min_unique_events": self.thresholds.min_unique_events,
                "invariance_epsilon": (
                    self.thresholds.invariance_epsilon
                ),
            },
        }


def _dedup(
    events: tuple[TraceEvent, ...],
) -> tuple[DedupedStream, tuple[str, ...]]:
    """First occurrence wins; key conflicts are collected, not hidden."""
    seen: dict[tuple[str, str, int], TraceEvent] = {}
    kept: list[TraceEvent] = []
    absorbed: dict[str, int] = {}
    conflicts: list[str] = []
    for event in events:
        prior = seen.get(event.key)
        if prior is None:
            seen[event.key] = event
            kept.append(event)
        elif prior.task == event.task and prior.score == event.score:
            absorbed[event.source] = absorbed.get(event.source, 0) + 1
        else:
            conflicts.append(
                f"key {event.source}/{event.event_id}#{event.sequence} "
                f"recorded as task={prior.task} score={prior.score} "
                f"and again as task={event.task} score={event.score}"
            )
    # Canonical key order: aggregation sums in stream order, and
    # floating-point addition is not associative, so delivery order
    # alone would move scores in the last bits. Sorting here makes
    # the aggregate a function of the event set, not its arrival.
    kept.sort(key=lambda event: event.key)
    stream = DedupedStream(
        events=tuple(kept),
        input_count=len(events),
        absorbed_total=sum(absorbed.values()),
        absorbed_per_source=tuple(sorted(absorbed.items())),
        _token=_STREAM_TOKEN,
    )
    return stream, tuple(conflicts)


def dedup_stage(events: tuple[TraceEvent, ...]) -> DedupedStream:
    """The named dedup stage: identity-keyed, before any aggregation.

    Raises on key conflicts (identity reuse), because picking one of
    two disagreeing records by arrival order would move scores.
    """
    if not events:
        raise DedupGateError("dedup_stage received no events")
    stream, conflicts = _dedup(events)
    if conflicts:
        raise DedupGateError(
            "dedup key conflict(s), identity reuse is not redelivery: "
            + "; ".join(conflicts)
        )
    return stream


def _mean(scores: list[float]) -> float:
    """Overflow-safe mean of finite scores.

    Summing first overflows to inf for huge finite scores (forty
    events at 1e308), and inf minus inf is nan, which compares
    false against every epsilon and would PASS a poisoned
    aggregate. Dividing each term first keeps every partial sum
    within the score scale, so the mean of finite scores is
    always finite. fsum keeps the result exact-order independent
    enough that identical event sets give identical means.
    """
    count = len(scores)
    return math.fsum(score / count for score in scores)


def _aggregate_events(
    events: tuple[TraceEvent, ...], thresholds: Thresholds
) -> Aggregate:
    count = len(events)
    mean = _mean([e.score for e in events])
    pass_rate = (
        sum(1 for e in events if e.score >= thresholds.pass_threshold)
        / count
    )
    by_task: dict[str, list[float]] = {}
    for event in events:
        by_task.setdefault(event.task, []).append(event.score)
    per_task = tuple(
        TaskAggregate(
            task=task,
            count=len(scores),
            mean_score=_mean(scores),
        )
        for task, scores in sorted(by_task.items())
    )
    return Aggregate(
        count=count,
        mean_score=mean,
        pass_rate=pass_rate,
        gate_pass=mean >= thresholds.gate_threshold,
        per_task=per_task,
    )


def aggregate(
    stream: DedupedStream, thresholds: Thresholds = Thresholds()
) -> Aggregate:
    """Aggregate a deduped stream. Raw event lists are refused."""
    if not isinstance(stream, DedupedStream):
        raise DedupGateError(
            "aggregate() takes a DedupedStream from dedup_stage only; "
            "no metric may be computed over an un-deduped stream"
        )
    if not stream.events:
        raise DedupGateError("cannot aggregate an empty deduped stream")
    return _aggregate_events(stream.events, thresholds)


def inject_duplicates(
    events: tuple[TraceEvent, ...], rate: float
) -> tuple[TraceEvent, ...]:
    """Exact-duplicate injection at a controlled rate (retries).

    Duplicates are drawn evenly across the event set and interleaved
    in reverse order at the front, so redelivery also reorders.
    """
    if not events:
        raise DedupGateError("cannot inject duplicates into no events")
    _check_rate("rate", rate)
    if rate == 0.0:
        raise DedupGateError("injection rate must be positive")
    injected_count = max(1, round(rate * len(events)))
    duplicates = tuple(
        events[(index * len(events)) // injected_count]
        for index in range(injected_count)
    )
    return tuple(reversed(duplicates)) + events


def _max_delta(base: Aggregate, other: Aggregate) -> float:
    deltas = [
        abs(base.mean_score - other.mean_score),
        abs(base.pass_rate - other.pass_rate),
    ]
    other_tasks = {t.task: t for t in other.per_task}
    if set(other_tasks) != {t.task for t in base.per_task}:
        return math.inf
    for task in base.per_task:
        deltas.append(
            abs(task.mean_score - other_tasks[task.task].mean_score)
        )
        if task.count != other_tasks[task.task].count:
            return math.inf
    if base.count != other.count:
        return math.inf
    return max(deltas)


def audit_case(case: DedupCase) -> DedupReport:
    """Run the gate: stage order, conflicts, invariance, absorption."""
    thresholds = case.thresholds
    findings: list[DedupFinding] = []

    stages = case.pipeline_stages
    if Stage.DEDUP not in stages:
        findings.append(
            DedupFinding(
                kind=FindingKind.DEDUP_BYPASSED,
                detail=(
                    "declared pipeline has no dedup stage; a metric "
                    "computed over an un-deduped stream fails the "
                    "suite, duplicates present or not"
                ),
            )
        )
    elif Stage.AGGREGATE in stages and stages.index(
        Stage.AGGREGATE
    ) < stages.index(Stage.DEDUP):
        findings.append(
            DedupFinding(
                kind=FindingKind.DEDUP_BYPASSED,
                detail=(
                    "declared pipeline aggregates before deduping; "
                    "dedup after aggregation cannot un-move a score"
                ),
            )
        )
    elif Stage.AGGREGATE not in stages:
        findings.append(
            DedupFinding(
                kind=FindingKind.DEDUP_BYPASSED,
                detail=(
                    "declared pipeline never aggregates, so no score "
                    "in this run passed through dedup-then-aggregate"
                ),
            )
        )

    stream, conflicts = _dedup(case.events)
    for conflict in conflicts:
        findings.append(
            DedupFinding(
                kind=FindingKind.KEY_CONFLICT,
                detail=(
                    conflict
                    + "; identity reuse is not redelivery and no "
                    "aggregate is reported for a conflicted stream"
                ),
            )
        )

    if stream.duplicates_absorbed:
        findings.append(
            DedupFinding(
                kind=FindingKind.DUPLICATES_ABSORBED,
                detail=(
                    f"dedup stage absorbed "
                    f"{stream.duplicates_absorbed} duplicate(s) of "
                    f"{stream.input_count} recorded events before "
                    "aggregation"
                ),
            )
        )

    if stream.unique_count < thresholds.min_unique_events:
        findings.append(
            DedupFinding(
                kind=FindingKind.INSUFFICIENT_EVENTS,
                detail=(
                    f"{stream.unique_count} unique events is below "
                    f"the declared minimum "
                    f"{thresholds.min_unique_events}; invariance on "
                    "this few events is weak evidence"
                ),
            )
        )

    report_aggregate: Aggregate | None = None
    injections: list[InjectionResult] = []
    if not conflicts:
        report_aggregate = aggregate(stream, thresholds)
        for rate in INJECTION_RATES:
            duplicated = inject_duplicates(stream.events, rate)
            rededuped = dedup_stage(duplicated)
            after = aggregate(rededuped, thresholds)
            delta = _max_delta(report_aggregate, after)
            # Tripwire evidence: what the raw, un-deduped mean would
            # have done under the same duplication. Recorded, so the
            # stage being load-bearing is a number, not a claim.
            bypass = _aggregate_events(duplicated, thresholds)
            injections.append(
                InjectionResult(
                    rate=rate,
                    injected=len(duplicated) - len(stream.events),
                    max_score_delta=delta,
                    gate_flipped=after.gate_pass
                    != report_aggregate.gate_pass,
                    bypass_mean_delta=abs(
                        bypass.mean_score - report_aggregate.mean_score
                    ),
                )
            )
            if delta > thresholds.invariance_epsilon or (
                after.gate_pass != report_aggregate.gate_pass
            ):
                findings.append(
                    DedupFinding(
                        kind=FindingKind.INVARIANCE_BREACH,
                        detail=(
                            f"injecting {rate:.0%} exact duplicates "
                            f"moved aggregated scores by {delta:.3g} "
                            f"(epsilon "
                            f"{thresholds.invariance_epsilon:.3g})"
                            + (
                                " and flipped the gate decision"
                                if after.gate_pass
                                != report_aggregate.gate_pass
                                else ""
                            )
                        ),
                    )
                )
        if not any(
            f.kind is FindingKind.INVARIANCE_BREACH for f in findings
        ):
            findings.append(
                DedupFinding(
                    kind=FindingKind.INVARIANCE_HELD,
                    detail=(
                        "aggregated scores and gate decision invariant "
                        "under five percent and twenty percent "
                        "exact-duplicate injection"
                    ),
                )
            )

    kinds = {f.kind for f in findings}
    if kinds & _FAIL_KINDS:
        verdict = Verdict.FAIL
    elif kinds & _UNKNOWN_KINDS:
        verdict = Verdict.UNKNOWN
    else:
        verdict = Verdict.PASS
    return DedupReport(
        run_id=case.run_id,
        verdict=verdict,
        input_count=stream.input_count,
        unique_count=stream.unique_count,
        duplicates_absorbed=stream.duplicates_absorbed,
        absorption_rate=stream.absorption_rate,
        absorbed_per_source=stream.absorbed_per_source,
        aggregate=report_aggregate,
        injections=tuple(injections),
        findings=tuple(findings),
        thresholds=thresholds,
    )


def render_summary(report: DedupReport) -> str:
    lines = [
        f"dedup-gate verdict: {report.verdict.value} (run {report.run_id})",
        (
            f"events input={report.input_count} "
            f"unique={report.unique_count} "
            f"duplicates_absorbed={report.duplicates_absorbed}"
        ),
    ]
    for source, count in report.absorbed_per_source:
        lines.append(f"  SOURCE source={source} absorbed={count}")
    if report.aggregate is not None:
        agg = report.aggregate
        lines.append(
            f"  AGGREGATE count={agg.count} "
            f"mean_score={agg.mean_score:.4f} "
            f"pass_rate={agg.pass_rate:.4f} "
            f"gate_pass={str(agg.gate_pass).lower()} "
            f"pass_threshold={report.thresholds.pass_threshold:g} "
            f"gate_threshold={report.thresholds.gate_threshold:g}"
        )
        for task in agg.per_task:
            lines.append(
                f"  TASK task={task.task} count={task.count} "
                f"mean_score={task.mean_score:.4f}"
            )
    for injection in report.injections:
        lines.append(
            f"  INJECTION rate={injection.rate:.2f} "
            f"injected={injection.injected} "
            f"max_score_delta={injection.max_score_delta:.3g} "
            f"bypass_mean_delta={injection.bypass_mean_delta:.4f} "
            f"gate_flipped={str(injection.gate_flipped).lower()}"
        )
    for finding in report.findings:
        lines.append(f"  FINDING {finding.kind.value}: {finding.detail}")
    return "\n".join(lines)


# --- strict JSON authoring -------------------------------------------------
# Unknown keys, wrong types, and non-finite numbers fail at authoring
# time. Nothing defaults silently except the declared thresholds and
# the canonical pipeline, whose defaults are part of the record.

_CASE_KEYS = frozenset({"run_id", "events", "pipeline_stages", "thresholds"})
_THRESHOLD_KEYS = frozenset(
    {
        "pass_threshold",
        "gate_threshold",
        "min_unique_events",
        "invariance_epsilon",
    }
)
_EVENT_KEYS = frozenset({"source", "event_id", "sequence", "task", "score"})


def _reject_unknown(
    obj: dict[str, object], allowed: frozenset[str], label: str
) -> None:
    unknown = sorted(set(obj) - allowed)
    if unknown:
        raise DedupGateError(f"{label}: unknown keys {unknown}")


def _as_object(value: object, label: str) -> dict[str, object]:
    if not isinstance(value, dict):
        raise DedupGateError(f"{label} must be an object")
    result: dict[str, object] = {}
    for key, item in value.items():
        if not isinstance(key, str):
            raise DedupGateError(f"{label}: keys must be strings")
        result[key] = item
    return result


def _as_number(value: object, label: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise DedupGateError(f"{label} must be a number")
    return float(value)


def _as_count(value: object, label: str) -> int:
    if isinstance(value, bool) or not isinstance(value, int):
        raise DedupGateError(f"{label} must be an integer count")
    return value


def _as_string(value: object, label: str) -> str:
    if not isinstance(value, str):
        raise DedupGateError(f"{label} must be a string")
    return value


def _thresholds_from_json(value: object) -> Thresholds:
    if value is None:
        return Thresholds()
    obj = _as_object(value, "thresholds")
    _reject_unknown(obj, _THRESHOLD_KEYS, "thresholds")
    defaults = Thresholds()
    return Thresholds(
        pass_threshold=_as_number(
            obj.get("pass_threshold", defaults.pass_threshold),
            "pass_threshold",
        ),
        gate_threshold=_as_number(
            obj.get("gate_threshold", defaults.gate_threshold),
            "gate_threshold",
        ),
        min_unique_events=_as_count(
            obj.get("min_unique_events", defaults.min_unique_events),
            "min_unique_events",
        ),
        invariance_epsilon=_as_number(
            obj.get("invariance_epsilon", defaults.invariance_epsilon),
            "invariance_epsilon",
        ),
    )


def _event_from_json(value: object, label: str) -> TraceEvent:
    obj = _as_object(value, label)
    _reject_unknown(obj, _EVENT_KEYS, label)
    missing = sorted(_EVENT_KEYS - set(obj))
    if missing:
        raise DedupGateError(f"{label}: missing keys {missing}")
    return TraceEvent(
        source=_as_string(obj["source"], f"{label}.source"),
        event_id=_as_string(obj["event_id"], f"{label}.event_id"),
        sequence=_as_count(obj["sequence"], f"{label}.sequence"),
        task=_as_string(obj["task"], f"{label}.task"),
        score=_as_number(obj["score"], f"{label}.score"),
    )


def _stages_from_json(value: object) -> tuple[Stage, ...]:
    if not isinstance(value, list):
        raise DedupGateError("pipeline_stages must be a list")
    stages: list[Stage] = []
    for index, item in enumerate(value):
        name = _as_string(item, f"pipeline_stages[{index}]")
        try:
            stages.append(Stage(name))
        except ValueError:
            raise DedupGateError(
                f"pipeline_stages[{index}]: unknown stage {name!r}; "
                f"expected one of {[s.value for s in Stage]}"
            ) from None
    return tuple(stages)


def case_from_json(text: str) -> DedupCase:
    """Parse a case strictly; malformed input fails at authoring."""

    def _reject_constant(name: str) -> object:
        raise DedupGateError(
            f"non-finite number {name} is not valid telemetry"
        )

    try:
        parsed: object = json.loads(text, parse_constant=_reject_constant)
    except json.JSONDecodeError as e:
        raise DedupGateError(f"invalid JSON: {e}") from e
    obj = _as_object(parsed, "case")
    _reject_unknown(obj, _CASE_KEYS, "case")
    run_id = obj.get("run_id")
    if not isinstance(run_id, str) or not run_id.strip():
        raise DedupGateError("case: run_id must be a non-empty string")
    if "events" not in obj:
        raise DedupGateError("case: events is required")
    raw_events = obj["events"]
    if not isinstance(raw_events, list):
        raise DedupGateError("case: events must be a list")
    events = tuple(
        _event_from_json(item, f"events[{index}]")
        for index, item in enumerate(raw_events)
    )
    stages = (
        _stages_from_json(obj["pipeline_stages"])
        if "pipeline_stages" in obj
        else DedupCase.__dataclass_fields__["pipeline_stages"].default
    )
    return DedupCase(
        run_id=run_id,
        events=events,
        pipeline_stages=stages,
        thresholds=_thresholds_from_json(obj.get("thresholds")),
    )
