"""Bounded fan-out gate and runner (arena#90).

Every parallel fan-out point in an eval harness declares an explicit
ceiling, the resource axis that bounds it, and a rationale, before any
case runs. Judge-call fan-out (bound by API rate limits and cost) and
compute fan-out (bound by CPU and memory) carry separate ceilings with
separate rationales: one global ceiling cannot serve both, and the
config schema has no global-ceiling shape to hide in.

Declarations are not trusted as prose. ``audit_plan`` checks them
deterministically, including the multiplicative worst case of nested
fan-out (8 case workers each spawning 4 judge calls is 40 workers in
flight, not 12), against a declared total ceiling. ``run_bounded``
refuses to run a plan that fails the audit, then executes through a
pool sized exactly at the declared ceiling and measures peak in-flight
work, so a 10x case count cannot grow the worker count.

Mechanism source: Fluent Python 2e, ch.20 "Concurrent Executors"
(established: the stdlib default ``min(32, os.cpu_count() + 4)`` and
its stated rationale; adaptation: the declaration schema, the
judge/compute separation, and the nested-product total are this
harness's own). Synthetic fixtures prove the gate mechanics; they do
not prove any real provider's rate limit.
"""

from __future__ import annotations

import json
import threading
from collections.abc import Callable, Iterable, Sequence
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from enum import Enum
from typing import Generic, TypeVar

T = TypeVar("T")
R = TypeVar("R")

MIN_RATIONALE_CHARS = 12


class BoundedFanoutError(ValueError):
    """A fan-out plan is malformed, or failed the audit before a run."""


class FanoutKind(Enum):
    CASE_DISPATCH = "case_dispatch"
    JUDGE_CALL = "judge_call"
    COMPUTE = "compute"
    ARTIFACT_GENERATION = "artifact_generation"


class BoundAxis(Enum):
    RATE_LIMIT = "rate_limit"
    COST = "cost"
    CPU = "cpu"
    MEMORY = "memory"


# The axis must match the resource the kind actually consumes. A judge
# call bounded "by CPU" is a rationale that cannot be true, and a
# compute point bounded "by rate limit" hides the real constraint.
_ALLOWED_AXES: dict[FanoutKind, frozenset[BoundAxis]] = {
    FanoutKind.JUDGE_CALL: frozenset({BoundAxis.RATE_LIMIT, BoundAxis.COST}),
    FanoutKind.COMPUTE: frozenset({BoundAxis.CPU, BoundAxis.MEMORY}),
    FanoutKind.CASE_DISPATCH: frozenset(
        {BoundAxis.CPU, BoundAxis.MEMORY, BoundAxis.COST}
    ),
    FanoutKind.ARTIFACT_GENERATION: frozenset(
        {BoundAxis.COST, BoundAxis.MEMORY, BoundAxis.CPU}
    ),
}

# Kinds that must be accounted for in every plan, either declared as a
# fan-out point or declared absent with a rationale. Silence about
# judge calls is how an unbounded judge fan-out ships.
_REQUIRED_KINDS: tuple[FanoutKind, ...] = (FanoutKind.JUDGE_CALL, FanoutKind.COMPUTE)


class Verdict(Enum):
    PASS = "PASS"
    FAIL = "FAIL"


class FindingKind(Enum):
    EMPTY_PLAN = "empty_plan"
    DUPLICATE_POINT = "duplicate_point"
    INVALID_CEILING = "invalid_ceiling"
    MISSING_RATIONALE = "missing_rationale"
    AXIS_MISMATCH = "axis_mismatch"
    MISSING_KIND = "missing_kind"
    CONTRADICTORY_ABSENCE = "contradictory_absence"
    SHARED_RATIONALE = "shared_rationale"
    UNKNOWN_PARENT = "unknown_parent"
    PARENT_CYCLE = "parent_cycle"
    TOTAL_EXCEEDED = "total_exceeded"


@dataclass(frozen=True)
class FanoutPoint:
    """One parallel fan-out point and its declared ceiling."""

    name: str
    kind: FanoutKind
    ceiling: int
    rationale: str
    bound_axis: BoundAxis
    parent: str | None = None


@dataclass(frozen=True)
class AbsentKind:
    """Explicit declaration that a required kind does not fan out here."""

    kind: FanoutKind
    rationale: str


@dataclass(frozen=True)
class FanoutPlan:
    """All fan-out points of one harness run, plus a total ceiling.

    ``total_ceiling`` bounds the worst-case nested product, so raising
    one point's ceiling forces a conscious decision about the total.
    """

    name: str
    points: tuple[FanoutPoint, ...]
    total_ceiling: int
    total_rationale: str
    absent: tuple[AbsentKind, ...] = ()


@dataclass(frozen=True)
class Finding:
    kind: FindingKind
    subject: str
    detail: str


@dataclass(frozen=True)
class FanoutReport:
    plan_name: str
    verdict: Verdict
    findings: tuple[Finding, ...]
    worst_case_inflight: int | None
    total_ceiling: int


@dataclass(frozen=True)
class RunResult(Generic[R]):
    """Measured outcome of one bounded run."""

    point_name: str
    ceiling: int
    items: int
    peak_inflight: int
    distinct_workers: int
    results: tuple[R, ...]


def _rationale_ok(rationale: str) -> bool:
    return len(rationale.strip()) >= MIN_RATIONALE_CHARS


def _normalized(rationale: str) -> str:
    return " ".join(rationale.strip().lower().split())


def _worst_case(points: Sequence[FanoutPoint]) -> int | None:
    """Worst-case workers in flight across the nesting forest.

    A point contributes ``ceiling * (1 + sum(child worst cases))``:
    each of its workers may spawn a full child fan-out. Returns None
    when the parent structure is broken (unknown parent or cycle) or
    a ceiling is invalid, since no honest number exists then.
    """
    by_name: dict[str, FanoutPoint] = {}
    for point in points:
        if point.name in by_name or point.ceiling < 1:
            return None
        by_name[point.name] = point
    children: dict[str, list[str]] = {name: [] for name in by_name}
    roots: list[str] = []
    for point in points:
        if point.parent is None:
            roots.append(point.name)
        elif point.parent in by_name:
            children[point.parent].append(point.name)
        else:
            return None

    memo: dict[str, int] = {}
    visiting: set[str] = set()

    def total(name: str) -> int | None:
        if name in memo:
            return memo[name]
        if name in visiting:
            return None
        visiting.add(name)
        child_sum = 0
        for child in children[name]:
            child_total = total(child)
            if child_total is None:
                return None
            child_sum += child_total
        visiting.discard(name)
        memo[name] = by_name[name].ceiling * (1 + child_sum)
        return memo[name]

    worst = 0
    for root in roots:
        root_total = total(root)
        if root_total is None:
            return None
        worst += root_total
    # A cycle detached from every root leaves points unvisited.
    if len(memo) != len(by_name):
        return None
    return worst


def audit_plan(plan: FanoutPlan) -> FanoutReport:
    """Deterministically check a plan before any case runs."""
    findings: list[Finding] = []

    if not plan.points:
        findings.append(
            Finding(
                FindingKind.EMPTY_PLAN,
                plan.name,
                "plan declares no fan-out points; an undeclared fan-out "
                "is an unbounded one",
            )
        )

    seen: set[str] = set()
    for point in plan.points:
        if point.name in seen:
            findings.append(
                Finding(
                    FindingKind.DUPLICATE_POINT,
                    point.name,
                    "fan-out point name declared more than once",
                )
            )
        seen.add(point.name)
        if point.ceiling < 1:
            findings.append(
                Finding(
                    FindingKind.INVALID_CEILING,
                    point.name,
                    f"ceiling {point.ceiling} is not a positive worker count",
                )
            )
        if not _rationale_ok(point.rationale):
            findings.append(
                Finding(
                    FindingKind.MISSING_RATIONALE,
                    point.name,
                    "ceiling has no documented rationale",
                )
            )
        if point.bound_axis not in _ALLOWED_AXES[point.kind]:
            allowed = ", ".join(sorted(a.value for a in _ALLOWED_AXES[point.kind]))
            findings.append(
                Finding(
                    FindingKind.AXIS_MISMATCH,
                    point.name,
                    f"{point.kind.value} fan-out cannot be bounded by "
                    f"{point.bound_axis.value}; allowed axes: {allowed}",
                )
            )
        if point.parent is not None and point.parent not in {
            p.name for p in plan.points
        }:
            findings.append(
                Finding(
                    FindingKind.UNKNOWN_PARENT,
                    point.name,
                    f"parent {point.parent!r} is not a declared fan-out point",
                )
            )

    present_kinds = {p.kind for p in plan.points}
    absent_kinds = {a.kind for a in plan.absent}
    for absent in plan.absent:
        if not _rationale_ok(absent.rationale):
            findings.append(
                Finding(
                    FindingKind.MISSING_RATIONALE,
                    absent.kind.value,
                    "absent-kind declaration has no documented rationale",
                )
            )
        if absent.kind in present_kinds:
            findings.append(
                Finding(
                    FindingKind.CONTRADICTORY_ABSENCE,
                    absent.kind.value,
                    "kind is declared both absent and as a fan-out point",
                )
            )
    for kind in _REQUIRED_KINDS:
        if kind not in present_kinds and kind not in absent_kinds:
            findings.append(
                Finding(
                    FindingKind.MISSING_KIND,
                    kind.value,
                    f"plan neither declares a {kind.value} ceiling nor "
                    f"declares {kind.value} absent with a rationale",
                )
            )

    # Judge-call and compute ceilings need separate rationales. The
    # same sentence justifying both is one global rationale wearing
    # two labels, which is the single-ceiling failure in disguise.
    judge_rationales = {
        _normalized(p.rationale)
        for p in plan.points
        if p.kind is FanoutKind.JUDGE_CALL and _rationale_ok(p.rationale)
    }
    for point in plan.points:
        if (
            point.kind is FanoutKind.COMPUTE
            and _rationale_ok(point.rationale)
            and _normalized(point.rationale) in judge_rationales
        ):
            findings.append(
                Finding(
                    FindingKind.SHARED_RATIONALE,
                    point.name,
                    "compute ceiling shares its rationale verbatim with a "
                    "judge-call ceiling; separate resources need separate "
                    "rationales",
                )
            )

    if plan.total_ceiling < 1:
        findings.append(
            Finding(
                FindingKind.INVALID_CEILING,
                plan.name,
                f"total ceiling {plan.total_ceiling} is not positive",
            )
        )
    if not _rationale_ok(plan.total_rationale):
        findings.append(
            Finding(
                FindingKind.MISSING_RATIONALE,
                plan.name,
                "total ceiling has no documented rationale",
            )
        )

    worst = _worst_case(plan.points) if plan.points else None
    names = {p.name for p in plan.points}
    has_unknown_parent = any(
        p.parent is not None and p.parent not in names for p in plan.points
    )
    # Structure broken for a reason not already named means a cycle
    # (duplicates and invalid ceilings are named above).
    unnamed_break = not any(
        f.kind in (FindingKind.DUPLICATE_POINT, FindingKind.INVALID_CEILING)
        for f in findings
    )
    if plan.points and worst is None and not has_unknown_parent and unnamed_break:
        findings.append(
            Finding(
                FindingKind.PARENT_CYCLE,
                plan.name,
                "fan-out parent declarations form a cycle",
            )
        )
    if worst is not None and plan.total_ceiling >= 1 and worst > plan.total_ceiling:
        findings.append(
            Finding(
                FindingKind.TOTAL_EXCEEDED,
                plan.name,
                f"worst-case nested fan-out is {worst} workers in flight, "
                f"above the declared total ceiling {plan.total_ceiling}",
            )
        )

    return FanoutReport(
        plan_name=plan.name,
        verdict=Verdict.FAIL if findings else Verdict.PASS,
        findings=tuple(findings),
        worst_case_inflight=worst,
        total_ceiling=plan.total_ceiling,
    )


def require_bounded(plan: FanoutPlan) -> FanoutReport:
    """Pre-run gate: raise unless the plan passes the audit."""
    report = audit_plan(plan)
    if report.verdict is Verdict.FAIL:
        kinds = ", ".join(sorted({f.kind.value for f in report.findings}))
        raise BoundedFanoutError(
            f"fan-out plan {plan.name!r} failed the bounded fan-out audit "
            f"before any case ran: {kinds}"
        )
    return report


def run_bounded(
    plan: FanoutPlan,
    point_name: str,
    items: Iterable[T],
    fn: Callable[[T], R],
) -> RunResult[R]:
    """Run ``fn`` over ``items`` under the point's declared ceiling.

    The plan is audited first; a failing plan runs zero items. The
    pool is sized exactly at the ceiling regardless of item count, so
    injecting 10x cases cannot grow the worker count. Results keep
    input order; the first exception in input order propagates.
    """
    require_bounded(plan)
    point = next((p for p in plan.points if p.name == point_name), None)
    if point is None:
        raise BoundedFanoutError(
            f"fan-out point {point_name!r} is not declared in plan {plan.name!r}"
        )
    materialized = list(items)

    lock = threading.Lock()
    inflight = 0
    peak = 0
    workers: set[int] = set()

    def wrapped(item: T) -> R:
        nonlocal inflight, peak
        with lock:
            inflight += 1
            peak = max(peak, inflight)
            workers.add(threading.get_ident())
        try:
            return fn(item)
        finally:
            with lock:
                inflight -= 1

    with ThreadPoolExecutor(
        max_workers=point.ceiling,
        thread_name_prefix=f"bounded-{point.name}",
    ) as pool:
        futures = [pool.submit(wrapped, item) for item in materialized]
        results: tuple[R, ...] = tuple(f.result() for f in futures)

    return RunResult(
        point_name=point.name,
        ceiling=point.ceiling,
        items=len(materialized),
        peak_inflight=peak,
        distinct_workers=len(workers),
        results=results,
    )


def render_summary(report: FanoutReport) -> str:
    worst = (
        str(report.worst_case_inflight)
        if report.worst_case_inflight is not None
        else "unknown (broken declarations)"
    )
    header = (
        f"bounded fan-out plan {report.plan_name!r}: {report.verdict.value} "
        f"(worst-case in flight {worst}, total ceiling {report.total_ceiling})"
    )
    lines = [header]
    for finding in report.findings:
        lines.append(f"  [{finding.kind.value}] {finding.subject}: {finding.detail}")
    return "\n".join(lines)


# --- Strict JSON config -------------------------------------------------
# Unknown keys are rejected, so a single global "ceiling" key (the
# shape this gate exists to forbid) cannot parse at all.

_PLAN_KEYS = frozenset({"name", "total_ceiling", "total_rationale", "points", "absent"})
_POINT_REQUIRED = frozenset({"name", "kind", "ceiling", "rationale", "bound_axis"})
_POINT_KEYS = _POINT_REQUIRED | {"parent"}
_ABSENT_KEYS = frozenset({"kind", "rationale"})


def _reject_constant(value: str) -> object:
    raise BoundedFanoutError(f"non-finite JSON constant {value!r} is not allowed")


def _no_duplicate_keys(pairs: list[tuple[str, object]]) -> dict[str, object]:
    obj: dict[str, object] = {}
    for key, value in pairs:
        if key in obj:
            raise BoundedFanoutError(f"duplicate JSON key {key!r}")
        obj[key] = value
    return obj


def _as_object(value: object, what: str) -> dict[str, object]:
    if not isinstance(value, dict):
        raise BoundedFanoutError(f"{what} must be a JSON object")
    return value


def _as_str(value: object, what: str) -> str:
    if not isinstance(value, str) or not value.strip():
        raise BoundedFanoutError(f"{what} must be a non-empty string")
    return value


def _as_ceiling(value: object, what: str) -> int:
    # bool is an int subclass; True is not a ceiling declaration.
    if isinstance(value, bool) or not isinstance(value, int):
        raise BoundedFanoutError(f"{what} must be an integer ceiling")
    return value


def _as_kind(value: object, what: str) -> FanoutKind:
    text = _as_str(value, what)
    try:
        return FanoutKind(text)
    except ValueError:
        allowed = ", ".join(k.value for k in FanoutKind)
        raise BoundedFanoutError(f"{what} {text!r} is not one of: {allowed}") from None


def _as_axis(value: object, what: str) -> BoundAxis:
    text = _as_str(value, what)
    try:
        return BoundAxis(text)
    except ValueError:
        allowed = ", ".join(a.value for a in BoundAxis)
        raise BoundedFanoutError(f"{what} {text!r} is not one of: {allowed}") from None


def _check_keys(
    obj: dict[str, object], allowed: frozenset[str], required: frozenset[str], what: str
) -> None:
    unknown = sorted(set(obj) - allowed)
    if unknown:
        raise BoundedFanoutError(f"{what} has unknown keys: {', '.join(unknown)}")
    missing = sorted(required - set(obj))
    if missing:
        raise BoundedFanoutError(f"{what} is missing keys: {', '.join(missing)}")


def plan_from_json(text: str) -> FanoutPlan:
    """Parse a fan-out plan from strict JSON config text."""
    try:
        raw: object = json.loads(
            text,
            object_pairs_hook=_no_duplicate_keys,
            parse_constant=_reject_constant,
        )
    except BoundedFanoutError:
        raise
    except json.JSONDecodeError as exc:
        raise BoundedFanoutError(f"fan-out config is not valid JSON: {exc}") from exc

    root = _as_object(raw, "fan-out config")
    _check_keys(
        root,
        _PLAN_KEYS,
        frozenset({"name", "total_ceiling", "total_rationale", "points"}),
        "fan-out config",
    )

    raw_points = root["points"]
    if not isinstance(raw_points, list):
        raise BoundedFanoutError("points must be a JSON array")
    points: list[FanoutPoint] = []
    for index, raw_point in enumerate(raw_points):
        what = f"points[{index}]"
        obj = _as_object(raw_point, what)
        _check_keys(obj, _POINT_KEYS, _POINT_REQUIRED, what)
        parent_raw = obj.get("parent")
        points.append(
            FanoutPoint(
                name=_as_str(obj["name"], f"{what}.name"),
                kind=_as_kind(obj["kind"], f"{what}.kind"),
                ceiling=_as_ceiling(obj["ceiling"], f"{what}.ceiling"),
                rationale=_as_str(obj["rationale"], f"{what}.rationale"),
                bound_axis=_as_axis(obj["bound_axis"], f"{what}.bound_axis"),
                parent=None
                if parent_raw is None
                else _as_str(parent_raw, f"{what}.parent"),
            )
        )

    absent: list[AbsentKind] = []
    raw_absent = root.get("absent", [])
    if not isinstance(raw_absent, list):
        raise BoundedFanoutError("absent must be a JSON array")
    for index, raw_entry in enumerate(raw_absent):
        what = f"absent[{index}]"
        obj = _as_object(raw_entry, what)
        _check_keys(obj, _ABSENT_KEYS, _ABSENT_KEYS, what)
        absent.append(
            AbsentKind(
                kind=_as_kind(obj["kind"], f"{what}.kind"),
                rationale=_as_str(obj["rationale"], f"{what}.rationale"),
            )
        )

    return FanoutPlan(
        name=_as_str(root["name"], "name"),
        points=tuple(points),
        total_ceiling=_as_ceiling(root["total_ceiling"], "total_ceiling"),
        total_rationale=_as_str(root["total_rationale"], "total_rationale"),
        absent=tuple(absent),
    )
