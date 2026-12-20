"""Bounded fan-out gate and runner (arena#90).

Every parallel fan-out point in an eval harness declares an explicit
ceiling, the resource axis that bounds it, its scope, and a rationale,
before any case runs. Judge-call fan-out (bound by API rate limits
and cost) and compute fan-out (bound by CPU and memory) carry separate
ceilings with separate rationales: one global ceiling cannot serve
both, and the config schema has no global-ceiling shape to hide in.

Scope is explicit because it decides what a ceiling means. A GLOBAL
ceiling caps concurrent work at that point across the whole run: 4
concurrent judge calls per provider key stays 4 no matter how many
case workers ask. A PER_PARENT ceiling caps each parent worker's
fan-out, so it multiplies: 8 case workers each spawning 4 judge calls
is 32 judge calls, and the audit prices that product into the total.

Declarations are not trusted as prose. ``audit_plan`` checks them
deterministically against a declared total ceiling.
``audit_source_tree`` ties declarations to reality: every executor
construction in the source tree must carry a ``# fanout: <point>``
marker naming a declared point (or be this runner itself), so an
undeclared fan-out site fails the gate instead of staying invisible.
``FanoutRuntime`` enforces ceilings at runtime with shared semaphores
per global point plus one for the total, refuses a failing plan
before any item runs, and submits work in a bounded window so queued
futures do not grow with case count. A 10x case count cannot grow
the worker count anywhere: not at one point, not nested, not under
concurrent invocation of the same point.

Mechanism source: Fluent Python 2e, ch.20 "Concurrent Executors"
(established: the stdlib default ``min(32, os.cpu_count() + 4)`` and
its stated rationale; adaptation: the declaration schema, scope
semantics, judge/compute separation, and discovery audit are this
harness's own). Synthetic fixtures prove the gate mechanics; they do
not prove any real provider's rate limit.
"""

from __future__ import annotations

import ast
import contextvars
import io
import json
import threading
import tokenize
from collections import deque
from collections.abc import Callable, Iterable, Sequence
from concurrent.futures import Future, ThreadPoolExecutor
from dataclasses import dataclass
from enum import Enum
from pathlib import Path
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


class CeilingScope(Enum):
    """What a ceiling caps.

    GLOBAL: concurrent work at the point across the whole run.
    PER_PARENT: fan-out per parent worker; multiplies under nesting
    and is priced as a product in the worst case.
    """

    GLOBAL = "global"
    PER_PARENT = "per_parent"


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

# Every kind must be accounted for in every plan, either declared as a
# fan-out point or declared absent with a rationale. Silence about a
# kind is how an unbounded fan-out ships.
_REQUIRED_KINDS: tuple[FanoutKind, ...] = tuple(FanoutKind)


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
    UNDECLARED_FANOUT_SITE = "undeclared_fanout_site"
    UNBOUNDED_EXECUTOR_SITE = "unbounded_executor_site"
    CEILING_MISMATCH_AT_SITE = "ceiling_mismatch_at_site"


def _check_ceiling_type(value: object, what: str) -> None:
    if isinstance(value, bool) or not isinstance(value, int):
        raise BoundedFanoutError(f"{what} must be an integer ceiling")


def _check_text_type(value: object, what: str) -> None:
    if not isinstance(value, str):
        raise BoundedFanoutError(f"{what} must be a string")


@dataclass(frozen=True)
class FanoutPoint:
    """One parallel fan-out point and its declared ceiling."""

    name: str
    kind: FanoutKind
    ceiling: int
    rationale: str
    bound_axis: BoundAxis
    parent: str | None = None
    scope: CeilingScope = CeilingScope.GLOBAL

    def __post_init__(self) -> None:
        _check_text_type(self.name, "point name")
        _check_ceiling_type(self.ceiling, f"ceiling of {self.name!r}")
        _check_text_type(self.rationale, f"rationale of {self.name!r}")
        if not isinstance(self.kind, FanoutKind):
            raise BoundedFanoutError(f"kind of {self.name!r} must be a FanoutKind")
        if not isinstance(self.bound_axis, BoundAxis):
            raise BoundedFanoutError(f"bound_axis of {self.name!r} must be a BoundAxis")
        if not isinstance(self.scope, CeilingScope):
            raise BoundedFanoutError(f"scope of {self.name!r} must be a CeilingScope")
        if self.parent is not None:
            _check_text_type(self.parent, f"parent of {self.name!r}")


@dataclass(frozen=True)
class AbsentKind:
    """Explicit declaration that a kind does not fan out here."""

    kind: FanoutKind
    rationale: str

    def __post_init__(self) -> None:
        if not isinstance(self.kind, FanoutKind):
            raise BoundedFanoutError("absent kind must be a FanoutKind")
        _check_text_type(self.rationale, "absent-kind rationale")


@dataclass(frozen=True)
class FanoutPlan:
    """All fan-out points of one harness run, plus a total ceiling.

    ``total_ceiling`` bounds the worst-case in-flight worker count
    with per-parent products priced in, so raising one point's
    ceiling forces a conscious decision about the total.
    """

    name: str
    points: tuple[FanoutPoint, ...]
    total_ceiling: int
    total_rationale: str
    absent: tuple[AbsentKind, ...] = ()

    def __post_init__(self) -> None:
        _check_text_type(self.name, "plan name")
        _check_ceiling_type(self.total_ceiling, "total ceiling")
        _check_text_type(self.total_rationale, "total rationale")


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
    scope: CeilingScope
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

    A global point contributes its ceiling once. A per-parent point
    contributes ``parent_workers * ceiling``. The total is the sum
    over points, since roots and phases may overlap. Iterative, so
    adversarially deep parent chains return a number or None, never
    a RecursionError. None when the structure is broken (duplicate
    name, invalid ceiling, unknown parent, cycle).
    """
    by_name: dict[str, FanoutPoint] = {}
    for point in points:
        if point.name in by_name or point.ceiling < 1:
            return None
        by_name[point.name] = point
    for point in points:
        if point.parent is not None and point.parent not in by_name:
            return None

    workers: dict[str, int] = {}
    remaining = dict(by_name)
    while remaining:
        progressed = False
        for name, point in list(remaining.items()):
            if point.parent is not None and point.parent not in workers:
                continue
            if point.scope is CeilingScope.GLOBAL or point.parent is None:
                workers[name] = point.ceiling
            else:
                workers[name] = workers[point.parent] * point.ceiling
            del remaining[name]
            progressed = True
        if not progressed:
            return None  # parent cycle
    return sum(workers.values())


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

    names = {p.name for p in plan.points}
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
        if point.parent is not None and point.parent not in names:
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
    has_unknown_parent = any(
        p.parent is not None and p.parent not in names for p in plan.points
    )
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
                f"worst-case fan-out is {worst} workers in flight, "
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


# --- Discovery: tie declarations to actual executor sites ---------------
# Every ThreadPoolExecutor / ProcessPoolExecutor construction in the
# source tree must be declared. A site declares itself with a comment
# on its own line or within three lines above:
#   # fanout: <point-name>     (must name a point in the plan)
#   # fanout-runner            (this module's audited runner only)
# Anything else is an undeclared fan-out, and a site without an
# explicit max_workers is unbounded by construction.

_EXECUTOR_NAMES = frozenset({"ThreadPoolExecutor", "ProcessPoolExecutor"})


@dataclass(frozen=True)
class ExecutorSite:
    path: str
    line: int
    executor: str
    marker: str | None  # declared point name, "fanout-runner", or None
    bounded: bool  # explicit max_workers present and not None
    literal_ceiling: int | None  # max_workers literal value, if written as one


def _comment_markers(source: str) -> dict[int, str]:
    markers: dict[int, str] = {}
    try:
        tokens = tokenize.generate_tokens(io.StringIO(source).readline)
        for tok in tokens:
            if tok.type != tokenize.COMMENT:
                continue
            text = tok.string.lstrip("#").strip()
            if text.startswith("fanout:"):
                markers[tok.start[0]] = text[len("fanout:") :].strip()
            elif text.startswith("fanout-runner"):
                markers[tok.start[0]] = "fanout-runner"
    except (tokenize.TokenError, SyntaxError, IndentationError):
        return markers
    return markers


def find_executor_sites(root: Path) -> tuple[ExecutorSite, ...]:
    """Find every executor construction under ``root`` via AST."""
    sites: list[ExecutorSite] = []
    for path in sorted(root.rglob("*.py")):
        try:
            source = path.read_text(encoding="utf-8")
            tree = ast.parse(source)
        except (OSError, SyntaxError, UnicodeDecodeError):
            continue
        markers = _comment_markers(source)
        aliases: dict[str, str] = {}
        for node in ast.walk(tree):
            if isinstance(node, ast.ImportFrom):
                for alias in node.names:
                    if alias.name in _EXECUTOR_NAMES:
                        aliases[alias.asname or alias.name] = alias.name
        for node in ast.walk(tree):
            if not isinstance(node, ast.Call):
                continue
            func = node.func
            if isinstance(func, ast.Name):
                executor = aliases.get(func.id, func.id)
            elif isinstance(func, ast.Attribute):
                executor = func.attr
            else:
                continue
            if executor not in _EXECUTOR_NAMES:
                continue
            max_workers = next(
                (kw.value for kw in node.keywords if kw.arg == "max_workers"), None
            )
            bounded = max_workers is not None and not (
                isinstance(max_workers, ast.Constant) and max_workers.value is None
            )
            literal_ceiling = (
                max_workers.value
                if isinstance(max_workers, ast.Constant)
                and isinstance(max_workers.value, int)
                and not isinstance(max_workers.value, bool)
                else None
            )
            marker = next(
                (markers[line] for line in range(node.lineno, node.lineno - 4, -1)
                 if line in markers),
                None,
            )
            sites.append(
                ExecutorSite(
                    path=str(path),
                    line=node.lineno,
                    executor=executor,
                    marker=marker,
                    bounded=bounded,
                    literal_ceiling=literal_ceiling,
                )
            )
    return tuple(sites)


def audit_source_tree(plan: FanoutPlan, root: Path) -> tuple[Finding, ...]:
    """Fail on any executor site the plan does not declare."""
    declared = {p.name: p for p in plan.points}
    findings: list[Finding] = []
    for site in find_executor_sites(root):
        subject = f"{site.path}:{site.line}"
        if not site.bounded:
            findings.append(
                Finding(
                    FindingKind.UNBOUNDED_EXECUTOR_SITE,
                    subject,
                    f"{site.executor} constructed without an explicit "
                    "max_workers ceiling",
                )
            )
        if site.marker is None:
            findings.append(
                Finding(
                    FindingKind.UNDECLARED_FANOUT_SITE,
                    subject,
                    f"{site.executor} site carries no '# fanout: <point>' "
                    "marker naming a declared fan-out point",
                )
            )
        elif site.marker == "fanout-runner":
            if Path(site.path).name != "bounded_fanout.py":
                findings.append(
                    Finding(
                        FindingKind.UNDECLARED_FANOUT_SITE,
                        subject,
                        "'# fanout-runner' exemption is only valid inside "
                        "bounded_fanout.py itself",
                    )
                )
        elif site.marker not in declared:
            findings.append(
                Finding(
                    FindingKind.UNDECLARED_FANOUT_SITE,
                    subject,
                    f"fan-out marker names {site.marker!r}, which the plan "
                    "does not declare",
                )
            )
        elif (
            site.literal_ceiling is not None
            and site.literal_ceiling != declared[site.marker].ceiling
        ):
            findings.append(
                Finding(
                    FindingKind.CEILING_MISMATCH_AT_SITE,
                    subject,
                    f"site constructs {site.executor} with "
                    f"max_workers={site.literal_ceiling}, but point "
                    f"{site.marker!r} declares ceiling "
                    f"{declared[site.marker].ceiling}",
                )
            )
    return tuple(findings)


# --- Runtime enforcement -------------------------------------------------
# One FanoutRuntime per harness run. Global points share one semaphore
# across every invocation, nested or concurrent, so the ceiling is a
# run-wide cap and not a per-call pool size. The total ceiling has
# its own semaphore across all points. Per-parent points get a fresh
# pool per invocation, which is their declared semantics; the total
# semaphore still bounds the sum.

_active_points: contextvars.ContextVar[frozenset[str]] = contextvars.ContextVar(
    "bounded_fanout_active", default=frozenset()
)


class FanoutRuntime:
    """Enforces one audited plan across a whole harness run."""

    def __init__(self, plan: FanoutPlan) -> None:
        require_bounded(plan)
        self._plan = plan
        self._points = {p.name: p for p in plan.points}
        self._semaphores = {
            p.name: threading.Semaphore(p.ceiling)
            for p in plan.points
            if p.scope is CeilingScope.GLOBAL
        }
        self._total = threading.Semaphore(plan.total_ceiling)
        self._lock = threading.Lock()
        self._inflight: dict[str, int] = {p.name: 0 for p in plan.points}
        self._peak: dict[str, int] = {p.name: 0 for p in plan.points}
        self._total_inflight = 0
        self._total_peak = 0

    @property
    def plan(self) -> FanoutPlan:
        return self._plan

    def peak_inflight(self, point_name: str) -> int:
        """Highest measured concurrent work at a point so far."""
        with self._lock:
            return self._peak[point_name]

    @property
    def total_peak_inflight(self) -> int:
        with self._lock:
            return self._total_peak

    def run(
        self, point_name: str, items: Iterable[T], fn: Callable[[T], R]
    ) -> RunResult[R]:
        """Run ``fn`` over ``items`` under the point's declared ceiling.

        Items are consumed lazily and at most ``2 * ceiling`` futures
        are outstanding, so queued work does not grow with case
        count. Results keep input order. On the first exception in
        input order, not-yet-started work is cancelled and the
        exception propagates. Re-entering the same point from inside
        its own work raises instead of deadlocking on its semaphore.
        """
        point = self._points.get(point_name)
        if point is None:
            raise BoundedFanoutError(
                f"fan-out point {point_name!r} is not declared in plan "
                f"{self._plan.name!r}"
            )
        if point_name in _active_points.get():
            raise BoundedFanoutError(
                f"fan-out point {point_name!r} re-entered from inside its "
                "own work; declare a separate nested point instead"
            )
        semaphore = self._semaphores.get(point_name)
        run_peak = 0
        run_inflight = 0
        workers: set[int] = set()
        workers_lock = threading.Lock()
        count = 0

        def wrapped(item: T) -> R:
            nonlocal run_peak, run_inflight
            if semaphore is not None:
                semaphore.acquire()
            self._total.acquire()
            with self._lock:
                self._inflight[point_name] += 1
                self._peak[point_name] = max(
                    self._peak[point_name], self._inflight[point_name]
                )
                self._total_inflight += 1
                self._total_peak = max(self._total_peak, self._total_inflight)
            with workers_lock:
                workers.add(threading.get_ident())
                run_inflight += 1
                run_peak = max(run_peak, run_inflight)
            token = _active_points.set(_active_points.get() | {point_name})
            try:
                return fn(item)
            finally:
                with workers_lock:
                    run_inflight -= 1
                _active_points.reset(token)
                with self._lock:
                    self._inflight[point_name] -= 1
                    self._total_inflight -= 1
                self._total.release()
                if semaphore is not None:
                    semaphore.release()

        window = max(1, 2 * point.ceiling)
        results: list[R] = []
        pending: deque[Future[R]] = deque()
        # fanout-runner: max_workers is the declared point ceiling,
        # and the plan was audited before any item ran.
        with ThreadPoolExecutor(
            max_workers=point.ceiling,
            thread_name_prefix=f"bounded-{point.name}",
        ) as pool:
            try:
                for item in items:
                    count += 1
                    ctx = contextvars.copy_context()
                    pending.append(pool.submit(ctx.run, wrapped, item))
                    if len(pending) >= window:
                        results.append(pending.popleft().result())
                while pending:
                    results.append(pending.popleft().result())
            except BaseException:
                for future in pending:
                    future.cancel()
                raise

        return RunResult(
            point_name=point.name,
            ceiling=point.ceiling,
            scope=point.scope,
            items=count,
            peak_inflight=run_peak,
            distinct_workers=len(workers),
            results=tuple(results),
        )


def run_bounded(
    plan: FanoutPlan,
    point_name: str,
    items: Iterable[T],
    fn: Callable[[T], R],
) -> RunResult[R]:
    """Single-invocation convenience over ``FanoutRuntime``.

    Global ceilings are enforced across invocations only when the
    invocations share one runtime; nested or concurrent fan-out must
    use ``FanoutRuntime`` directly so the semaphore is shared.
    """
    return FanoutRuntime(plan).run(point_name, items, fn)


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
_POINT_KEYS = _POINT_REQUIRED | {"parent", "scope"}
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
    _check_ceiling_type(value, what)
    assert isinstance(value, int)
    return value


def _as_enum(value: object, what: str, enum: type[Enum]) -> Enum:
    text = _as_str(value, what)
    try:
        return enum(text)
    except ValueError:
        allowed = ", ".join(str(member.value) for member in enum)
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
        kind = _as_enum(obj["kind"], f"{what}.kind", FanoutKind)
        axis = _as_enum(obj["bound_axis"], f"{what}.bound_axis", BoundAxis)
        scope = (
            _as_enum(obj["scope"], f"{what}.scope", CeilingScope)
            if "scope" in obj
            else CeilingScope.GLOBAL
        )
        assert isinstance(kind, FanoutKind)
        assert isinstance(axis, BoundAxis)
        assert isinstance(scope, CeilingScope)
        points.append(
            FanoutPoint(
                name=_as_str(obj["name"], f"{what}.name"),
                kind=kind,
                ceiling=_as_ceiling(obj["ceiling"], f"{what}.ceiling"),
                rationale=_as_str(obj["rationale"], f"{what}.rationale"),
                bound_axis=axis,
                parent=None
                if parent_raw is None
                else _as_str(parent_raw, f"{what}.parent"),
                scope=scope,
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
        kind = _as_enum(obj["kind"], f"{what}.kind", FanoutKind)
        assert isinstance(kind, FanoutKind)
        absent.append(
            AbsentKind(
                kind=kind,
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
