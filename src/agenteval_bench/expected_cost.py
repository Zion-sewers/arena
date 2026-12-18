"""Expected-cost regression gate (arena#59).

Source: AIGUIDE ch.11 "From Compute to Cost" (O'Reilly, Nicole
Koenigstein), Table 11-3 pattern (adaptation). The chapter computes the
cost of an agentic workflow not as worst-case calls but as expected
calls per request:

    expected_calls(step) = P(triggered) x calls_when_triggered
                           x (1 - memoization_rate)

Production cost is driven by expected workload, not worst-case
execution, so accuracy without a cost budget is not a deployable
result. This module makes that a first-class eval dimension:

* Cost accounting: a benchmark run logs one StepEvent per
  (request, step): triggered?, gross calls issued, of which how many
  were served from memoization, and the deployment tier the step ran
  on. ``account_cost`` emits the per-step table (trigger probability,
  calls-when-triggered, memoization rate, expected calls) plus the
  per-request total.
* Regression gate: a benchmark declares an expected-calls budget per
  request. ``check_cost_budget`` FAILs a run over budget even when
  quality improved: cost regression is a first-class failure alongside
  quality regression. The quality delta is reported next to the
  verdict, never traded against it silently.
* Pareto reporting: ``pareto_frontier`` reduces (quality, expected
  cost) pairs to the non-dominated frontier, so comparisons happen on
  the frontier, not on quality alone.
* Topology awareness: every event records its DeploymentTier
  (managed API scales continuously, self-hosted rises in discrete GPU
  steps, the chapter's Figure 11-4 point). A step that ran on both
  tiers inside one run is reported as mixed-regime, never silently
  averaged into one regime.
* Memoization credit is measured, not assumed: the memoization rate
  is memoized calls over gross calls in the instrumented log, so an
  agent with decision caching earns exactly the (1 - rate) term its
  run produced.

Accounting identity (checked in the tests, not just asserted here):
with memoization_rate = memoized / gross over triggered requests,
expected_calls(step) equals net calls (gross minus memoized) divided
by total requests exactly. The decomposition is therefore a reading of
the measured total, not a model fitted to it: the three factors say
WHERE the cost sits (triggering, fan-out, cache misses), the product
is the measured mean.

What this module is NOT. It does not price calls: a managed-API call
and a self-hosted call are both one call here, and token counts are
out of scope for this unit (the budget unit is expected calls). It
does not infer trigger probabilities for steps a run did not log: a
step absent from the log is absent from the table, and a request with
no events still counts in the denominator only because the caller
declares the request count explicitly. The chapter's numeric example
is illustrative (unverified as a baseline); every number this module
prints is measured from the events it was given.

Everything is stdlib-only and deterministic; there is no model call
here.
"""

from __future__ import annotations

import json
import math
from dataclasses import dataclass
from enum import Enum


class DeploymentTier(str, Enum):
    """Which cost regime a step ran on (Figure 11-4 topology point)."""

    MANAGED_API = "managed_api"
    SELF_HOSTED = "self_hosted"


class CostGateVerdict(str, Enum):
    PASS = "PASS"
    FAIL = "FAIL"


def _check_str(value: str, field_name: str) -> str:
    if not isinstance(value, str) or not value:
        raise TypeError(f"{field_name} must be a non-empty str, got {value!r}")
    return value


def _check_int(value: int, field_name: str) -> int:
    if isinstance(value, bool) or not isinstance(value, int):
        raise TypeError(f"{field_name} must be an int, got {value!r}")
    return value


def _check_number(value: float, field_name: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise TypeError(f"{field_name} must be a number, got {value!r}")
    result = float(value)
    if not math.isfinite(result):
        raise ValueError(f"{field_name} must be finite, got {value!r}")
    return result


@dataclass(frozen=True)
class StepEvent:
    """One logged (request, step) observation from an instrumented run.

    ``calls`` is the gross number of calls the step issued for this
    request; ``memoized_calls`` is how many of those were served from
    memoization instead of executed. An untriggered step issued no
    calls by definition, so calls/memoized must both be 0 then: a log
    claiming otherwise is contradictory and refused, not averaged.
    """

    request: int
    step: str
    triggered: bool
    calls: int
    memoized_calls: int
    tier: DeploymentTier

    def __post_init__(self) -> None:
        _check_int(self.request, "request")
        if self.request < 0:
            raise ValueError(f"request must be >= 0, got {self.request}")
        _check_str(self.step, "step")
        if not isinstance(self.triggered, bool):
            raise TypeError(f"triggered must be a bool, got {self.triggered!r}")
        _check_int(self.calls, "calls")
        _check_int(self.memoized_calls, "memoized_calls")
        if not isinstance(self.tier, DeploymentTier):
            raise TypeError(f"tier must be a DeploymentTier, got {self.tier!r}")
        if self.calls < 0 or self.memoized_calls < 0:
            raise ValueError("calls and memoized_calls must be >= 0")
        if self.memoized_calls > self.calls:
            raise ValueError(
                f"memoized_calls ({self.memoized_calls}) exceeds calls ({self.calls})"
            )
        if not self.triggered and (self.calls or self.memoized_calls):
            raise ValueError(
                f"step {self.step!r} not triggered but logged "
                f"calls={self.calls} memoized_calls={self.memoized_calls}"
            )
        if self.triggered and self.calls == 0:
            raise ValueError(
                f"step {self.step!r} triggered but logged 0 calls; "
                "a triggered step issues at least one call"
            )

    @property
    def net_calls(self) -> int:
        """Calls actually executed: gross minus memoized."""
        return self.calls - self.memoized_calls


@dataclass(frozen=True)
class StepCost:
    """One row of the expected-calls table for a single step."""

    step: str
    tiers: tuple[DeploymentTier, ...]
    trigger_probability: float
    calls_when_triggered: float
    memoization_rate: float
    expected_calls: float

    @property
    def mixed_regime(self) -> bool:
        """True when the step ran on more than one tier in this run."""
        return len(self.tiers) > 1


@dataclass(frozen=True)
class CostReport:
    """The expected-calls table for one instrumented run."""

    requests: int
    steps: tuple[StepCost, ...]
    expected_calls_per_request: float

    @property
    def mixed_regime_steps(self) -> tuple[str, ...]:
        return tuple(s.step for s in self.steps if s.mixed_regime)

    def summary(self) -> str:
        lines = [
            (
                "Expected-cost table (arena#59): "
                f"{self.requests} requests, "
                f"expected_calls_per_request {self.expected_calls_per_request:.4f}"
            )
        ]
        for s in self.steps:
            tiers = "+".join(t.value for t in s.tiers)
            lines.append(
                f"  {s.step} [{tiers}]: "
                f"P(triggered) {s.trigger_probability:.4f} x "
                f"calls_when_triggered {s.calls_when_triggered:.4f} x "
                f"(1 - memoization_rate {s.memoization_rate:.4f}) = "
                f"expected_calls {s.expected_calls:.4f}"
            )
        if self.mixed_regime_steps:
            lines.append(
                "  mixed-regime steps (ran on both tiers, cost regimes "
                f"not comparable as one number): {', '.join(self.mixed_regime_steps)}"
            )
        return "\n".join(lines)

    def to_dict(self) -> dict[str, object]:
        return {
            "requests": self.requests,
            "expected_calls_per_request": self.expected_calls_per_request,
            "steps": [
                {
                    "step": s.step,
                    "tiers": [t.value for t in s.tiers],
                    "mixed_regime": s.mixed_regime,
                    "trigger_probability": s.trigger_probability,
                    "calls_when_triggered": s.calls_when_triggered,
                    "memoization_rate": s.memoization_rate,
                    "expected_calls": s.expected_calls,
                }
                for s in self.steps
            ],
            "mixed_regime_steps": list(self.mixed_regime_steps),
        }


def account_cost(events: tuple[StepEvent, ...], *, requests: int) -> CostReport:
    """Build the expected-calls table from an instrumented run log.

    ``requests`` is declared by the caller, never inferred from the
    log: a request that triggered nothing logs no events and would
    vanish from an inferred denominator, inflating every rate.
    Duplicate (request, step) events are refused: the log contract is
    one observation per pair, and a duplicate would double-count.
    """
    _check_int(requests, "requests")
    if requests <= 0:
        raise ValueError(f"requests must be > 0, got {requests}")
    if not events:
        raise ValueError("events must be non-empty; an unlogged run has no cost table")
    seen: set[tuple[int, str]] = set()
    by_step: dict[str, list[StepEvent]] = {}
    for event in events:
        if not isinstance(event, StepEvent):
            raise TypeError(f"events must be StepEvent, got {event!r}")
        if event.request >= requests:
            raise ValueError(
                f"event request {event.request} outside declared "
                f"request count {requests}"
            )
        key = (event.request, event.step)
        if key in seen:
            raise ValueError(f"duplicate event for request {event.request} step {event.step!r}")
        seen.add(key)
        by_step.setdefault(event.step, []).append(event)

    steps: list[StepCost] = []
    for step in sorted(by_step):
        rows = by_step[step]
        triggered = [r for r in rows if r.triggered]
        gross = sum(r.calls for r in triggered)
        memoized = sum(r.memoized_calls for r in triggered)
        trigger_probability = len(triggered) / requests
        calls_when_triggered = gross / len(triggered) if triggered else 0.0
        memoization_rate = memoized / gross if gross else 0.0
        expected = trigger_probability * calls_when_triggered * (1.0 - memoization_rate)
        tiers = tuple(sorted({r.tier for r in rows}, key=lambda t: t.value))
        steps.append(
            StepCost(
                step=step,
                tiers=tiers,
                trigger_probability=trigger_probability,
                calls_when_triggered=calls_when_triggered,
                memoization_rate=memoization_rate,
                expected_calls=expected,
            )
        )
    total = sum(s.expected_calls for s in steps)
    return CostReport(
        requests=requests,
        steps=tuple(steps),
        expected_calls_per_request=total,
    )


@dataclass(frozen=True)
class CostBudget:
    """A declared expected-calls budget per request for one benchmark."""

    max_expected_calls_per_request: float

    def __post_init__(self) -> None:
        value = _check_number(
            self.max_expected_calls_per_request, "max_expected_calls_per_request"
        )
        if value < 0:
            raise ValueError(f"budget must be >= 0, got {value}")
        object.__setattr__(self, "max_expected_calls_per_request", value)


@dataclass(frozen=True)
class CostGateReport:
    """Budget verdict with the quality context printed next to it."""

    verdict: CostGateVerdict
    expected_calls_per_request: float
    budget: float
    over_by: float
    quality: float | None
    quality_delta: float | None

    def summary(self) -> str:
        lines = [
            (
                f"cost gate: {self.verdict.value} "
                f"(expected_calls_per_request {self.expected_calls_per_request:.4f} "
                f"vs budget {self.budget:.4f}, over_by {self.over_by:.4f})"
            )
        ]
        if self.quality is not None:
            delta = (
                f", quality_delta {self.quality_delta:+.4f}"
                if self.quality_delta is not None
                else ""
            )
            lines.append(f"  quality {self.quality:.4f}{delta}")
        if self.verdict is CostGateVerdict.FAIL:
            lines.append(
                "  cost regression is a first-class failure: a quality "
                "gain does not buy back a blown budget"
            )
        return "\n".join(lines)

    def to_dict(self) -> dict[str, object]:
        return {
            "verdict": self.verdict.value,
            "expected_calls_per_request": self.expected_calls_per_request,
            "budget": self.budget,
            "over_by": self.over_by,
            "quality": self.quality,
            "quality_delta": self.quality_delta,
        }


def check_cost_budget(
    report: CostReport,
    budget: CostBudget,
    *,
    quality: float | None = None,
    baseline_quality: float | None = None,
) -> CostGateReport:
    """FAIL when expected calls per request exceed the declared budget.

    Equal to the budget passes: the budget is a ceiling, not a target
    to beat. Quality is reported, never netted against cost: a run
    that improves quality and blows the budget FAILs, with the quality
    delta printed so the trade is visible instead of silent.
    """
    if not isinstance(report, CostReport):
        raise TypeError(f"report must be a CostReport, got {report!r}")
    if not isinstance(budget, CostBudget):
        raise TypeError(f"budget must be a CostBudget, got {budget!r}")
    checked_quality = None if quality is None else _check_number(quality, "quality")
    checked_baseline = (
        None
        if baseline_quality is None
        else _check_number(baseline_quality, "baseline_quality")
    )
    if checked_baseline is not None and checked_quality is None:
        raise ValueError("baseline_quality without quality has no delta to report")
    # The ceiling is inclusive; the epsilon absorbs float summation
    # noise (0.8 x 1 x 0.75 sums to 0.6000000000000001) without letting
    # a real overage through: 1e-9 of a call is not a cost regression.
    excess = report.expected_calls_per_request - budget.max_expected_calls_per_request
    over_by = excess if excess > 1e-9 else 0.0
    verdict = CostGateVerdict.FAIL if excess > 1e-9 else CostGateVerdict.PASS
    delta = (
        checked_quality - checked_baseline
        if checked_quality is not None and checked_baseline is not None
        else None
    )
    return CostGateReport(
        verdict=verdict,
        expected_calls_per_request=report.expected_calls_per_request,
        budget=budget.max_expected_calls_per_request,
        over_by=over_by,
        quality=checked_quality,
        quality_delta=delta,
    )


@dataclass(frozen=True)
class QualityCostPoint:
    """One (quality, expected cost) pair for frontier comparison."""

    name: str
    quality: float
    expected_calls_per_request: float

    def __post_init__(self) -> None:
        _check_str(self.name, "name")
        object.__setattr__(self, "quality", _check_number(self.quality, "quality"))
        cost = _check_number(
            self.expected_calls_per_request, "expected_calls_per_request"
        )
        if cost < 0:
            raise ValueError(f"expected_calls_per_request must be >= 0, got {cost}")
        object.__setattr__(self, "expected_calls_per_request", cost)


@dataclass(frozen=True)
class ParetoReport:
    """Non-dominated frontier plus the dominated points, named."""

    frontier: tuple[QualityCostPoint, ...]
    dominated: tuple[QualityCostPoint, ...]

    def summary(self) -> str:
        lines = ["Cost-vs-quality Pareto frontier:"]
        for p in self.frontier:
            lines.append(
                f"  frontier {p.name}: quality {p.quality:.4f}, "
                f"expected_calls_per_request {p.expected_calls_per_request:.4f}"
            )
        for p in self.dominated:
            lines.append(
                f"  dominated {p.name}: quality {p.quality:.4f}, "
                f"expected_calls_per_request {p.expected_calls_per_request:.4f}"
            )
        return "\n".join(lines)


def _dominates(a: QualityCostPoint, b: QualityCostPoint) -> bool:
    return (
        a.quality >= b.quality
        and a.expected_calls_per_request <= b.expected_calls_per_request
        and (
            a.quality > b.quality
            or a.expected_calls_per_request < b.expected_calls_per_request
        )
    )


def pareto_frontier(points: tuple[QualityCostPoint, ...]) -> ParetoReport:
    """Reduce (quality, cost) pairs to the non-dominated frontier.

    Higher quality and lower expected cost are better. Equal points
    dominate neither each other nor themselves: both stay on the
    frontier, because dropping one would hide a real alternative.
    Frontier order is by expected cost ascending, then name.
    """
    if not points:
        raise ValueError("points must be non-empty")
    names: set[str] = set()
    for point in points:
        if not isinstance(point, QualityCostPoint):
            raise TypeError(f"points must be QualityCostPoint, got {point!r}")
        if point.name in names:
            raise ValueError(f"duplicate point name {point.name!r}")
        names.add(point.name)
    frontier = tuple(
        sorted(
            (
                p
                for p in points
                if not any(_dominates(other, p) for other in points if other is not p)
            ),
            key=lambda p: (p.expected_calls_per_request, p.name),
        )
    )
    frontier_names = {p.name for p in frontier}
    dominated = tuple(
        sorted(
            (p for p in points if p.name not in frontier_names),
            key=lambda p: (p.expected_calls_per_request, p.name),
        )
    )
    return ParetoReport(frontier=frontier, dominated=dominated)


_EVENT_KEYS = frozenset(
    {"request", "step", "triggered", "calls", "memoized_calls", "tier"}
)


def events_from_json(text: str) -> tuple[tuple[StepEvent, ...], int]:
    """Parse a recorded run log: {"requests": N, "events": [...]}.

    Strict at the boundary: unknown or missing keys, wrong types, and
    unknown tier names are refused with the field named. Nothing is
    coerced from strings.
    """
    try:
        raw = json.loads(text)
    except json.JSONDecodeError as e:
        raise ValueError(f"invalid JSON: {e}") from e
    if not isinstance(raw, dict):
        raise TypeError(f"run log must be a JSON object, got {type(raw).__name__}")
    if set(raw) != {"requests", "events"}:
        raise ValueError(
            f"run log keys must be exactly requests/events, got {sorted(raw)}"
        )
    requests = raw["requests"]
    if isinstance(requests, bool) or not isinstance(requests, int):
        raise TypeError(f"requests must be an int, got {requests!r}")
    raw_events = raw["events"]
    if not isinstance(raw_events, list):
        raise TypeError(f"events must be a list, got {type(raw_events).__name__}")
    events: list[StepEvent] = []
    for index, item in enumerate(raw_events):
        if not isinstance(item, dict):
            raise TypeError(f"events[{index}] must be an object")
        if set(item) != _EVENT_KEYS:
            raise ValueError(
                f"events[{index}] keys must be exactly "
                f"{sorted(_EVENT_KEYS)}, got {sorted(item)}"
            )
        tier_raw = item["tier"]
        try:
            tier = DeploymentTier(tier_raw)
        except ValueError:
            raise ValueError(
                f"events[{index}].tier must be one of "
                f"{[t.value for t in DeploymentTier]}, got {tier_raw!r}"
            ) from None
        try:
            events.append(
                StepEvent(
                    request=item["request"],
                    step=item["step"],
                    triggered=item["triggered"],
                    calls=item["calls"],
                    memoized_calls=item["memoized_calls"],
                    tier=tier,
                )
            )
        except (TypeError, ValueError) as e:
            raise ValueError(f"events[{index}]: {e}") from e
    return tuple(events), requests
