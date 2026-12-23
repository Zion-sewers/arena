"""Bounded fan-out: every parallel fan-out declares its ceiling (arena#90).

The failure this closes: a concurrency level chosen implicitly. The
stdlib ``ThreadPoolExecutor`` default (``min(32, os.cpu_count() + 4)``)
scales with the machine, not with the resource that actually binds the
work, and a fan-out sized by the input (one worker per case) grows
without bound as the suite grows. Neither carries a stated reason, so
nobody can tell whether the number protects a provider quota, a CPU
budget, or nothing at all.

The contract here is declaration before dispatch:

* Every fan-out point declares ``{ceiling, rationale, bound_axis}``.
  A missing ceiling or rationale is unrepresentable in the typed
  config and rejected at the YAML boundary, before any case runs.
* Judge-call fan-out and compute (case-dispatch) fan-out carry
  SEPARATE declarations. They bind on different resources (provider
  rate limits and per-call cost versus CPU and thread-safety), so one
  global ceiling cannot serve both: the judge declaration must bind
  on ``RATE_LIMIT_COST`` and the case-dispatch declaration on ``CPU``
  or ``MEMORY``, which makes a single shared declaration invalid by
  construction rather than by review convention.
* Dispatch goes through :func:`bounded_map`, the only fan-out
  primitive: the worker count is ``min(ceiling, item_count)`` and
  never a function of suite size beyond that cap. Injecting 10x the
  cases cannot raise the worker count anywhere.

Defaults are sequential (ceiling 1) with the rationale recorded in
:func:`default_fanout_config`: raising a ceiling is an explicit,
reviewed act with its own rationale, never an implicit default.

Limits, stated plainly. This harness has no LLM-judge transport yet
(the runner refuses judge-assigned cases rather than fake their
provenance), so the judge-call ceiling is declared and validated
before every run but not yet exercised by a dispatch; the transport,
when it lands, must dispatch through :func:`bounded_map` with
``config.judge_calls``. ``bounded_map`` submits one future per item,
so queued-future memory is O(item_count) even though live workers
are capped; the ceiling bounds concurrency, not queue length.
"""

from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from enum import Enum
from typing import TypeVar

T = TypeVar("T")
R = TypeVar("R")


class FanOutError(ValueError):
    """A fan-out declaration is missing, malformed, or mis-bound."""


class BoundAxis(Enum):
    """The resource a ceiling protects. One axis per declaration."""

    RATE_LIMIT_COST = "rate_limit_cost"
    CPU = "cpu"
    MEMORY = "memory"


class FanOutPoint(Enum):
    """The fan-out points the harness config must declare."""

    JUDGE_CALLS = "judge_calls"
    CASE_DISPATCH = "case_dispatch"


# Which axes each point may bind on. Judge calls are bounded by the
# provider (quota, per-call cost); case dispatch is bounded by local
# compute. The disjoint axis sets are what make a single global
# declaration for both points invalid by construction.
_ALLOWED_AXES: dict[FanOutPoint, frozenset[BoundAxis]] = {
    FanOutPoint.JUDGE_CALLS: frozenset({BoundAxis.RATE_LIMIT_COST}),
    FanOutPoint.CASE_DISPATCH: frozenset({BoundAxis.CPU, BoundAxis.MEMORY}),
}


@dataclass(frozen=True)
class FanOutCeiling:
    """One fan-out point's declared ceiling, rationale, and bound axis."""

    ceiling: int
    rationale: str
    bound_axis: BoundAxis

    def __post_init__(self) -> None:
        _validate_ceiling_fields(self.ceiling, self.rationale, self.bound_axis)

    def validate(self) -> None:
        """Re-check the declaration.

        Runs at construction and again before dispatch, so a
        declaration mutated past the frozen-dataclass guard (for
        example via ``object.__setattr__``) is still refused before
        any work fans out. The gate itself calls the module-level
        field check directly, never this method, so a subclass
        overriding ``validate`` cannot waive it.
        """
        _validate_ceiling_fields(self.ceiling, self.rationale, self.bound_axis)


def _validate_ceiling_fields(
    ceiling: object, rationale: object, bound_axis: object
) -> None:
    """The declaration check, as a plain function of the fields.

    Deliberately not a method dispatch: validation that a subclass
    can override is validation the checked object controls.
    """
    if type(ceiling) is not int:
        raise FanOutError(
            f"fan-out ceiling {ceiling!r} is not an integer worker count"
        )
    if ceiling < 1:
        raise FanOutError(
            f"fan-out ceiling {ceiling} must be >= 1: a ceiling of "
            "zero is not a bound, it is a deadlock declared in config"
        )
    if type(rationale) is not str or not rationale.strip():
        raise FanOutError(
            "fan-out declaration carries no rationale: every ceiling "
            "must state which resource it protects and why this number"
        )
    if not isinstance(bound_axis, BoundAxis):
        raise FanOutError(f"fan-out bound_axis {bound_axis!r} is not a BoundAxis")


@dataclass(frozen=True)
class FanOutConfig:
    """Separate ceiling declarations for judge calls and case dispatch.

    There is deliberately no single global ceiling field: the two
    points bind on different resources and must be reasoned about,
    and raised, separately.
    """

    judge_calls: FanOutCeiling
    case_dispatch: FanOutCeiling

    def __post_init__(self) -> None:
        validate_fanout_config(self)

    def validate(self) -> None:
        """Refuse any config that is not two valid, separate declarations.

        Convenience wrapper only: the runner and suite construction
        call :func:`validate_fanout_config` directly, so a subclass
        overriding this method cannot waive the gate.
        """
        validate_fanout_config(self)

    def as_dict(self) -> dict[str, dict[str, int | str]]:
        """JSON-shaped provenance for run records."""
        return {
            point.value: {
                "ceiling": declaration.ceiling,
                "rationale": declaration.rationale,
                "bound_axis": declaration.bound_axis.value,
            }
            for point, declaration in (
                (FanOutPoint.JUDGE_CALLS, self.judge_calls),
                (FanOutPoint.CASE_DISPATCH, self.case_dispatch),
            )
        }


def validate_fanout_config(config: FanOutConfig) -> None:
    """Refuse any config that is not two valid, separate declarations.

    A plain function of the fields, deliberately not a method
    dispatch: the runner and suite construction call this directly,
    so a subclass overriding ``validate`` (or a declaration subclass
    doing the same) cannot waive the gate.
    """
    if type(config) is not FanOutConfig:
        raise FanOutError(
            f"fan_out {config!r} is not a FanOutConfig declaring "
            "judge_calls and case_dispatch ceilings"
        )
    for point, declaration in (
        (FanOutPoint.JUDGE_CALLS, config.judge_calls),
        (FanOutPoint.CASE_DISPATCH, config.case_dispatch),
    ):
        if type(declaration) is not FanOutCeiling:
            raise FanOutError(
                f"fan_out.{point.value} is missing or not a "
                "FanOutCeiling declaration: every fan-out point must "
                "declare ceiling, rationale, and bound_axis before "
                "any case runs"
            )
        _validate_ceiling_fields(
            declaration.ceiling, declaration.rationale, declaration.bound_axis
        )
        allowed = _ALLOWED_AXES[point]
        if declaration.bound_axis not in allowed:
            raise FanOutError(
                f"fan_out.{point.value} binds on "
                f"{declaration.bound_axis.value!r}, expected one of "
                f"{sorted(axis.value for axis in allowed)}: judge-call "
                "and compute fan-out bind on different resources and "
                "carry separate ceilings, never one global ceiling"
            )
    if config.judge_calls is config.case_dispatch:
        raise FanOutError(
            "fan_out.judge_calls and fan_out.case_dispatch are the "
            "same declaration object: one global ceiling cannot "
            "serve both points"
        )


def default_fanout_config() -> FanOutConfig:
    """The shipped declarations: sequential until a rationale says else."""
    return FanOutConfig(
        judge_calls=FanOutCeiling(
            ceiling=1,
            rationale=(
                "No judge transport exists in this harness yet; when it "
                "lands, provider rate limits and per-call cost bound "
                "judge concurrency, so the ceiling starts at one until "
                "a provider quota is recorded."
            ),
            bound_axis=BoundAxis.RATE_LIMIT_COST,
        ),
        case_dispatch=FanOutCeiling(
            ceiling=1,
            rationale=(
                "Sequential case dispatch preserves suite order and "
                "does not assume the agent function is thread-safe; "
                "raise only with a recorded CPU and thread-safety "
                "rationale for the agent under test."
            ),
            bound_axis=BoundAxis.CPU,
        ),
    )


def _parse_ceiling(point: FanOutPoint, raw: object) -> FanOutCeiling:
    if not isinstance(raw, Mapping):
        raise FanOutError(
            f"fan_out.{point.value} must be a mapping declaring "
            "ceiling, rationale, and bound_axis"
        )
    keys = set(raw.keys())
    expected = {"ceiling", "rationale", "bound_axis"}
    if keys != expected:
        raise FanOutError(
            f"fan_out.{point.value} declares keys {sorted(map(str, keys))}, "
            f"expected exactly {sorted(expected)}: a missing ceiling or "
            "rationale is refused, and an unknown key is a typo that "
            "would silently drop a declaration"
        )
    ceiling = raw["ceiling"]
    rationale = raw["rationale"]
    bound_axis_raw = raw["bound_axis"]
    if not isinstance(bound_axis_raw, str):
        raise FanOutError(
            f"fan_out.{point.value}.bound_axis {bound_axis_raw!r} is not "
            f"one of {[axis.value for axis in BoundAxis]}"
        )
    try:
        bound_axis = BoundAxis(bound_axis_raw)
    except ValueError:
        raise FanOutError(
            f"fan_out.{point.value}.bound_axis {bound_axis_raw!r} is not "
            f"one of {[axis.value for axis in BoundAxis]}"
        ) from None
    if type(ceiling) is not int:
        raise FanOutError(
            f"fan_out.{point.value}.ceiling {ceiling!r} is not an "
            "integer worker count"
        )
    if not isinstance(rationale, str):
        raise FanOutError(
            f"fan_out.{point.value}.rationale must be text stating why "
            "this ceiling protects its bound resource"
        )
    return FanOutCeiling(
        ceiling=ceiling, rationale=rationale, bound_axis=bound_axis
    )


def parse_fanout_config(raw: object) -> FanOutConfig:
    """Parse the suite YAML ``fan_out`` mapping, strictly.

    Both points must be declared, each with exactly ceiling,
    rationale, and bound_axis. Anything missing, extra, or mistyped
    is refused here, at load time, before any case can run.
    """
    if not isinstance(raw, Mapping):
        raise FanOutError(
            "fan_out must be a mapping declaring judge_calls and "
            "case_dispatch ceilings"
        )
    keys = set(raw.keys())
    expected = {point.value for point in FanOutPoint}
    if keys != expected:
        raise FanOutError(
            f"fan_out declares points {sorted(map(str, keys))}, expected "
            f"exactly {sorted(expected)}: every fan-out point declares "
            "its own ceiling, and an unknown point is a typo that "
            "would silently drop one"
        )
    return FanOutConfig(
        judge_calls=_parse_ceiling(
            FanOutPoint.JUDGE_CALLS, raw[FanOutPoint.JUDGE_CALLS.value]
        ),
        case_dispatch=_parse_ceiling(
            FanOutPoint.CASE_DISPATCH, raw[FanOutPoint.CASE_DISPATCH.value]
        ),
    )


def _require_declaration(declaration: object) -> None:
    """Exact-type gate for a declaration about to be read.

    Field reads on a subclass are polymorphic (a property can
    answer one value to validation and another to dispatch), so the
    gate accepts only the exact declaration type. Subclassing a
    ceiling declaration is not an extension point.
    """
    if type(declaration) is not FanOutCeiling:
        raise FanOutError(
            f"fan-out declaration {declaration!r} is not exactly a "
            "FanOutCeiling: subclassed declarations are refused "
            "because their field reads cannot be trusted"
        )


def worker_count(declaration: FanOutCeiling, item_count: int) -> int:
    """Live workers a dispatch will use: the ceiling, never the input."""
    _require_declaration(declaration)
    _validate_ceiling_fields(
        declaration.ceiling, declaration.rationale, declaration.bound_axis
    )
    if item_count < 0:
        raise FanOutError(f"item_count {item_count} must be >= 0")
    return min(declaration.ceiling, item_count)


def bounded_map(
    items: Sequence[T],
    fn: Callable[[T], R],
    declaration: FanOutCeiling,
) -> list[R]:
    """Map ``fn`` over ``items`` under a declared ceiling, in order.

    The worker count is ``min(ceiling, len(items))`` regardless of
    input size: 10x the items cannot raise it. Results keep input
    order. A ceiling of one runs inline with no threads, preserving
    sequential semantics exactly. With a ceiling above one, ``fn``
    must be thread-safe, and a failure surfaces at its input position
    after later items may already have run; that trade is part of
    the rationale a raised ceiling must record.
    """
    _require_declaration(declaration)
    _validate_ceiling_fields(
        declaration.ceiling, declaration.rationale, declaration.bound_axis
    )
    if declaration.ceiling == 1 or len(items) <= 1:
        return [fn(item) for item in items]
    with ThreadPoolExecutor(
        max_workers=worker_count(declaration, len(items)),
        thread_name_prefix="arena-fanout",
    ) as pool:
        return list(pool.map(fn, items))
