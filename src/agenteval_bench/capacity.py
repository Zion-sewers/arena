"""Capacity claims require a concurrency saturation sweep (arena#106).

A suite can benchmark at one concurrency, report that throughput,
and downstream consumers read it as the system's capacity. If the
chosen point sits past the knee, throughput already falling and
tail latency already blown, the bench has certified a number the
system cannot actually serve.

This module makes capacity a typed claim that is only issuable
from a sweep:

- A ``ThroughputObservation`` is a single point. It is legal to
  report as an observation and structurally cannot be promoted
  into capacity language.
- A ``CapacityClaim`` is derived from a concurrency sweep under a
  declared ``CapacityPolicy`` (minimum points, growth margin, P99
  SLA). The knee is computed, not eyeballed: the last point of
  the qualifying prefix, where each step still retains at least
  the declared fraction of ideal linear scaling for its
  concurrency step and P99 stays within the declared SLA, so
  sweep spacing alone neither creates nor hides saturation. Points past the knee bound
  the claim from above and are carried as saturation evidence.
- A sweep that never saturates reports a lower bound
  (``>= highest swept point, saturation not observed``), never a
  point estimate. A sweep too short, or one whose knee has no
  swept point below it, yields ``INSUFFICIENT_SWEEP``. A sweep
  whose lowest point already breaches the SLA yields
  ``BELOW_SWEEP_RANGE``: capacity is under the swept range, and
  no number in the sweep may be reported as capacity.
- The policy and the sweep are stored in the run record.
  Loading a record recomputes the claim from the stored sweep
  and refuses a stored claim that disagrees, so changing the
  margin or the SLA re-derives the claim from stored data
  instead of silently re-running or quietly editing the number.

The qualifying-prefix rule matters: a later point that recovers
after a P99 breach does not move the knee past the breach. The
breach stays in the saturation evidence where a reader sees it.

Honesty boundary: the claim is only as good as the sweep points
and the declared margin and SLA. A coarse sweep bounds the knee
coarsely, and a margin declared near zero calls flat throughput
growth. The record makes both declarations auditable; it does
not certify they were well chosen. Points are supplied by the
caller's load harness; this module runs no load itself.

Evidence: adaptation (Distributed AI ch.10, distributed
benchmarking: throughput rises with concurrency until compute
saturates, then may decrease under memory pressure; sweep
concurrency to find the saturation point and report throughput
at latency percentiles, because a throughput number whose P99
has breached the SLA is not capacity). The typed claim, knee
rule, and recompute-on-load record are this module's own and
are pinned by its tests.
"""

from __future__ import annotations

import itertools
import json
import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from enum import Enum

__all__ = [
    "CapacityClaim",
    "CapacityError",
    "CapacityPolicy",
    "ClaimStatus",
    "SweepPoint",
    "ThroughputObservation",
    "claim_from_json",
    "claim_from_sweep_json",
    "derive_capacity_claim",
    "promote_observation_to_capacity",
    "rederive_claim",
    "render_claim",
    "render_observation",
    "validate_claim",
]


class CapacityError(ValueError):
    """A sweep, policy, claim, or record violates the contract."""


class ClaimStatus(Enum):
    SATURATED = "saturated"
    SATURATION_NOT_OBSERVED = "saturation_not_observed"
    INSUFFICIENT_SWEEP = "insufficient_sweep"
    BELOW_SWEEP_RANGE = "below_sweep_range"


def _check_int(name: str, value: object, minimum: int) -> int:
    # Exact type: bool is an int subclass and an int subclass can
    # lie about its value after validation.
    if type(value) is not int or value < minimum:
        raise CapacityError(f"{name} must be an int >= {minimum}, got {value!r}")
    return value


def _check_positive(name: str, value: object) -> float:
    if type(value) not in (int, float):
        raise CapacityError(f"{name} must be a number, got {value!r}")
    try:
        number = float(value)  # type: ignore[arg-type]
    except OverflowError as e:
        raise CapacityError(f"{name} must be finite and > 0, got {value!r}") from e
    if not math.isfinite(number) or number <= 0.0:
        raise CapacityError(f"{name} must be finite and > 0, got {value!r}")
    return number


@dataclass(frozen=True)
class SweepPoint:
    """One swept concurrency level and what the system did there."""

    concurrency: int
    throughput_per_s: float
    p99_ms: float

    def __post_init__(self) -> None:
        _check_int("concurrency", self.concurrency, 1)
        object.__setattr__(
            self, "throughput_per_s", _check_positive("throughput_per_s", self.throughput_per_s)
        )
        object.__setattr__(self, "p99_ms", _check_positive("p99_ms", self.p99_ms))

    def to_dict(self) -> dict[str, object]:
        return {
            "concurrency": self.concurrency,
            "throughput_per_s": self.throughput_per_s,
            "p99_ms": self.p99_ms,
        }


@dataclass(frozen=True)
class ThroughputObservation:
    """A single-point throughput result. Never a capacity claim."""

    point: SweepPoint

    def __post_init__(self) -> None:
        if type(self.point) is not SweepPoint:
            raise CapacityError(f"point must be a SweepPoint, got {self.point!r}")


@dataclass(frozen=True)
class CapacityPolicy:
    """Declared terms under which a capacity claim may be issued.

    ``min_points`` is at least 3: a claim needs a swept point
    below the knee, the knee, and a point above it bounding the
    claim. ``growth_margin`` is the minimum fraction of ideal
    linear scaling a step must retain to count as scaling: a
    step multiplying concurrency by r must multiply throughput
    by at least ``1 + growth_margin * (r - 1)``. Normalizing by
    the concurrency step means sweep spacing cannot manufacture
    or hide saturation: a fine-grained sweep of a linearly
    scaling system keeps qualifying, and a coarse jump with
    near-flat throughput does not. The margin lies in (0, 1]:
    positive, so flat throughput never qualifies as growth, and
    at most 1, which demands full linear scaling.
    """

    p99_sla_ms: float
    growth_margin: float = 0.05
    min_points: int = 3

    def __post_init__(self) -> None:
        object.__setattr__(self, "p99_sla_ms", _check_positive("p99_sla_ms", self.p99_sla_ms))
        object.__setattr__(
            self, "growth_margin", _check_positive("growth_margin", self.growth_margin)
        )
        if self.growth_margin > 1.0:
            raise CapacityError(
                f"growth_margin must be <= 1 (fraction of linear scaling), "
                f"got {self.growth_margin!r}"
            )
        _check_int("min_points", self.min_points, 3)

    def to_dict(self) -> dict[str, object]:
        return {
            "p99_sla_ms": self.p99_sla_ms,
            "growth_margin": self.growth_margin,
            "min_points": self.min_points,
        }


@dataclass(frozen=True)
class CapacityClaim:
    """A capacity claim plus the sweep and policy it derives from.

    Construction enforces derivation: the claim must be exactly
    the claim its stored sweep and policy derive, so a SATURATED
    claim always carries a swept point below the knee and the
    saturation evidence above it, a SATURATION_NOT_OBSERVED
    claim carries only a lower bound, and INSUFFICIENT_SWEEP and
    BELOW_SWEEP_RANGE carry no capacity number at all. A
    hand-assembled claim the sweep does not support cannot be
    constructed.
    """

    status: ClaimStatus
    policy: CapacityPolicy
    points: tuple[SweepPoint, ...]
    capacity_concurrency: int | None = None
    throughput_at_capacity: float | None = None
    lower_bound_concurrency: int | None = None
    saturation_evidence: tuple[SweepPoint, ...] = ()

    def __post_init__(self) -> None:
        if type(self.status) is not ClaimStatus:
            raise CapacityError(f"status must be a ClaimStatus, got {self.status!r}")
        if type(self.policy) is not CapacityPolicy:
            raise CapacityError(f"policy must be a CapacityPolicy, got {self.policy!r}")
        _check_points(self.points)
        if type(self.saturation_evidence) is not tuple:
            raise CapacityError(
                f"saturation_evidence must be a tuple, got {self.saturation_evidence!r}"
            )
        for point in self.saturation_evidence:
            if type(point) is not SweepPoint:
                raise CapacityError(f"saturation evidence must be SweepPoints, got {point!r}")
        if self.capacity_concurrency is not None:
            _check_int("capacity_concurrency", self.capacity_concurrency, 1)
        if self.lower_bound_concurrency is not None:
            _check_int("lower_bound_concurrency", self.lower_bound_concurrency, 1)
        if self.throughput_at_capacity is not None:
            object.__setattr__(
                self,
                "throughput_at_capacity",
                _check_positive("throughput_at_capacity", self.throughput_at_capacity),
            )
        # The claim must be exactly the claim its sweep and policy
        # derive. A hand-assembled claim that merely looks
        # structural, alien saturation evidence, or a lower bound
        # over a saturated sweep cannot be constructed, so no
        # consumer can read capacity language the sweep never
        # supported.
        expected = _derive_fields(self.points, self.policy)
        actual = (
            self.status,
            self.capacity_concurrency,
            self.throughput_at_capacity,
            self.lower_bound_concurrency,
            self.saturation_evidence,
        )
        if actual != expected:
            raise CapacityError(
                "claim disagrees with its sweep and policy: "
                f"stored status {self.status.value} capacity "
                f"{self.capacity_concurrency}, derived status "
                f"{expected[0].value} capacity {expected[1]}"
            )

    @property
    def issuable(self) -> bool:
        """True when the claim may be reported as capacity language."""
        return self.status in (ClaimStatus.SATURATED, ClaimStatus.SATURATION_NOT_OBSERVED)

    def to_dict(self) -> dict[str, object]:
        return {
            "status": self.status.value,
            "capacity_concurrency": self.capacity_concurrency,
            "throughput_at_capacity": self.throughput_at_capacity,
            "lower_bound_concurrency": self.lower_bound_concurrency,
            "saturation_evidence": [p.to_dict() for p in self.saturation_evidence],
            "policy": self.policy.to_dict(),
            "points": [p.to_dict() for p in self.points],
        }


def _check_points(points: object) -> tuple[SweepPoint, ...]:
    if type(points) is not tuple:
        raise CapacityError(f"points must be a tuple of SweepPoint, got {points!r}")
    for point in points:
        if type(point) is not SweepPoint:
            raise CapacityError(f"points must be SweepPoints, got {point!r}")
    for previous, current in itertools.pairwise(points):
        if current.concurrency <= previous.concurrency:
            raise CapacityError(
                "sweep concurrency must strictly increase: "
                f"{previous.concurrency} then {current.concurrency}"
            )
    return points


def _derive_fields(
    points: tuple[SweepPoint, ...], policy: CapacityPolicy
) -> tuple[ClaimStatus, int | None, float | None, int | None, tuple[SweepPoint, ...]]:
    """The claim fields a sweep derives under a policy.

    The knee is the last point of the qualifying prefix: the
    first point qualifies when its P99 is within the SLA, each
    later point qualifies when throughput grows by at least the
    declared margin over the previous point and P99 stays within
    the SLA. The first non-qualifying point ends the prefix;
    everything from there on is saturation evidence, including
    any later recovery.
    """
    if len(points) < policy.min_points:
        return (ClaimStatus.INSUFFICIENT_SWEEP, None, None, None, ())
    if points[0].p99_ms > policy.p99_sla_ms:
        return (ClaimStatus.BELOW_SWEEP_RANGE, None, None, None, points)
    knee_index = 0
    for index in range(1, len(points)):
        previous, current = points[index - 1], points[index]
        # Growth normalized by the concurrency step: the step
        # must retain at least the declared fraction of ideal
        # linear scaling. Computed as ratios of differences,
        # never scaled thresholds: 1.0 + a tiny margin rounds to
        # 1.0 and a subnormal throughput scaled by (1 + margin)
        # rounds back to itself, both of which would call flat
        # throughput growth. Flat is not growth at any margin,
        # and spacing alone neither creates nor hides a knee.
        concurrency_gain = (
            current.concurrency - previous.concurrency
        ) / previous.concurrency
        throughput_gain = (
            current.throughput_per_s - previous.throughput_per_s
        ) / previous.throughput_per_s
        grows = throughput_gain > 0.0 and throughput_gain >= (
            policy.growth_margin * concurrency_gain
        )
        if grows and current.p99_ms <= policy.p99_sla_ms:
            knee_index = index
        else:
            break
    if knee_index == len(points) - 1:
        return (
            ClaimStatus.SATURATION_NOT_OBSERVED,
            None,
            None,
            points[-1].concurrency,
            (),
        )
    if knee_index == 0:
        # The knee would be the lowest swept point: nothing below
        # it was swept, so the sweep does not span the claim.
        return (ClaimStatus.INSUFFICIENT_SWEEP, None, None, None, ())
    knee = points[knee_index]
    return (
        ClaimStatus.SATURATED,
        knee.concurrency,
        knee.throughput_per_s,
        None,
        points[knee_index + 1 :],
    )


def derive_capacity_claim(
    points: Sequence[SweepPoint], policy: CapacityPolicy
) -> CapacityClaim:
    """Compute the capacity claim a sweep supports under a policy."""
    if type(policy) is not CapacityPolicy:
        raise CapacityError(f"policy must be a CapacityPolicy, got {policy!r}")
    swept = _check_points(tuple(points))
    status, capacity, throughput, lower_bound, evidence = _derive_fields(swept, policy)
    return CapacityClaim(
        status=status,
        policy=policy,
        points=swept,
        capacity_concurrency=capacity,
        throughput_at_capacity=throughput,
        lower_bound_concurrency=lower_bound,
        saturation_evidence=evidence,
    )


def validate_claim(claim: CapacityClaim) -> CapacityClaim:
    """Recompute a claim from its stored sweep and policy.

    A claim whose status, capacity, lower bound, or saturation
    evidence disagrees with the recomputation is refused. This
    is what makes a stored record trustworthy: the numbers in
    the record are checked against the sweep in the record.
    """
    if type(claim) is not CapacityClaim:
        raise CapacityError(f"claim must be a CapacityClaim, got {claim!r}")
    recomputed = derive_capacity_claim(claim.points, claim.policy)
    if recomputed != claim:
        raise CapacityError(
            "stored claim disagrees with its sweep and policy: "
            f"stored status {claim.status.value} capacity "
            f"{claim.capacity_concurrency}, recomputed status "
            f"{recomputed.status.value} capacity {recomputed.capacity_concurrency}"
        )
    return claim


def rederive_claim(claim: CapacityClaim, policy: CapacityPolicy) -> CapacityClaim:
    """Re-derive a claim under changed terms from the stored sweep.

    Changing the margin or the SLA never re-runs load and never
    edits the old number in place: it produces a new claim whose
    policy is the new declaration, from the same stored points.
    """
    validate_claim(claim)
    return derive_capacity_claim(claim.points, policy)


def promote_observation_to_capacity(
    observation: ThroughputObservation, policy: CapacityPolicy
) -> CapacityClaim:
    """Refuse to promote a single point into a capacity claim.

    Always raises: one point cannot show a knee, cannot bound a
    claim from above, and cannot distinguish scaling from
    saturation. The observation stays reportable as an
    observation via ``render_observation``.
    """
    if type(observation) is not ThroughputObservation:
        raise CapacityError(f"observation must be a ThroughputObservation, got {observation!r}")
    if type(policy) is not CapacityPolicy:
        raise CapacityError(f"policy must be a CapacityPolicy, got {policy!r}")
    raise CapacityError(
        "INSUFFICIENT_SWEEP: a single-point throughput observation at "
        f"concurrency {observation.point.concurrency} cannot be promoted "
        "to a capacity claim; sweep concurrency below and above the "
        "claimed capacity and report the knee"
    )


def render_observation(observation: ThroughputObservation) -> str:
    if type(observation) is not ThroughputObservation:
        raise CapacityError(f"observation must be a ThroughputObservation, got {observation!r}")
    point = observation.point
    return (
        f"throughput observation at concurrency {point.concurrency}: "
        f"{point.throughput_per_s:g}/s, P99 {point.p99_ms:g} ms "
        "(single point, not a capacity claim)"
    )


def render_claim(claim: CapacityClaim) -> str:
    """Render a claim in language its status actually supports."""
    validate_claim(claim)
    policy = claim.policy
    terms = (
        f"margin {policy.growth_margin:g}, P99 SLA {policy.p99_sla_ms:g} ms, "
        f"{len(claim.points)} swept points"
    )
    if claim.status is ClaimStatus.SATURATED:
        evidence = "; ".join(
            f"concurrency {p.concurrency}: {p.throughput_per_s:g}/s, P99 {p.p99_ms:g} ms"
            for p in claim.saturation_evidence
        )
        return (
            f"capacity: concurrency {claim.capacity_concurrency} at "
            f"{claim.throughput_at_capacity:g}/s ({terms}); "
            f"saturation evidence above the knee: {evidence}"
        )
    if claim.status is ClaimStatus.SATURATION_NOT_OBSERVED:
        return (
            f"capacity >= {claim.lower_bound_concurrency} "
            f"(highest swept point, saturation not observed; {terms})"
        )
    if claim.status is ClaimStatus.BELOW_SWEEP_RANGE:
        lowest = claim.points[0]
        return (
            f"capacity below sweep range: lowest swept point concurrency "
            f"{lowest.concurrency} already breaches the P99 SLA "
            f"({lowest.p99_ms:g} ms > {policy.p99_sla_ms:g} ms); "
            "sweep lower concurrency, no capacity number issuable"
        )
    if len(claim.points) < policy.min_points:
        detail = (
            f"{len(claim.points)} swept points, below declared "
            f"min_points {policy.min_points}"
        )
    else:
        detail = "the knee is the lowest swept point, nothing swept below it"
    return f"INSUFFICIENT_SWEEP: {detail}; no capacity number issuable"


def _exact_keys(name: str, value: object, keys: frozenset[str]) -> Mapping[str, object]:
    if type(value) is not dict:
        raise CapacityError(f"{name} must be a JSON object, got {value!r}")
    if set(value) != keys:
        raise CapacityError(f"{name} keys must be exactly {sorted(keys)}, got {sorted(value)}")
    return value


def _parse_point(name: str, value: object) -> SweepPoint:
    fields = _exact_keys(
        name, value, frozenset({"concurrency", "throughput_per_s", "p99_ms"})
    )
    return SweepPoint(
        concurrency=_check_int(f"{name}.concurrency", fields["concurrency"], 1),
        throughput_per_s=_check_positive(
            f"{name}.throughput_per_s", fields["throughput_per_s"]
        ),
        p99_ms=_check_positive(f"{name}.p99_ms", fields["p99_ms"]),
    )


def _parse_points(name: str, value: object) -> tuple[SweepPoint, ...]:
    if type(value) is not list:
        raise CapacityError(f"{name} must be a JSON array, got {value!r}")
    return tuple(_parse_point(f"{name}[{i}]", item) for i, item in enumerate(value))


def _no_duplicates(pairs: list[tuple[str, object]]) -> dict[str, object]:
    result: dict[str, object] = {}
    for key, value in pairs:
        if key in result:
            raise CapacityError(f"duplicate JSON key {key!r}")
        result[key] = value
    return result


def claim_from_json(text: str) -> CapacityClaim:
    """Load a recorded capacity claim and recompute it on load.

    The record stores the sweep, the declared policy, and the
    claim derived from them. A record whose stored claim
    disagrees with the recomputation, whose keys are not exact,
    or which repeats a JSON key is refused before any consumer
    reads a capacity number from it.
    """
    try:
        raw = json.loads(text, object_pairs_hook=_no_duplicates)
    except (ValueError, RecursionError) as e:
        # ValueError covers JSONDecodeError and the int digit
        # limit on huge integer literals; RecursionError covers
        # deeply nested input. Both are bad input, not crashes.
        raise CapacityError(f"invalid capacity record: {e}") from e
    fields = _exact_keys(
        "record",
        raw,
        frozenset(
            {
                "status",
                "capacity_concurrency",
                "throughput_at_capacity",
                "lower_bound_concurrency",
                "saturation_evidence",
                "policy",
                "points",
            }
        ),
    )
    policy_fields = _exact_keys(
        "policy", fields["policy"], frozenset({"p99_sla_ms", "growth_margin", "min_points"})
    )
    policy = CapacityPolicy(
        p99_sla_ms=_check_positive("policy.p99_sla_ms", policy_fields["p99_sla_ms"]),
        growth_margin=_check_positive("policy.growth_margin", policy_fields["growth_margin"]),
        min_points=_check_int("policy.min_points", policy_fields["min_points"], 3),
    )
    try:
        status = ClaimStatus(fields["status"])
    except ValueError as e:
        raise CapacityError(f"unknown claim status {fields['status']!r}") from e
    capacity = fields["capacity_concurrency"]
    lower_bound = fields["lower_bound_concurrency"]
    throughput = fields["throughput_at_capacity"]
    claim = CapacityClaim(
        status=status,
        policy=policy,
        points=_parse_points("points", fields["points"]),
        capacity_concurrency=(
            None if capacity is None else _check_int("capacity_concurrency", capacity, 1)
        ),
        throughput_at_capacity=(
            None
            if throughput is None
            else _check_positive("throughput_at_capacity", throughput)
        ),
        lower_bound_concurrency=(
            None
            if lower_bound is None
            else _check_int("lower_bound_concurrency", lower_bound, 1)
        ),
        saturation_evidence=_parse_points(
            "saturation_evidence", fields["saturation_evidence"]
        ),
    )
    return validate_claim(claim)


def claim_from_sweep_json(text: str) -> CapacityClaim:
    """Derive a claim from a raw sweep record: policy plus points.

    This is the issuance path for a caller holding sweep points
    and declared terms but no derived claim yet. The record
    carries exactly ``policy`` and ``points``; the claim is
    computed, never read from the input.
    """
    try:
        raw = json.loads(text, object_pairs_hook=_no_duplicates)
    except (ValueError, RecursionError) as e:
        raise CapacityError(f"invalid sweep record: {e}") from e
    fields = _exact_keys("sweep record", raw, frozenset({"policy", "points"}))
    policy_fields = _exact_keys(
        "policy", fields["policy"], frozenset({"p99_sla_ms", "growth_margin", "min_points"})
    )
    policy = CapacityPolicy(
        p99_sla_ms=_check_positive("policy.p99_sla_ms", policy_fields["p99_sla_ms"]),
        growth_margin=_check_positive("policy.growth_margin", policy_fields["growth_margin"]),
        min_points=_check_int("policy.min_points", policy_fields["min_points"], 3),
    )
    return derive_capacity_claim(_parse_points("points", fields["points"]), policy)
