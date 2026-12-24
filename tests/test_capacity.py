"""Capacity claims require a concurrency saturation sweep (arena#106).

Adversarial core: a sweep peaking at concurrency 16 (P99 in SLA),
degrading at 32 (P99 breach) and 64 (throughput falls). The naive
reader reports the 64 point as capacity; the mechanism reports 16
with the saturation evidence attached. A one-point sweep yields
INSUFFICIENT_SWEEP, and a stored record whose claim disagrees with
its own sweep fails on load.
"""

from __future__ import annotations

import json

import pytest
from hypothesis import given, settings
from hypothesis import strategies as st

from agenteval_bench.capacity import (
    CapacityClaim,
    CapacityError,
    CapacityPolicy,
    ClaimStatus,
    SweepPoint,
    ThroughputObservation,
    claim_from_json,
    derive_capacity_claim,
    promote_observation_to_capacity,
    rederive_claim,
    render_claim,
    render_observation,
    validate_claim,
)

POLICY = CapacityPolicy(p99_sla_ms=500.0, growth_margin=0.05, min_points=3)
SWEEP = [
    SweepPoint(1, 10.0, 100.0),
    SweepPoint(2, 19.0, 110.0),
    SweepPoint(4, 36.0, 130.0),
    SweepPoint(8, 66.0, 170.0),
    SweepPoint(16, 110.0, 260.0),
    SweepPoint(32, 108.0, 900.0),
    SweepPoint(64, 95.0, 2400.0),
]


def test_knee_is_16_not_the_highest_swept_point() -> None:
    claim = derive_capacity_claim(SWEEP, POLICY)
    assert claim.status is ClaimStatus.SATURATED
    assert claim.capacity_concurrency == 16
    assert claim.throughput_at_capacity == 110.0
    assert [p.concurrency for p in claim.saturation_evidence] == [32, 64]
    assert claim.issuable
    rendered = render_claim(claim)
    assert "capacity: concurrency 16" in rendered
    assert "saturation evidence" in rendered


def test_one_point_sweep_is_insufficient_not_a_capacity() -> None:
    claim = derive_capacity_claim(SWEEP[:1], POLICY)
    assert claim.status is ClaimStatus.INSUFFICIENT_SWEEP
    assert claim.capacity_concurrency is None
    assert not claim.issuable
    assert "INSUFFICIENT_SWEEP" in render_claim(claim)


def test_two_points_below_declared_minimum_is_insufficient() -> None:
    claim = derive_capacity_claim(SWEEP[:2], POLICY)
    assert claim.status is ClaimStatus.INSUFFICIENT_SWEEP


def test_single_point_observation_refuses_promotion() -> None:
    observation = ThroughputObservation(SWEEP[4])
    assert "not a capacity claim" in render_observation(observation)
    with pytest.raises(CapacityError, match="INSUFFICIENT_SWEEP"):
        promote_observation_to_capacity(observation, POLICY)


def test_never_saturating_sweep_reports_lower_bound_only() -> None:
    claim = derive_capacity_claim(SWEEP[:5], POLICY)
    assert claim.status is ClaimStatus.SATURATION_NOT_OBSERVED
    assert claim.capacity_concurrency is None
    assert claim.lower_bound_concurrency == 16
    assert "capacity >= 16" in render_claim(claim)
    assert "saturation not observed" in render_claim(claim)


def test_p99_breach_alone_ends_the_knee_even_when_throughput_grows() -> None:
    sweep = [
        SweepPoint(1, 10.0, 100.0),
        SweepPoint(2, 20.0, 120.0),
        SweepPoint(4, 40.0, 900.0),
        SweepPoint(8, 80.0, 2000.0),
    ]
    claim = derive_capacity_claim(sweep, POLICY)
    assert claim.capacity_concurrency == 2
    assert [p.concurrency for p in claim.saturation_evidence] == [4, 8]


def test_flat_throughput_alone_ends_the_knee_inside_the_sla() -> None:
    sweep = [
        SweepPoint(1, 10.0, 100.0),
        SweepPoint(2, 20.0, 120.0),
        SweepPoint(4, 20.5, 150.0),
        SweepPoint(8, 21.0, 180.0),
    ]
    claim = derive_capacity_claim(sweep, POLICY)
    assert claim.capacity_concurrency == 2


def test_recovery_after_breach_does_not_move_the_knee_past_it() -> None:
    sweep = [
        SweepPoint(1, 10.0, 100.0),
        SweepPoint(2, 20.0, 120.0),
        SweepPoint(4, 40.0, 900.0),
        SweepPoint(8, 80.0, 200.0),
    ]
    claim = derive_capacity_claim(sweep, POLICY)
    assert claim.capacity_concurrency == 2
    assert [p.concurrency for p in claim.saturation_evidence] == [4, 8]


def test_lowest_point_breaching_sla_is_below_sweep_range() -> None:
    sweep = [
        SweepPoint(8, 66.0, 900.0),
        SweepPoint(16, 110.0, 1200.0),
        SweepPoint(32, 108.0, 2400.0),
    ]
    claim = derive_capacity_claim(sweep, POLICY)
    assert claim.status is ClaimStatus.BELOW_SWEEP_RANGE
    assert claim.capacity_concurrency is None
    assert not claim.issuable
    assert "below sweep range" in render_claim(claim)


def test_knee_at_lowest_point_is_insufficient_nothing_below_it() -> None:
    sweep = [
        SweepPoint(16, 110.0, 260.0),
        SweepPoint(32, 108.0, 900.0),
        SweepPoint(64, 95.0, 2400.0),
    ]
    claim = derive_capacity_claim(sweep, POLICY)
    assert claim.status is ClaimStatus.INSUFFICIENT_SWEEP
    assert claim.capacity_concurrency is None


def test_changing_margin_or_sla_rederives_from_stored_sweep() -> None:
    claim = derive_capacity_claim(SWEEP, POLICY)
    strict_sla = rederive_claim(
        claim, CapacityPolicy(p99_sla_ms=200.0, growth_margin=0.05, min_points=3)
    )
    assert strict_sla.capacity_concurrency == 8
    loose_sla = rederive_claim(
        claim, CapacityPolicy(p99_sla_ms=1000.0, growth_margin=0.05, min_points=3)
    )
    # At 32 throughput falls, so the knee stays 16 even with the
    # SLA loosened past the 32 point's P99.
    assert loose_sla.capacity_concurrency == 16
    assert loose_sla.points == claim.points


def test_record_round_trips_and_recomputes_on_load() -> None:
    claim = derive_capacity_claim(SWEEP, POLICY)
    loaded = claim_from_json(json.dumps(claim.to_dict()))
    assert loaded == claim


def test_fabricated_capacity_in_record_fails_on_load() -> None:
    record = derive_capacity_claim(SWEEP, POLICY).to_dict()
    record["capacity_concurrency"] = 64
    record["throughput_at_capacity"] = 95.0
    with pytest.raises(CapacityError):
        claim_from_json(json.dumps(record))


def test_fabricated_status_in_record_fails_on_load() -> None:
    record = derive_capacity_claim(SWEEP[:5], POLICY).to_dict()
    record["status"] = "saturated"
    record["capacity_concurrency"] = 16
    record["throughput_at_capacity"] = 110.0
    record["lower_bound_concurrency"] = None
    record["saturation_evidence"] = []
    with pytest.raises(CapacityError):
        claim_from_json(json.dumps(record))


def test_hand_assembled_structural_claim_fails_validation() -> None:
    # Structurally plausible: knee 8, evidence above it. But the
    # sweep actually supports 16, so recomputation refuses it.
    claim = CapacityClaim(
        status=ClaimStatus.SATURATED,
        policy=POLICY,
        points=tuple(SWEEP),
        capacity_concurrency=8,
        throughput_at_capacity=66.0,
        saturation_evidence=tuple(SWEEP[4:]),
    )
    with pytest.raises(CapacityError, match="disagrees"):
        validate_claim(claim)


def test_duplicate_json_key_refused() -> None:
    text = json.dumps(derive_capacity_claim(SWEEP, POLICY).to_dict())
    duplicated = text.replace('"status":', '"status": "saturated", "status":', 1)
    with pytest.raises(CapacityError, match="duplicate"):
        claim_from_json(duplicated)


def test_unknown_and_missing_record_keys_refused() -> None:
    record = derive_capacity_claim(SWEEP, POLICY).to_dict()
    record["capacity"] = 64
    with pytest.raises(CapacityError):
        claim_from_json(json.dumps(record))
    record = derive_capacity_claim(SWEEP, POLICY).to_dict()
    del record["policy"]
    with pytest.raises(CapacityError):
        claim_from_json(json.dumps(record))


@pytest.mark.parametrize(
    "sweep",
    [
        [SweepPoint(2, 19.0, 110.0), SweepPoint(1, 10.0, 100.0), SweepPoint(4, 36.0, 130.0)],
        [SweepPoint(1, 10.0, 100.0), SweepPoint(1, 19.0, 110.0), SweepPoint(4, 36.0, 130.0)],
    ],
)
def test_non_increasing_concurrency_refused(sweep: list[SweepPoint]) -> None:
    with pytest.raises(CapacityError, match="strictly increase"):
        derive_capacity_claim(sweep, POLICY)


@pytest.mark.parametrize(
    "make",
    [
        lambda: SweepPoint(0, 10.0, 100.0),
        lambda: SweepPoint(True, 10.0, 100.0),  # type: ignore[arg-type]
        lambda: SweepPoint(1, 0.0, 100.0),
        lambda: SweepPoint(1, float("nan"), 100.0),
        lambda: SweepPoint(1, 10.0, float("inf")),
        lambda: CapacityPolicy(p99_sla_ms=500.0, growth_margin=0.0),
        lambda: CapacityPolicy(p99_sla_ms=-1.0),
        lambda: CapacityPolicy(p99_sla_ms=500.0, min_points=2),
        lambda: CapacityPolicy(p99_sla_ms=500.0, min_points=True),  # type: ignore[arg-type]
    ],
)
def test_invalid_points_and_policies_refused(make: object) -> None:
    with pytest.raises(CapacityError):
        make()  # type: ignore[operator]


def test_saturated_claim_without_evidence_cannot_be_constructed() -> None:
    with pytest.raises(CapacityError, match="saturation evidence"):
        CapacityClaim(
            status=ClaimStatus.SATURATED,
            policy=POLICY,
            points=tuple(SWEEP),
            capacity_concurrency=16,
            throughput_at_capacity=110.0,
        )


def test_lower_bound_claim_with_point_estimate_cannot_be_constructed() -> None:
    with pytest.raises(CapacityError, match="never a point estimate"):
        CapacityClaim(
            status=ClaimStatus.SATURATION_NOT_OBSERVED,
            policy=POLICY,
            points=tuple(SWEEP[:5]),
            capacity_concurrency=16,
            throughput_at_capacity=110.0,
            lower_bound_concurrency=16,
        )


@settings(max_examples=60, deadline=None)
@given(
    throughputs=st.lists(
        st.floats(min_value=1.0, max_value=1000.0, allow_nan=False, allow_infinity=False),
        min_size=3,
        max_size=8,
    ),
    p99s=st.lists(
        st.floats(min_value=10.0, max_value=2000.0, allow_nan=False, allow_infinity=False),
        min_size=3,
        max_size=8,
    ),
)
def test_property_claim_never_exceeds_qualifying_prefix(
    throughputs: list[float], p99s: list[float]
) -> None:
    n = min(len(throughputs), len(p99s))
    sweep = [SweepPoint(2**i, throughputs[i], p99s[i]) for i in range(n)]
    claim = derive_capacity_claim(sweep, POLICY)
    validate_claim(claim)
    if claim.status is ClaimStatus.SATURATED:
        assert claim.capacity_concurrency is not None
        knee = next(p for p in sweep if p.concurrency == claim.capacity_concurrency)
        assert knee.p99_ms <= POLICY.p99_sla_ms
        assert claim.saturation_evidence
        assert all(
            p.concurrency > claim.capacity_concurrency for p in claim.saturation_evidence
        )
        assert any(p.concurrency < claim.capacity_concurrency for p in sweep)
    if claim.status is ClaimStatus.SATURATION_NOT_OBSERVED:
        assert claim.capacity_concurrency is None
        assert claim.lower_bound_concurrency == sweep[-1].concurrency
