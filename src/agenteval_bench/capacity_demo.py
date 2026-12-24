"""Demo for capacity claims from a saturation sweep (arena#106).

A serving sweep whose throughput peaks at concurrency 16 with
P99 inside the SLA, breaches the SLA at 32, and falls at 64.
The naive reader reports the highest swept point, or the peak
throughput point wherever it sits, as capacity. The gated claim
reports the knee at 16 with the saturation evidence attached.
A one-point result stays an observation and refuses promotion,
and a sweep that never saturates reports a lower bound.
"""

from __future__ import annotations

from agenteval_bench.capacity import (
    CapacityError,
    CapacityPolicy,
    ClaimStatus,
    SweepPoint,
    ThroughputObservation,
    derive_capacity_claim,
    promote_observation_to_capacity,
    render_claim,
    render_observation,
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


def main() -> None:
    naive = SWEEP[-1]
    print(
        f"naive reader: capacity {naive.concurrency} at "
        f"{naive.throughput_per_s:g}/s (past the knee, P99 blown)"
    )

    claim = derive_capacity_claim(SWEEP, POLICY)
    print(render_claim(claim))
    assert claim.status is ClaimStatus.SATURATED
    assert claim.capacity_concurrency == 16
    assert [p.concurrency for p in claim.saturation_evidence] == [32, 64]

    one_point = derive_capacity_claim(SWEEP[:1], POLICY)
    print(render_claim(one_point))
    assert one_point.status is ClaimStatus.INSUFFICIENT_SWEEP
    assert one_point.capacity_concurrency is None

    observation = ThroughputObservation(SWEEP[4])
    print(render_observation(observation))
    try:
        promote_observation_to_capacity(observation, POLICY)
    except CapacityError as e:
        print(f"promotion refused: {e}")
    else:
        raise AssertionError("single-point promotion must be refused")

    still_scaling = derive_capacity_claim(SWEEP[:5], POLICY)
    print(render_claim(still_scaling))
    assert still_scaling.status is ClaimStatus.SATURATION_NOT_OBSERVED
    assert still_scaling.capacity_concurrency is None
    assert still_scaling.lower_bound_concurrency == 16
    print("capacity demo: knee reported, single point refused, lower bound honest")


if __name__ == "__main__":
    main()
