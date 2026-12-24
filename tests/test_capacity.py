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
    claim_from_sweep_json,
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
    strict_margin = rederive_claim(
        claim, CapacityPolicy(p99_sla_ms=500.0, growth_margin=0.9, min_points=3)
    )
    assert strict_margin.capacity_concurrency == 2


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
    with pytest.raises(CapacityError, match="disagrees"):
        CapacityClaim(
            status=ClaimStatus.SATURATED,
            policy=POLICY,
            points=tuple(SWEEP),
            capacity_concurrency=8,
            throughput_at_capacity=66.0,
            saturation_evidence=tuple(SWEEP[4:]),
        )


def test_structurally_valid_wrong_knee_record_fails_on_load() -> None:
    record = derive_capacity_claim(SWEEP, POLICY).to_dict()
    record["capacity_concurrency"] = 8
    record["throughput_at_capacity"] = 66.0
    record["saturation_evidence"] = [p.to_dict() for p in SWEEP[4:]]
    with pytest.raises(CapacityError, match="disagrees"):
        claim_from_json(json.dumps(record))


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
    with pytest.raises(CapacityError, match="disagrees"):
        CapacityClaim(
            status=ClaimStatus.SATURATED,
            policy=POLICY,
            points=tuple(SWEEP),
            capacity_concurrency=16,
            throughput_at_capacity=110.0,
        )


def test_lower_bound_claim_with_point_estimate_cannot_be_constructed() -> None:
    with pytest.raises(CapacityError, match="disagrees"):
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


def test_hand_built_lower_bound_over_saturated_sweep_cannot_be_constructed() -> None:
    # The naive-64 reading: saturation not observed, lower bound at
    # the highest swept point, over a sweep that breached and fell.
    with pytest.raises(CapacityError, match="disagrees"):
        CapacityClaim(
            status=ClaimStatus.SATURATION_NOT_OBSERVED,
            policy=POLICY,
            points=tuple(SWEEP),
            lower_bound_concurrency=64,
        )


def test_alien_saturation_evidence_cannot_be_constructed() -> None:
    with pytest.raises(CapacityError, match="disagrees"):
        CapacityClaim(
            status=ClaimStatus.SATURATED,
            policy=POLICY,
            points=tuple(SWEEP[:5]),
            capacity_concurrency=16,
            throughput_at_capacity=110.0,
            saturation_evidence=(SweepPoint(999, 1.0, 9999.0),),
        )


@pytest.mark.parametrize(
    "evidence",
    [
        [SweepPoint(32, 108.0, 900.0), SweepPoint(64, 95.0, 2400.0)],
        (p for p in SWEEP[5:]),
    ],
)
def test_non_tuple_saturation_evidence_refused(evidence: object) -> None:
    with pytest.raises(CapacityError, match="must be a tuple"):
        CapacityClaim(
            status=ClaimStatus.SATURATED,
            policy=POLICY,
            points=tuple(SWEEP),
            capacity_concurrency=16,
            throughput_at_capacity=110.0,
            saturation_evidence=evidence,  # type: ignore[arg-type]
        )


def test_float_capacity_and_bool_throughput_refused() -> None:
    with pytest.raises(CapacityError):
        CapacityClaim(
            status=ClaimStatus.SATURATED,
            policy=POLICY,
            points=tuple(SWEEP),
            capacity_concurrency=16.0,  # type: ignore[arg-type]
            throughput_at_capacity=110.0,
            saturation_evidence=tuple(SWEEP[5:]),
        )
    with pytest.raises(CapacityError):
        CapacityClaim(
            status=ClaimStatus.SATURATED,
            policy=POLICY,
            points=tuple(SWEEP),
            capacity_concurrency=16,
            throughput_at_capacity=True,  # type: ignore[arg-type]
            saturation_evidence=tuple(SWEEP[5:]),
        )


def test_flat_throughput_is_not_growth_at_tiny_margin() -> None:
    sweep = [SweepPoint(1, 100.0, 100.0), SweepPoint(2, 100.0, 100.0), SweepPoint(4, 100.0, 100.0)]
    claim = derive_capacity_claim(
        sweep, CapacityPolicy(p99_sla_ms=500.0, growth_margin=1e-18, min_points=3)
    )
    assert claim.status is ClaimStatus.INSUFFICIENT_SWEEP
    assert claim.lower_bound_concurrency is None


def test_subnormal_flat_throughput_is_not_growth() -> None:
    sweep = [
        SweepPoint(1, 5e-324, 100.0),
        SweepPoint(2, 5e-324, 100.0),
        SweepPoint(4, 5e-324, 100.0),
    ]
    claim = derive_capacity_claim(sweep, POLICY)
    assert claim.status is ClaimStatus.INSUFFICIENT_SWEEP


def test_huge_integer_json_number_is_bad_input_not_a_crash() -> None:
    record = derive_capacity_claim(SWEEP, POLICY).to_dict()
    record["points"][0]["throughput_per_s"] = 10**400  # type: ignore[index]
    with pytest.raises(CapacityError):
        claim_from_json(json.dumps(record))
    with pytest.raises(CapacityError):
        SweepPoint(1, 10**400, 100.0)  # type: ignore[arg-type]


def test_cli_exit_codes_for_non_issuable_and_bad_input(tmp_path: object) -> None:
    from agenteval_bench.cli import cmd_capacity

    insufficient = derive_capacity_claim(SWEEP[:1], POLICY)
    case = tmp_path / "insufficient.json"  # type: ignore[operator]
    case.write_text(json.dumps(insufficient.to_dict()), encoding="utf-8")
    assert cmd_capacity(["--case", str(case)]) == 1

    bad = tmp_path / "bad.json"  # type: ignore[operator]
    record = derive_capacity_claim(SWEEP, POLICY).to_dict()
    record["points"][0]["throughput_per_s"] = 10**400  # type: ignore[index]
    bad.write_text(json.dumps(record), encoding="utf-8")
    assert cmd_capacity(["--case", str(bad)]) == 2
    assert cmd_capacity(["--case", str(tmp_path / "missing.json")]) == 2  # type: ignore[operator]


def test_fine_grained_linear_sweep_does_not_manufacture_saturation() -> None:
    # Perfect linear scaling swept in steps of 1: per-step growth
    # falls below any fixed margin, but normalized by the
    # concurrency step the system never saturates.
    sweep = [SweepPoint(c, 10.0 * c, 100.0) for c in range(1, 65)]
    claim = derive_capacity_claim(sweep, POLICY)
    assert claim.status is ClaimStatus.SATURATION_NOT_OBSERVED
    assert claim.lower_bound_concurrency == 64


def test_coarse_jump_with_near_flat_throughput_does_not_qualify() -> None:
    sweep = [
        SweepPoint(1, 10.0, 100.0),
        SweepPoint(2, 20.0, 110.0),
        SweepPoint(100, 21.2, 120.0),
    ]
    claim = derive_capacity_claim(sweep, POLICY)
    assert claim.status is ClaimStatus.SATURATED
    assert claim.capacity_concurrency == 2


def test_margin_above_one_refused() -> None:
    with pytest.raises(CapacityError, match="fraction of linear scaling"):
        CapacityPolicy(p99_sla_ms=500.0, growth_margin=1.5)


def test_cli_derive_from_raw_sweep_and_rederive_flags(tmp_path: object) -> None:
    from agenteval_bench.cli import cmd_capacity

    raw = tmp_path / "raw.json"  # type: ignore[operator]
    raw.write_text(
        json.dumps(
            {"policy": POLICY.to_dict(), "points": [p.to_dict() for p in SWEEP]}
        ),
        encoding="utf-8",
    )
    out = tmp_path / "record.json"  # type: ignore[operator]
    assert cmd_capacity(["--case", str(raw), "--derive", "--out", str(out)]) == 0
    # The written record feeds back as a case, and re-derivation
    # under a stricter SLA moves the knee from stored points.
    assert cmd_capacity(["--case", str(out)]) == 0
    rederived = tmp_path / "rederived.json"  # type: ignore[operator]
    assert (
        cmd_capacity(
            ["--case", str(out), "--p99-sla-ms", "200", "--out", str(rederived)]
        )
        == 0
    )
    assert claim_from_json(rederived.read_text(encoding="utf-8")).capacity_concurrency == 8
    assert cmd_capacity(["--case", str(raw)]) == 2  # raw sweep needs --derive


def test_huge_digit_and_deeply_nested_json_are_bad_input() -> None:
    with pytest.raises(CapacityError):
        claim_from_json('{"status": ' + "9" * 5000 + "}")
    with pytest.raises(CapacityError):
        claim_from_json("[" * 5000 + "]" * 5000)
    with pytest.raises(CapacityError):
        claim_from_sweep_json("[" * 5000 + "]" * 5000)
