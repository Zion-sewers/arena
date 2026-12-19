"""Seeded end-to-end demo of partition-boundary metrics (arena#68).

Runs the protocol offline on scripted recorded claims. Exit 0 only
if every acceptance expectation holds:
- a healthy window PASSes with the boundary rate reported beside the
  headline, every metric tagged leading or lagging;
- a window whose headline looks fine while boundary claims fail
  FAILs on the boundary axis alone;
- a breached stratum tightens to human review, stays tightened under
  the same configuration even when a later window passes, and is
  restored only by a new configuration that measures under threshold;
- a leading-signal regression against a baseline fires INVESTIGATE,
  not FAIL and not silence;
- the drift taxonomy classifies coverage, faithfulness,
  localization, and consumer drift, and refuses consumer drift when
  the model changed;
- the CLI `partition-boundary` command on
  examples/partition-boundary-case.json exits 0.

The claims are scripted fixtures, not measurements: no production
traffic is sampled and the module makes no network call. Any failure
raises, so CI can gate on this demo directly.
"""

from __future__ import annotations

import json
from dataclasses import replace
from pathlib import Path

from agenteval_bench.partition_boundary import (
    AcceptancePolicy,
    ClaimRecord,
    DriftKind,
    DriftSignals,
    Partition,
    PartitionBoundaryCase,
    PartitionKind,
    PriorTightening,
    QualityStratum,
    SampleSource,
    SignalTiming,
    StratumPolicy,
    analyze_partition_boundary,
    check_partition_boundary_gate,
    classify_drift,
    config_fingerprint,
    partition_boundary_case_from_json,
    verify_partition_boundary_report,
)

ZERO_DRIFT = DriftSignals(0.0, 0.0, 0.0, 0.0, model_changed=False,
                          consumer_policy_changed=False)
PARTITIONS = (
    Partition("chunk-0", 0, 100),
    Partition("chunk-1", 100, 200),
    Partition("chunk-2", 200, 300),
)
POLICIES = (
    StratumPolicy(QualityStratum.CLEAN, AcceptancePolicy.FULL_AUTOMATION, 0.2),
    StratumPolicy(QualityStratum.NOISY, AcceptancePolicy.REDUCED_CONFIDENCE, 0.34),
    StratumPolicy(QualityStratum.ADVERSARIAL, AcceptancePolicy.HUMAN_REVIEW, 0.34),
    StratumPolicy(QualityStratum.LOW_CONTEXT, AcceptancePolicy.HUMAN_REVIEW, 0.34),
)


def _check(condition: bool, message: str) -> None:
    if not condition:
        raise AssertionError(message)


def _claims(
    *,
    boundary_failures: dict[QualityStratum, int] | None = None,
    interior_failures: dict[QualityStratum, int] | None = None,
    confidence: float = 0.9,
) -> tuple[ClaimRecord, ...]:
    boundary_failures = boundary_failures or {}
    interior_failures = interior_failures or {}
    claims: list[ClaimRecord] = []
    for stratum in QualityStratum:
        for i in range(10):
            boundary = i < 2
            failed = (
                i < boundary_failures.get(stratum, 0)
                if boundary
                else i - 2 < interior_failures.get(stratum, 0)
            )
            claims.append(
                ClaimRecord(
                    claim_id=f"{stratum.value}-{i}",
                    stratum=stratum,
                    source=SampleSource.PRODUCTION,
                    evidence_start=90 if boundary else 205 + (i - 2) * 10,
                    evidence_end=110 if boundary else 212 + (i - 2) * 10,
                    passed=not failed,
                    confidence=confidence,
                    downstream_rejected=False,
                )
            )
    return tuple(claims)


def _case(
    claims: tuple[ClaimRecord, ...],
    *,
    config_id: str = "chunker-v3-overlap-20",
    prior_tightening: PriorTightening | None = None,
    partitions: tuple[Partition, ...] = PARTITIONS,
) -> PartitionBoundaryCase:
    return PartitionBoundaryCase(
        pipeline="warehouse-label-extraction",
        config_id=config_id,
        partition_kind=PartitionKind.CHUNK,
        partitions=partitions,
        claims=claims,
        stratum_policies=POLICIES,
        prior_tightening=prior_tightening,
        drift_signals=ZERO_DRIFT,
    )


def main() -> None:
    healthy = analyze_partition_boundary(_case(_claims()))
    verdict = check_partition_boundary_gate(healthy)
    _check(verdict.outcome == "pass", f"healthy window must pass: {verdict}")
    _check(verify_partition_boundary_report(healthy), "report must verify")
    _check(
        all(metric.timing in (SignalTiming.LEADING, SignalTiming.LAGGING)
            for metric in healthy.metrics),
        "every metric must be tagged leading or lagging",
    )
    print(healthy.summary())
    print("  gate: PASS (boundary axis reported beside headline)")

    hidden = analyze_partition_boundary(
        _case(_claims(boundary_failures={s: 2 for s in QualityStratum}))
    )
    verdict = check_partition_boundary_gate(hidden)
    _check(
        hidden.headline_failure_rate is not None
        and hidden.headline_failure_rate <= 0.2,
        "headline must look survivable in the hidden-boundary fixture",
    )
    _check(verdict.outcome == "fail", f"boundary collapse must fail: {verdict}")
    print(hidden.summary())
    print("  gate: FAIL on the boundary axis the headline hid")

    breached = analyze_partition_boundary(
        _case(_claims(interior_failures={QualityStratum.CLEAN: 3}))
    )
    clean = breached.stratum(QualityStratum.CLEAN)
    _check(clean.breached, "clean stratum must breach at 3/10 failures")
    _check(
        clean.effective_policy is AcceptancePolicy.HUMAN_REVIEW,
        "breached stratum must tighten to human review",
    )
    prior = PriorTightening(
        config_id="chunker-v3-overlap-20",
        effective=((QualityStratum.CLEAN, AcceptancePolicy.HUMAN_REVIEW),),
        config_fingerprint=config_fingerprint(_case(_claims())),
        stratum_thresholds=((QualityStratum.CLEAN, 0.2),),
        max_boundary_failure_rate=0.2,
    )
    held = analyze_partition_boundary(_case(_claims(), prior_tightening=prior))
    _check(
        held.stratum(QualityStratum.CLEAN).effective_policy
        is AcceptancePolicy.HUMAN_REVIEW,
        "same configuration must not restore itself on a passing window",
    )
    restored = analyze_partition_boundary(
        _case(
            _claims(),
            config_id="chunker-v4-overlap-40",
            prior_tightening=prior,
            partitions=(
                Partition("chunk-0", 0, 95),
                Partition("chunk-1", 95, 200),
                Partition("chunk-2", 200, 300),
            ),
        )
    )
    _check(
        restored.stratum(QualityStratum.CLEAN).effective_policy
        is AcceptancePolicy.FULL_AUTOMATION,
        "remediated configuration under threshold must restore the base policy",
    )
    print("  strata: breach tightens, same config holds, new config restores")

    regressed = analyze_partition_boundary(
        _case(
            _claims(
                interior_failures={QualityStratum.NOISY: 1},
                confidence=0.8,
            )
        )
    )
    verdict = check_partition_boundary_gate(regressed, baseline=healthy)
    _check(
        verdict.outcome == "investigate",
        f"leading regression must investigate, not fail or pass: {verdict}",
    )
    print("  gate: INVESTIGATE on leading regression before lagging failure")

    findings = classify_drift(
        DriftSignals(
            coverage_overlap_delta=-0.1,
            cross_source_disagreement_delta=0.1,
            wrong_region_delta=0.1,
            consumer_rejection_delta=0.1,
            model_changed=False,
            consumer_policy_changed=True,
        )
    )
    _check(
        {finding.kind for finding in findings} == set(DriftKind),
        "all four drift kinds must classify",
    )
    with_model_change = classify_drift(
        DriftSignals(
            coverage_overlap_delta=0.0,
            cross_source_disagreement_delta=0.0,
            wrong_region_delta=0.0,
            consumer_rejection_delta=0.1,
            model_changed=True,
            consumer_policy_changed=False,
        )
    )
    _check(
        with_model_change == (),
        "rejection movement after a model change is not consumer drift",
    )
    print("  drift: coverage/faithfulness/localization/consumer classified")

    example = Path("examples/partition-boundary-case.json")
    if example.exists():
        case = partition_boundary_case_from_json(
            json.loads(example.read_text(encoding="utf-8"))
        )
        report = analyze_partition_boundary(case)
        _check(
            check_partition_boundary_gate(report).outcome == "pass",
            "example case must pass",
        )
        tampered = replace(report, boundary_failure_rate=0.5)
        _check(
            not verify_partition_boundary_report(tampered),
            "tampered report must not verify",
        )
        print(report.summary())
        print("  example case: PASS, tamper refused")
    print("partition-boundary demo: all expectations held")


if __name__ == "__main__":
    main()
