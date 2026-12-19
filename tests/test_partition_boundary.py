"""Adversarial tests for partition-boundary metrics (arena#68)."""

from __future__ import annotations

import json
import math
from dataclasses import replace
from pathlib import Path

import pytest

from agenteval_bench.partition_boundary import (
    AcceptancePolicy,
    ClaimRecord,
    DriftKind,
    DriftSignals,
    Partition,
    PartitionBoundaryCase,
    PartitionBoundaryError,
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
    intersects_boundary,
    partition_boundary_case_from_json,
    verify_partition_boundary_report,
)

ZERO_DRIFT = DriftSignals(
    0.0, 0.0, 0.0, 0.0, model_changed=False, consumer_policy_changed=False
)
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


def make_claims(
    *,
    per_stratum: int = 10,
    boundary_per_stratum: int = 2,
    boundary_failures: dict[QualityStratum, int] | None = None,
    interior_failures: dict[QualityStratum, int] | None = None,
    source: SampleSource = SampleSource.PRODUCTION,
    confidence: float = 0.9,
    downstream: bool | None = False,
) -> tuple[ClaimRecord, ...]:
    boundary_failures = boundary_failures or {}
    interior_failures = interior_failures or {}
    claims: list[ClaimRecord] = []
    for stratum in QualityStratum:
        for i in range(per_stratum):
            boundary = i < boundary_per_stratum
            failed = (
                i < boundary_failures.get(stratum, 0)
                if boundary
                else i - boundary_per_stratum < interior_failures.get(stratum, 0)
            )
            claims.append(
                ClaimRecord(
                    claim_id=f"{stratum.value}-{i}",
                    stratum=stratum,
                    source=source,
                    evidence_start=90 if boundary else 205 + (i % 8) * 10,
                    evidence_end=110 if boundary else 212 + (i % 8) * 10,
                    passed=not failed,
                    confidence=confidence,
                    downstream_rejected=downstream,
                )
            )
    return tuple(claims)


def make_case(
    claims: tuple[ClaimRecord, ...] | None = None,
    *,
    config_id: str = "chunker-v3",
    pipeline: str = "warehouse-label-extraction",
    prior: PriorTightening | None = None,
    partitions: tuple[Partition, ...] = PARTITIONS,
    drift: DriftSignals | None = ZERO_DRIFT,
) -> PartitionBoundaryCase:
    return PartitionBoundaryCase(
        pipeline=pipeline,
        config_id=config_id,
        partition_kind=PartitionKind.CHUNK,
        partitions=partitions,
        claims=claims if claims is not None else make_claims(),
        stratum_policies=POLICIES,
        prior_tightening=prior,
        drift_signals=drift,
    )


def test_healthy_window_passes_with_tagged_metrics() -> None:
    report = analyze_partition_boundary(make_case())
    verdict = check_partition_boundary_gate(report)
    assert verdict.outcome == "pass"
    assert report.boundary_failure_rate == 0.0
    assert report.boundary_n == 8
    timings = {m.name: m.timing for m in report.metrics}
    assert timings["partition_boundary_failure_rate"] is SignalTiming.LEADING
    assert timings["downstream_rejection_rate"] is SignalTiming.LAGGING
    assert all(m.timing in (SignalTiming.LEADING, SignalTiming.LAGGING)
               for m in report.metrics)
    assert verify_partition_boundary_report(report)


def test_headline_cannot_hide_boundary_collapse() -> None:
    claims = make_claims(boundary_failures={s: 2 for s in QualityStratum})
    report = analyze_partition_boundary(make_case(claims))
    assert report.headline_failure_rate == pytest.approx(0.2)
    assert report.boundary_failure_rate == 1.0
    assert report.interior_failure_rate == 0.0
    verdict = check_partition_boundary_gate(report)
    assert verdict.outcome == "fail"
    assert any("partition_boundary_failure_rate" in r for r in verdict.reasons)


def test_span_ending_at_boundary_is_interior() -> None:
    claim = ClaimRecord(
        claim_id="edge",
        stratum=QualityStratum.CLEAN,
        source=SampleSource.PRODUCTION,
        evidence_start=80,
        evidence_end=100,
        passed=True,
        confidence=0.9,
    )
    assert not intersects_boundary(claim, PARTITIONS)
    crossing = replace(claim, evidence_end=101)
    assert intersects_boundary(crossing, PARTITIONS)
    starting = replace(claim, evidence_start=100, evidence_end=120)
    assert not intersects_boundary(starting, PARTITIONS)


def test_no_boundary_claims_is_unmeasured_not_zero() -> None:
    claims = make_claims(boundary_per_stratum=0)
    report = analyze_partition_boundary(make_case(claims))
    assert report.boundary_failure_rate is None
    verdict = check_partition_boundary_gate(report)
    assert verdict.outcome == "unmeasured"


def test_synthetic_only_strata_are_unmeasured() -> None:
    claims = make_claims(source=SampleSource.SYNTHETIC)
    report = analyze_partition_boundary(make_case(claims))
    assert all(not s.measured for s in report.strata)
    assert report.boundary_production_failure_rate is None
    assert check_partition_boundary_gate(report).outcome == "unmeasured"


def test_synthetic_passes_cannot_dilute_production_boundary() -> None:
    production = make_claims(boundary_failures={s: 2 for s in QualityStratum})
    synthetic = tuple(
        replace(c, claim_id=f"syn-{c.claim_id}", source=SampleSource.SYNTHETIC,
                passed=True)
        for c in make_claims(per_stratum=50)
    )
    report = analyze_partition_boundary(make_case(production + synthetic))
    assert report.boundary_production_failure_rate == 1.0
    assert check_partition_boundary_gate(report).outcome == "fail"


def test_breached_stratum_tightens_to_human_review() -> None:
    claims = make_claims(interior_failures={QualityStratum.CLEAN: 3})
    report = analyze_partition_boundary(make_case(claims))
    clean = report.stratum(QualityStratum.CLEAN)
    assert clean.breached
    assert clean.effective_policy is AcceptancePolicy.HUMAN_REVIEW
    verdict = check_partition_boundary_gate(report)
    assert verdict.outcome == "fail"
    assert QualityStratum.CLEAN in verdict.tightened


def test_refusal_base_policy_never_loosens_on_breach() -> None:
    policies = (
        StratumPolicy(QualityStratum.CLEAN, AcceptancePolicy.REFUSAL, 0.2),
        *POLICIES[1:],
    )
    case = replace(
        make_case(make_claims(interior_failures={QualityStratum.CLEAN: 3})),
        stratum_policies=policies,
    )
    report = analyze_partition_boundary(case)
    assert report.stratum(QualityStratum.CLEAN).effective_policy is (
        AcceptancePolicy.REFUSAL
    )


def test_tightening_held_same_config_restored_new_config() -> None:
    prior = PriorTightening(
        config_id="chunker-v3",
        effective=((QualityStratum.CLEAN, AcceptancePolicy.HUMAN_REVIEW),),
        config_fingerprint=config_fingerprint(make_case()),
        stratum_thresholds=((QualityStratum.CLEAN, 0.2),),
        max_boundary_failure_rate=0.2,
    )
    held = analyze_partition_boundary(make_case(prior=prior))
    assert held.stratum(QualityStratum.CLEAN).held_by_prior
    assert held.stratum(QualityStratum.CLEAN).effective_policy is (
        AcceptancePolicy.HUMAN_REVIEW
    )
    assert check_partition_boundary_gate(held).outcome == "investigate"
    restored = analyze_partition_boundary(
        make_case(
            config_id="chunker-v4",
            prior=prior,
            partitions=(
                Partition("chunk-0", 0, 95),
                Partition("chunk-1", 95, 200),
                Partition("chunk-2", 200, 300),
            ),
        )
    )
    assert restored.stratum(QualityStratum.CLEAN).effective_policy is (
        AcceptancePolicy.FULL_AUTOMATION
    )
    still_bad = analyze_partition_boundary(
        make_case(
            make_claims(interior_failures={QualityStratum.CLEAN: 3}),
            config_id="chunker-v4",
            prior=prior,
            partitions=(
                Partition("chunk-0", 0, 95),
                Partition("chunk-1", 95, 200),
                Partition("chunk-2", 200, 300),
            ),
        )
    )
    assert still_bad.stratum(QualityStratum.CLEAN).effective_policy is (
        AcceptancePolicy.HUMAN_REVIEW
    )


def test_leading_regression_investigates_not_fails() -> None:
    baseline = analyze_partition_boundary(make_case())
    regressed = analyze_partition_boundary(
        make_case(
            make_claims(
                interior_failures={QualityStratum.NOISY: 1}, confidence=0.8
            )
        )
    )
    verdict = check_partition_boundary_gate(regressed, baseline=baseline)
    assert verdict.outcome == "investigate"
    assert any("leading" in r for r in verdict.investigate_reasons)


def test_lagging_breach_fails_and_missing_lagging_is_disclosed() -> None:
    rejected = analyze_partition_boundary(make_case(make_claims(downstream=True)))
    assert check_partition_boundary_gate(rejected).outcome == "fail"
    missing = analyze_partition_boundary(make_case(make_claims(downstream=None)))
    assert missing.downstream_rejection_rate is None
    verdict = check_partition_boundary_gate(missing)
    assert verdict.outcome == "investigate"
    assert any("lagging" in r for r in verdict.investigate_reasons)


def test_baseline_mismatch_refused() -> None:
    report = analyze_partition_boundary(make_case())
    other = analyze_partition_boundary(make_case(pipeline="itinerary-parsing"))
    with pytest.raises(PartitionBoundaryError):
        check_partition_boundary_gate(report, baseline=other)


def test_drift_taxonomy_all_kinds() -> None:
    findings = classify_drift(
        DriftSignals(-0.1, 0.1, 0.1, 0.1, model_changed=False,
                     consumer_policy_changed=True)
    )
    assert {f.kind for f in findings} == set(DriftKind)
    for finding in findings:
        assert finding.signal and finding.cause and finding.action


def test_consumer_drift_requires_no_model_change() -> None:
    findings = classify_drift(
        DriftSignals(0.0, 0.0, 0.0, 0.1, model_changed=True,
                     consumer_policy_changed=False)
    )
    assert findings == ()


def test_drift_at_epsilon_is_noise() -> None:
    findings = classify_drift(
        DriftSignals(-0.02, 0.02, 0.02, 0.02, model_changed=False,
                     consumer_policy_changed=False)
    )
    assert findings == ()


def test_drift_findings_investigate() -> None:
    drift = DriftSignals(-0.1, 0.0, 0.0, 0.0, model_changed=False,
                         consumer_policy_changed=False)
    report = analyze_partition_boundary(make_case(drift=drift))
    verdict = check_partition_boundary_gate(report)
    assert verdict.outcome == "investigate"
    assert any("coverage drift" in r for r in verdict.investigate_reasons)


def test_partition_gaps_overlaps_and_single_refused() -> None:
    with pytest.raises(PartitionBoundaryError):
        replace(make_case(), partitions=(Partition("a", 0, 100),))
    with pytest.raises(PartitionBoundaryError):
        replace(
            make_case(),
            partitions=(Partition("a", 0, 100), Partition("b", 101, 200)),
        )
    with pytest.raises(PartitionBoundaryError):
        replace(
            make_case(),
            partitions=(Partition("a", 0, 100), Partition("b", 90, 200)),
        )


def test_claim_outside_partitions_and_duplicate_ids_refused() -> None:
    claims = make_claims()
    outside = replace(claims[0], evidence_start=290, evidence_end=301)
    with pytest.raises(PartitionBoundaryError):
        make_case((outside, *claims[1:]))
    with pytest.raises(PartitionBoundaryError):
        make_case((*claims, claims[0]))


def test_missing_stratum_policy_refused() -> None:
    with pytest.raises(PartitionBoundaryError):
        replace(make_case(), stratum_policies=POLICIES[:3])


def test_tampered_report_fails_verification() -> None:
    report = analyze_partition_boundary(make_case())
    assert not verify_partition_boundary_report(
        replace(report, boundary_failure_rate=0.0, fingerprint="0" * 64)
    )
    assert not verify_partition_boundary_report(
        replace(report, headline_failure_rate=0.5)
    )


def _example_doc() -> dict[str, object]:
    path = Path("examples/partition-boundary-case.json")
    doc: dict[str, object] = json.loads(path.read_text(encoding="utf-8"))
    return doc


def test_example_case_passes() -> None:
    case = partition_boundary_case_from_json(_example_doc())
    report = analyze_partition_boundary(case)
    assert check_partition_boundary_gate(report).outcome == "pass"


def test_json_strict_keys_and_types() -> None:
    doc = _example_doc()
    doc["surprise"] = True
    with pytest.raises(PartitionBoundaryError):
        partition_boundary_case_from_json(doc)

    doc = _example_doc()
    claims = doc["claims"]
    assert isinstance(claims, list)
    first = claims[0]
    assert isinstance(first, dict)
    first["passed"] = 1
    with pytest.raises(PartitionBoundaryError):
        partition_boundary_case_from_json(doc)

    doc = _example_doc()
    claims = doc["claims"]
    assert isinstance(claims, list)
    first = claims[0]
    assert isinstance(first, dict)
    first["confidence"] = math.nan
    with pytest.raises(PartitionBoundaryError):
        partition_boundary_case_from_json(doc)

    doc = _example_doc()
    claims = doc["claims"]
    assert isinstance(claims, list)
    first = claims[0]
    assert isinstance(first, dict)
    first["stratum"] = "pristine"
    with pytest.raises(PartitionBoundaryError):
        partition_boundary_case_from_json(doc)


def test_cli_exit_codes(tmp_path: Path) -> None:
    from agenteval_bench.cli import cmd_partition_boundary

    assert cmd_partition_boundary(
        ["--case", "examples/partition-boundary-case.json"]
    ) == 0
    assert cmd_partition_boundary(["--case", "examples/nope.json"]) == 2
    assert cmd_partition_boundary([]) == 2
    assert cmd_partition_boundary(["--case"]) == 2

    doc = _example_doc()
    claims = doc["claims"]
    assert isinstance(claims, list)
    for claim in claims:
        assert isinstance(claim, dict)
        if claim["evidence_start"] == 90:
            claim["passed"] = False
    bad = tmp_path / "bad.json"
    bad.write_text(json.dumps(doc), encoding="utf-8")
    assert cmd_partition_boundary(["--case", str(bad)]) == 1

    baseline = tmp_path / "baseline.json"
    baseline.write_text(json.dumps(_example_doc()), encoding="utf-8")
    regressed_doc = _example_doc()
    rclaims = regressed_doc["claims"]
    assert isinstance(rclaims, list)
    for claim in rclaims:
        assert isinstance(claim, dict)
        claim["confidence"] = 0.5
    regressed = tmp_path / "regressed.json"
    regressed.write_text(json.dumps(regressed_doc), encoding="utf-8")
    assert cmd_partition_boundary(
        ["--case", str(regressed), "--baseline-case", str(baseline)]
    ) == 3


def test_unmeasured_stratum_tightens_precautionarily() -> None:
    claims = make_claims(source=SampleSource.SYNTHETIC)
    report = analyze_partition_boundary(make_case(claims))
    clean = report.stratum(QualityStratum.CLEAN)
    assert not clean.measured
    assert clean.effective_policy is AcceptancePolicy.HUMAN_REVIEW
    verdict = check_partition_boundary_gate(report)
    assert QualityStratum.CLEAN in verdict.tightened


def test_missing_drift_signals_investigate_not_silent() -> None:
    report = analyze_partition_boundary(make_case(drift=None))
    verdict = check_partition_boundary_gate(report)
    assert verdict.outcome == "investigate"
    assert any("drift signals are UNMEASURED" in r
               for r in verdict.investigate_reasons)


def test_production_headline_cannot_be_diluted() -> None:
    production = make_claims(interior_failures={s: 4 for s in QualityStratum})
    synthetic = tuple(
        replace(c, claim_id=f"syn-{c.claim_id}", source=SampleSource.SYNTHETIC,
                passed=True)
        for c in make_claims(per_stratum=50)
    )
    report = analyze_partition_boundary(make_case(production + synthetic))
    assert report.headline_production_failure_rate == pytest.approx(0.4)
    assert check_partition_boundary_gate(report).outcome == "fail"


def test_leading_regression_covers_production_boundary_metric() -> None:
    baseline = analyze_partition_boundary(make_case())
    current_claims = make_claims(
        boundary_failures={QualityStratum.NOISY: 1}
    ) + tuple(
        replace(c, claim_id=f"syn-{c.claim_id}", source=SampleSource.SYNTHETIC,
                passed=True)
        for c in make_claims(per_stratum=25)
    )
    current = analyze_partition_boundary(make_case(current_claims))
    verdict = check_partition_boundary_gate(current, baseline=baseline)
    assert verdict.outcome in ("investigate", "fail")
    assert any(
        "partition_boundary_failure_rate_production" in r
        for r in verdict.investigate_reasons
    )


def test_renamed_config_cannot_restore_tightening() -> None:
    case = make_case()
    prior = PriorTightening(
        config_id="chunker-v3",
        effective=((QualityStratum.CLEAN, AcceptancePolicy.HUMAN_REVIEW),),
        config_fingerprint=config_fingerprint(case),
    )
    renamed = analyze_partition_boundary(
        make_case(config_id="chunker-v3.1", prior=prior)
    )
    assert renamed.stratum(QualityStratum.CLEAN).held_by_prior
    assert renamed.stratum(QualityStratum.CLEAN).effective_policy is (
        AcceptancePolicy.HUMAN_REVIEW
    )


def test_report_emits_next_prior_tightening() -> None:
    report = analyze_partition_boundary(
        make_case(make_claims(interior_failures={QualityStratum.CLEAN: 3}))
    )
    state = report.to_dict()["next_prior_tightening"]
    assert isinstance(state, dict)
    assert state["config_fingerprint"] == config_fingerprint(report.case)
    effective = state["effective"]
    assert isinstance(effective, dict)
    assert effective["clean"] == "human_review"


def test_stratum_boundary_collapse_fails() -> None:
    claims = make_claims(
        per_stratum=25,
        boundary_failures={QualityStratum.CLEAN: 2},
    )
    report = analyze_partition_boundary(make_case(claims))
    assert report.stratum(QualityStratum.CLEAN).boundary_failure_rate == 1.0
    verdict = check_partition_boundary_gate(report)
    assert verdict.outcome == "fail"
    assert any("clean boundary" in r for r in verdict.reasons)


def test_thin_boundary_axis_is_unmeasured() -> None:
    claims = make_claims(boundary_per_stratum=1)
    report = analyze_partition_boundary(make_case(claims))
    assert report.boundary_production_n == 4
    assert check_partition_boundary_gate(report).outcome == "unmeasured"


def test_tampered_scalar_fails_verification() -> None:
    report = analyze_partition_boundary(make_case())
    assert not verify_partition_boundary_report(
        replace(report, downstream_rejection_rate=0.5,
                boundary_production_failure_rate=0.5)
    )


def test_trivial_changes_cannot_restore_tightening() -> None:
    base = make_case()
    prior = PriorTightening(
        config_id="chunker-v3",
        effective=((QualityStratum.CLEAN, AcceptancePolicy.HUMAN_REVIEW),),
        config_fingerprint=config_fingerprint(base),
        stratum_thresholds=((QualityStratum.CLEAN, 0.2),),
        max_boundary_failure_rate=0.2,
    )
    renamed_partitions = analyze_partition_boundary(
        make_case(
            config_id="chunker-v4",
            prior=prior,
            partitions=(
                Partition("renamed-0", 0, 100),
                Partition("renamed-1", 100, 200),
                Partition("renamed-2", 200, 300),
            ),
        )
    )
    assert renamed_partitions.stratum(QualityStratum.CLEAN).held_by_prior
    no_fingerprint = analyze_partition_boundary(
        make_case(
            config_id="chunker-v4",
            prior=PriorTightening(
                config_id="chunker-v3",
                effective=(
                    (QualityStratum.CLEAN, AcceptancePolicy.HUMAN_REVIEW),
                ),
            ),
            partitions=(
                Partition("chunk-0", 0, 95),
                Partition("chunk-1", 95, 200),
                Partition("chunk-2", 200, 300),
            ),
        )
    )
    assert no_fingerprint.stratum(QualityStratum.CLEAN).held_by_prior
