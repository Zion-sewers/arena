"""Adversarial tests for the workload-realism gate (arena#105).

The headline case is the issue's: engine A wins the fixed 100-token
cell, engine B wins the profile-weighted aggregate, and the naive
harness crowns A. The gate must mark A's selection claim
UNSUPPORTED until the required cells are run, while A's component
claim on the fixed cell stays legal. The rest attack the gate:
threshold gaming, cell splitting, edited weights, borrowed profiles,
ties, and quoted aggregates that do not recompute.
"""

from __future__ import annotations

import json

import pytest

from agenteval_bench.workload_realism import (
    BenchmarkRun,
    CellResult,
    Claim,
    ClaimKind,
    ClaimStatus,
    FindingKind,
    MetricKind,
    Verdict,
    WorkloadCell,
    WorkloadError,
    WorkloadProfile,
    audit_claim,
    case_from_json,
    render_summary,
    reweight_run,
    weighted_aggregate,
)


def profile() -> WorkloadProfile:
    return WorkloadProfile(
        profile_id="doc-ops-serving",
        version=1,
        cells=(
            WorkloadCell("short-low", 100, 100, 1, 0.2),
            WorkloadCell("short-high", 100, 100, 32, 0.2),
            WorkloadCell("long-low", 5000, 512, 1, 0.3),
            WorkloadCell("long-high", 5000, 512, 32, 0.3),
        ),
    )


def claim(
    prof: WorkloadProfile,
    kind: ClaimKind,
    subject: str,
    rival: str | None = None,
    cell_id: str | None = None,
    claimed_value: float | None = None,
    claimed_aggregate: float | None = None,
) -> Claim:
    return Claim(
        kind=kind,
        subject=subject,
        profile_id=prof.profile_id,
        profile_version=prof.version,
        profile_hash=prof.content_hash,
        rival=rival,
        cell_id=cell_id,
        claimed_value=claimed_value,
        claimed_aggregate=claimed_aggregate,
    )


def fixed_only_run(prof: WorkloadProfile) -> BenchmarkRun:
    return BenchmarkRun.record(
        "fixed",
        prof,
        MetricKind.THROUGHPUT_RPS,
        (
            CellResult("engine-a", "short-low", 120.0),
            CellResult("engine-b", "short-low", 110.0),
        ),
    )


def full_run(prof: WorkloadProfile) -> BenchmarkRun:
    values = {
        "engine-a": {
            "short-low": 120.0,
            "short-high": 400.0,
            "long-low": 20.0,
            "long-high": 60.0,
        },
        "engine-b": {
            "short-low": 110.0,
            "short-high": 380.0,
            "long-low": 30.0,
            "long-high": 90.0,
        },
    }
    return BenchmarkRun.record(
        "full",
        prof,
        MetricKind.THROUGHPUT_RPS,
        tuple(
            CellResult(system, cell_id, value)
            for system, cells in values.items()
            for cell_id, value in cells.items()
        ),
    )


def kinds(report: object) -> set[FindingKind]:
    return {f.kind for f in report.findings}  # type: ignore[attr-defined]


def test_fixed_cell_winner_selection_claim_is_unsupported() -> None:
    prof = profile()
    report = audit_claim(
        fixed_only_run(prof),
        claim(prof, ClaimKind.SELECTION, "engine-a", "engine-b"),
    )
    assert report.claim_status is ClaimStatus.UNSUPPORTED
    assert report.verdict is Verdict.FAIL
    assert FindingKind.MISSING_REQUIRED_CELL in kinds(report)
    # The report shows per-cell results and the coverage gap, so the
    # partial aggregate cannot be quoted as the production number.
    agg = report.aggregate("engine-a")
    assert agg is not None
    assert agg.coverage_weight == pytest.approx(0.2)
    assert set(agg.missing_required_cells) == {
        "short-high",
        "long-low",
        "long-high",
    }


def test_component_claim_from_single_cell_still_passes() -> None:
    prof = profile()
    report = audit_claim(
        fixed_only_run(prof),
        claim(
            prof,
            ClaimKind.COMPONENT,
            "engine-a",
            "engine-b",
            cell_id="short-low",
        ),
    )
    assert report.claim_status is ClaimStatus.SUPPORTED
    assert report.verdict is Verdict.PASS
    assert report.findings == ()


def test_component_claim_for_cell_loser_fails() -> None:
    prof = profile()
    report = audit_claim(
        fixed_only_run(prof),
        claim(
            prof,
            ClaimKind.COMPONENT,
            "engine-b",
            "engine-a",
            cell_id="short-low",
        ),
    )
    assert report.claim_status is ClaimStatus.UNSUPPORTED
    assert FindingKind.WINNER_NOT_SUPPORTED_BY_CELL in kinds(report)


def test_full_matrix_crowns_weighted_winner_not_fixed_winner() -> None:
    prof = profile()
    run = full_run(prof)
    b_report = audit_claim(
        run, claim(prof, ClaimKind.SELECTION, "engine-b", "engine-a")
    )
    assert b_report.claim_status is ClaimStatus.SUPPORTED
    a_report = audit_claim(
        run, claim(prof, ClaimKind.SELECTION, "engine-a", "engine-b")
    )
    assert a_report.claim_status is ClaimStatus.UNSUPPORTED
    assert FindingKind.WINNER_NOT_SUPPORTED_BY_AGGREGATE in kinds(
        a_report
    )
    # Harmonic throughput aggregate, recomputed by hand.
    expected_b = 1.0 / (0.2 / 110 + 0.2 / 380 + 0.3 / 30 + 0.3 / 90)
    agg_b = b_report.aggregate("engine-b")
    assert agg_b is not None and agg_b.value is not None
    assert agg_b.value == pytest.approx(expected_b)
    assert agg_b.coverage_weight == pytest.approx(1.0)


def test_capacity_claim_needs_matrix_and_honest_value() -> None:
    prof = profile()
    partial = audit_claim(
        fixed_only_run(prof),
        claim(
            prof, ClaimKind.CAPACITY, "engine-a", claimed_value=100.0
        ),
    )
    assert partial.claim_status is ClaimStatus.UNSUPPORTED
    assert FindingKind.MISSING_REQUIRED_CELL in kinds(partial)
    over = audit_claim(
        full_run(prof),
        claim(
            prof, ClaimKind.CAPACITY, "engine-b", claimed_value=200.0
        ),
    )
    assert over.claim_status is ClaimStatus.UNSUPPORTED
    assert FindingKind.CAPACITY_EXCEEDS_AGGREGATE in kinds(over)
    honest = audit_claim(
        full_run(prof),
        claim(prof, ClaimKind.CAPACITY, "engine-b", claimed_value=60.0),
    )
    assert honest.claim_status is ClaimStatus.SUPPORTED


def test_capacity_on_latency_run_fails() -> None:
    prof = profile()
    run = BenchmarkRun.record(
        "latency",
        prof,
        MetricKind.LATENCY_MS,
        tuple(
            CellResult("engine-a", c.cell_id, 50.0) for c in prof.cells
        ),
    )
    report = audit_claim(
        run, claim(prof, ClaimKind.CAPACITY, "engine-a", claimed_value=10.0)
    )
    assert report.claim_status is ClaimStatus.UNSUPPORTED
    assert FindingKind.CAPACITY_METRIC_NOT_THROUGHPUT in kinds(report)


def test_latency_selection_uses_weighted_mean_and_lower_wins() -> None:
    prof = profile()
    run = BenchmarkRun.record(
        "latency",
        prof,
        MetricKind.LATENCY_MS,
        tuple(
            [CellResult("fast", c.cell_id, 10.0) for c in prof.cells]
            + [CellResult("slow", c.cell_id, 20.0) for c in prof.cells]
        ),
    )
    report = audit_claim(
        run, claim(prof, ClaimKind.SELECTION, "fast", "slow")
    )
    assert report.claim_status is ClaimStatus.SUPPORTED
    agg = weighted_aggregate(run, "fast")
    assert agg.value == pytest.approx(10.0)


def test_tie_is_not_a_win() -> None:
    prof = profile()
    run = BenchmarkRun.record(
        "tie",
        prof,
        MetricKind.THROUGHPUT_RPS,
        tuple(
            [CellResult("a", c.cell_id, 100.0) for c in prof.cells]
            + [CellResult("b", c.cell_id, 100.0) for c in prof.cells]
        ),
    )
    report = audit_claim(run, claim(prof, ClaimKind.SELECTION, "a", "b"))
    assert report.claim_status is ClaimStatus.UNSUPPORTED
    assert FindingKind.WINNER_NOT_SUPPORTED_BY_AGGREGATE in kinds(report)


def test_threshold_cannot_be_declared_away() -> None:
    with pytest.raises(WorkloadError):
        WorkloadProfile(
            profile_id="gamed",
            version=1,
            cells=(
                WorkloadCell("short", 100, 100, 1, 0.2),
                WorkloadCell("long", 5000, 512, 1, 0.8),
            ),
            required_weight_threshold=0.9,
        )


def test_splitting_a_cell_does_not_make_it_optional() -> None:
    # The long shape carries 0.45 of traffic split into five
    # identical-shape cells of 0.09 each, all below the threshold.
    cells = [WorkloadCell("short", 100, 100, 1, 0.55)] + [
        WorkloadCell(f"long-{i}", 5000, 512, 1, 0.09) for i in range(5)
    ]
    prof = WorkloadProfile(
        profile_id="split", version=1, cells=tuple(cells)
    )
    required = {c.cell_id for c in prof.required_cells()}
    assert required == {"short"} | {f"long-{i}" for i in range(5)}


def test_optional_cell_below_threshold_may_not_be_missing() -> None:
    # The threshold names required cells; the claim still needs the
    # full declared matrix, because the omitted 5 percent carries
    # unbounded values and can reverse a close aggregate.
    prof = WorkloadProfile(
        profile_id="tiny-tail",
        version=1,
        cells=(
            WorkloadCell("main", 100, 100, 1, 0.95),
            WorkloadCell("rare", 9000, 512, 1, 0.05),
        ),
    )
    run = BenchmarkRun.record(
        "main-only",
        prof,
        MetricKind.THROUGHPUT_RPS,
        (
            CellResult("a", "main", 100.0),
            CellResult("b", "main", 90.0),
        ),
    )
    report = audit_claim(run, claim(prof, ClaimKind.SELECTION, "a", "b"))
    assert report.claim_status is ClaimStatus.UNSUPPORTED
    assert FindingKind.INSUFFICIENT_COVERAGE in kinds(report)
    agg = report.aggregate("a")
    assert agg is not None
    assert agg.coverage_weight == pytest.approx(0.95)
    assert agg.missing_required_cells == ()


def test_edited_weights_break_recorded_hash() -> None:
    prof = profile()
    run = full_run(prof)
    tampered_profile = prof.reweighted(
        {
            "short-low": 0.7,
            "short-high": 0.1,
            "long-low": 0.1,
            "long-high": 0.1,
        }
    )
    tampered = BenchmarkRun(
        run_id=run.run_id,
        profile=tampered_profile,
        metric=run.metric,
        results=run.results,
        profile_hash=run.profile_hash,
    )
    report = audit_claim(
        tampered,
        claim(
            tampered_profile, ClaimKind.SELECTION, "engine-a", "engine-b"
        ),
    )
    assert report.claim_status is ClaimStatus.UNSUPPORTED
    assert FindingKind.PROFILE_HASH_MISMATCH in kinds(report)


def test_reweighting_creates_derived_record_original_untouched() -> None:
    prof = profile()
    run = full_run(prof)
    derived = reweight_run(
        run,
        {
            "short-low": 0.7,
            "short-high": 0.1,
            "long-low": 0.1,
            "long-high": 0.1,
        },
        "full-reweighted",
    )
    assert derived.derived_from == run.run_id
    assert derived.profile.version == prof.version + 1
    assert derived.profile.parent_hash == prof.content_hash
    assert derived.profile_hash == derived.profile.content_hash
    # The original record still audits under its own profile.
    assert run.profile.version == 1
    assert run.profile_hash == prof.content_hash
    report = audit_claim(
        run, claim(prof, ClaimKind.SELECTION, "engine-b", "engine-a")
    )
    assert report.claim_status is ClaimStatus.SUPPORTED
    # A claim scoped to the old profile cannot borrow the derived run.
    borrowed = audit_claim(
        derived,
        claim(prof, ClaimKind.SELECTION, "engine-b", "engine-a"),
    )
    assert borrowed.claim_status is ClaimStatus.UNSUPPORTED
    assert FindingKind.CLAIM_PROFILE_MISMATCH in kinds(borrowed)


def test_quoted_aggregate_must_recompute() -> None:
    prof = profile()
    report = audit_claim(
        full_run(prof),
        claim(
            prof,
            ClaimKind.SELECTION,
            "engine-b",
            "engine-a",
            claimed_aggregate=999.0,
        ),
    )
    assert report.claim_status is ClaimStatus.UNSUPPORTED
    assert FindingKind.AGGREGATE_VALUE_MISMATCH in kinds(report)


def test_unknown_cell_result_fails() -> None:
    prof = profile()
    run = BenchmarkRun.record(
        "smuggled",
        prof,
        MetricKind.THROUGHPUT_RPS,
        full_run(prof).results
        + (CellResult("engine-a", "not-in-profile", 10000.0),),
    )
    report = audit_claim(
        run, claim(prof, ClaimKind.SELECTION, "engine-a", "engine-b")
    )
    assert report.claim_status is ClaimStatus.UNSUPPORTED
    assert FindingKind.UNKNOWN_CELL_RESULT in kinds(report)


def test_no_results_is_unknown_never_pass() -> None:
    prof = profile()
    run = BenchmarkRun.record(
        "empty", prof, MetricKind.THROUGHPUT_RPS, ()
    )
    report = audit_claim(
        run, claim(prof, ClaimKind.SELECTION, "engine-a", "engine-b")
    )
    assert report.verdict is Verdict.UNKNOWN
    assert report.claim_status is ClaimStatus.UNSUPPORTED


def test_profile_validation_rejects_bad_distributions() -> None:
    with pytest.raises(WorkloadError):  # weights do not sum to 1
        WorkloadProfile(
            profile_id="bad",
            version=1,
            cells=(WorkloadCell("only", 100, 100, 1, 0.5),),
        )
    with pytest.raises(WorkloadError):  # duplicate cell id
        WorkloadProfile(
            profile_id="bad",
            version=1,
            cells=(
                WorkloadCell("dup", 100, 100, 1, 0.5),
                WorkloadCell("dup", 200, 100, 1, 0.5),
            ),
        )
    with pytest.raises(WorkloadError):  # bool is not a weight
        WorkloadCell("x", 100, 100, 1, True)  # type: ignore[arg-type]
    with pytest.raises(WorkloadError):  # NaN result
        CellResult("a", "short-low", float("nan"))
    with pytest.raises(WorkloadError):  # duplicate result
        BenchmarkRun.record(
            "dup",
            profile(),
            MetricKind.THROUGHPUT_RPS,
            (
                CellResult("a", "short-low", 1.0),
                CellResult("a", "short-low", 2.0),
            ),
        )


def test_claim_shape_validation() -> None:
    prof = profile()
    with pytest.raises(WorkloadError):  # selection with a cell
        claim(
            prof,
            ClaimKind.SELECTION,
            "engine-a",
            "engine-b",
            cell_id="short-low",
        )
    with pytest.raises(WorkloadError):  # capacity without a value
        claim(prof, ClaimKind.CAPACITY, "engine-a")
    with pytest.raises(WorkloadError):  # subject equals rival
        claim(prof, ClaimKind.SELECTION, "engine-a", "engine-a")


def test_json_round_trip_and_strict_keys() -> None:
    prof = profile()
    run = full_run(prof)
    payload = {
        "run": {
            "run_id": run.run_id,
            "profile": {
                "profile_id": prof.profile_id,
                "version": prof.version,
                "cells": [
                    {
                        "cell_id": c.cell_id,
                        "input_tokens": c.input_tokens,
                        "output_tokens": c.output_tokens,
                        "concurrency": c.concurrency,
                        "weight": c.weight,
                    }
                    for c in prof.cells
                ],
            },
            "metric": "throughput_rps",
            "results": [
                {
                    "system": r.system,
                    "cell_id": r.cell_id,
                    "value": r.value,
                }
                for r in run.results
            ],
            "profile_hash": run.profile_hash,
        },
        "claim": {
            "kind": "selection",
            "subject": "engine-b",
            "rival": "engine-a",
            "profile_id": prof.profile_id,
            "profile_version": prof.version,
            "profile_hash": prof.content_hash,
        },
    }
    parsed_run, parsed_claim = case_from_json(json.dumps(payload))
    report = audit_claim(parsed_run, parsed_claim)
    assert report.claim_status is ClaimStatus.SUPPORTED
    assert "claim_status: supported" in render_summary(report)
    payload["run"]["extra"] = True
    with pytest.raises(WorkloadError):
        case_from_json(json.dumps(payload))


def test_cli_on_shipped_example(capsys: pytest.CaptureFixture[str]) -> None:
    from pathlib import Path

    from agenteval_bench.cli import cmd_workload_realism

    example = (
        Path(__file__).resolve().parents[1]
        / "examples"
        / "workload-realism-case.json"
    )
    assert cmd_workload_realism(["--case", str(example)]) == 0
    out = capsys.readouterr().out
    assert "claim_status: supported" in out
    assert "workload_realism_violation_rate: 0.0000" in out
    assert cmd_workload_realism([]) == 2
    assert cmd_workload_realism(["--case", "/nonexistent.json"]) == 2


def test_many_subthreshold_cells_cannot_be_evaded_in_aggregate() -> None:
    # Eleven distinct cells at 1/11 each: none is required alone,
    # but measuring one cell per system (different cells) must not
    # support a selection claim at 9 percent coverage.
    cells = tuple(
        WorkloadCell(f"c{i}", 100 + i, 100, 1, 1.0 / 11) for i in range(11)
    )
    prof = WorkloadProfile(profile_id="split11", version=1, cells=cells)
    assert prof.required_cells() == ()
    run = BenchmarkRun.record(
        "one-cell-each",
        prof,
        MetricKind.THROUGHPUT_RPS,
        (
            CellResult("a", "c0", 120.0),
            CellResult("b", "c1", 110.0),
        ),
    )
    report = audit_claim(run, claim(prof, ClaimKind.SELECTION, "a", "b"))
    assert report.claim_status is ClaimStatus.UNSUPPORTED
    assert FindingKind.INSUFFICIENT_COVERAGE in kinds(report)
    assert FindingKind.ASYMMETRIC_COVERAGE in kinds(report)


def test_optional_cell_measured_for_one_side_only_fails() -> None:
    prof = WorkloadProfile(
        profile_id="asym",
        version=1,
        cells=(
            WorkloadCell("main", 100, 100, 1, 0.95),
            WorkloadCell("rare", 9000, 512, 1, 0.05),
        ),
    )
    run = BenchmarkRun.record(
        "asym",
        prof,
        MetricKind.THROUGHPUT_RPS,
        (
            CellResult("a", "main", 100.0),
            CellResult("a", "rare", 100.0),
            CellResult("b", "main", 90.0),
        ),
    )
    report = audit_claim(run, claim(prof, ClaimKind.SELECTION, "a", "b"))
    assert report.claim_status is ClaimStatus.UNSUPPORTED
    assert FindingKind.ASYMMETRIC_COVERAGE in kinds(report)


def test_small_omitted_share_still_blocks_close_claim() -> None:
    cells = [WorkloadCell("main", 100, 100, 1, 0.91)] + [
        WorkloadCell(f"long-{i}", 5000 + i, 512, 1, 0.01)
        for i in range(9)
    ]
    prof = WorkloadProfile(profile_id="close", version=1, cells=tuple(cells))
    run = BenchmarkRun.record(
        "main-only",
        prof,
        MetricKind.THROUGHPUT_RPS,
        (
            CellResult("a", "main", 100.0),
            CellResult("b", "main", 99.0),
        ),
    )
    report = audit_claim(run, claim(prof, ClaimKind.SELECTION, "a", "b"))
    assert report.claim_status is ClaimStatus.UNSUPPORTED
    assert FindingKind.INSUFFICIENT_COVERAGE in kinds(report)
    capacity = audit_claim(
        run, claim(prof, ClaimKind.CAPACITY, "a", claimed_value=50.0)
    )
    assert capacity.claim_status is ClaimStatus.UNSUPPORTED
