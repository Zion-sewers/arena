"""Demo: workload-realism gate (arena#105).

Engine A wins the fixed 100-token cell; engine B wins the declared
production matrix, where long documents carry most of the weight.
The naive harness crowns A from the fixed cell. The gate marks A's
selection claim UNSUPPORTED until the required cells are run, keeps
A's component claim on the fixed cell legal, supports B's selection
claim on the full matrix, and refuses a capacity claim above the
profile-weighted throughput. Synthetic fixture, disclosed as such;
it proves the gate mechanics, not any real engine's quality.
"""

from __future__ import annotations

from agenteval_bench.workload_realism import (
    BenchmarkRun,
    CellResult,
    Claim,
    ClaimKind,
    ClaimStatus,
    MetricKind,
    WorkloadCell,
    WorkloadProfile,
    audit_claim,
    render_summary,
)


def _profile() -> WorkloadProfile:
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


def _claim(
    profile: WorkloadProfile,
    kind: ClaimKind,
    subject: str,
    rival: str | None = None,
    cell_id: str | None = None,
    claimed_value: float | None = None,
) -> Claim:
    return Claim(
        kind=kind,
        subject=subject,
        profile_id=profile.profile_id,
        profile_version=profile.version,
        profile_hash=profile.content_hash,
        rival=rival,
        cell_id=cell_id,
        claimed_value=claimed_value,
    )


def main() -> int:
    profile = _profile()
    fixed_only = BenchmarkRun.record(
        "fixed-cell-run",
        profile,
        MetricKind.THROUGHPUT_RPS,
        (
            CellResult("engine-a", "short-low", 120.0),
            CellResult("engine-b", "short-low", 110.0),
        ),
    )
    full = BenchmarkRun.record(
        "full-matrix-run",
        profile,
        MetricKind.THROUGHPUT_RPS,
        (
            CellResult("engine-a", "short-low", 120.0),
            CellResult("engine-a", "short-high", 400.0),
            CellResult("engine-a", "long-low", 20.0),
            CellResult("engine-a", "long-high", 60.0),
            CellResult("engine-b", "short-low", 110.0),
            CellResult("engine-b", "short-high", 380.0),
            CellResult("engine-b", "long-low", 30.0),
            CellResult("engine-b", "long-high", 90.0),
        ),
    )

    cases = [
        (
            "naive selection claim for A from the fixed cell only",
            audit_claim(
                fixed_only,
                _claim(
                    profile, ClaimKind.SELECTION, "engine-a", "engine-b"
                ),
            ),
            ClaimStatus.UNSUPPORTED,
        ),
        (
            "component claim for A on the fixed cell stays legal",
            audit_claim(
                fixed_only,
                _claim(
                    profile,
                    ClaimKind.COMPONENT,
                    "engine-a",
                    "engine-b",
                    cell_id="short-low",
                ),
            ),
            ClaimStatus.SUPPORTED,
        ),
        (
            "selection claim for B on the full matrix",
            audit_claim(
                full,
                _claim(
                    profile, ClaimKind.SELECTION, "engine-b", "engine-a"
                ),
            ),
            ClaimStatus.SUPPORTED,
        ),
        (
            "selection claim for A on the full matrix (reversal)",
            audit_claim(
                full,
                _claim(
                    profile, ClaimKind.SELECTION, "engine-a", "engine-b"
                ),
            ),
            ClaimStatus.UNSUPPORTED,
        ),
        (
            "capacity claim above the weighted throughput",
            audit_claim(
                full,
                _claim(
                    profile,
                    ClaimKind.CAPACITY,
                    "engine-b",
                    claimed_value=200.0,
                ),
            ),
            ClaimStatus.UNSUPPORTED,
        ),
    ]
    failed = 0
    for label, report, expected in cases:
        print(f"== {label} ==")
        print(render_summary(report))
        if report.claim_status is not expected:
            print(
                f"DEMO FAILURE: expected {expected.value}, got "
                f"{report.claim_status.value}"
            )
            failed += 1
    if failed:
        return 1
    print(
        "workload-realism demo: fixed cell crowns A, production "
        "matrix crowns B, gate scopes each claim to its workload"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
