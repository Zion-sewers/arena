"""Demo for the comparison ledger + multiplicity control (arena#94).

Scenarios, each asserted by name:
- plan 20 configs, seal before any result exists, then record
  seeded pure-noise results: K=20, the uncorrected best looks
  significant raw and is refused after Bonferroni control, with the
  uncorrected best, K, and the delta that would have passed named;
- a real 0.3-sigma effect in a same-size planned ledger passes;
- planned-but-unrecorded comparisons still count in K, so not
  reporting losers does not shrink the budget;
- an unregistered claim fails by name, a sealed ledger refuses late
  planning, recording before the seal is refused, and a shrunken-K
  rebuild fails against the pinned campaign-start digest.
"""

from __future__ import annotations

import random

from agenteval_bench.comparison_ledger import (
    ComparisonKind,
    ComparisonLedger,
    ComparisonLedgerError,
    FindingKind,
    PlannedComparison,
    Verdict,
    evaluate_claim,
    render_summary,
)

SE = 0.1


def _check(name: str, condition: bool) -> None:
    print(f"  {'ok' if condition else 'FAIL'}: {name}")
    if not condition:
        raise SystemExit(f"comparison-ledger demo failed: {name}")


def _planned(count: int = 20) -> ComparisonLedger:
    ledger = ComparisonLedger(campaign_id="demo-campaign")
    for index in range(count):
        ledger = ledger.register(
            PlannedComparison(
                entry_id=f"cfg-{index:02d}",
                config_id=f"cfg-{index:02d}",
                kind=ComparisonKind.CONFIG,
                variant="primary",
            )
        )
    return ledger


def _noise_deltas() -> list[float]:
    rng = random.Random(0)
    return [rng.gauss(0.0, SE) for _ in range(20)]


def _recorded(deltas: list[float]) -> ComparisonLedger:
    ledger = _planned(len(deltas)).seal()
    for index, delta in enumerate(deltas):
        ledger = ledger.record(f"cfg-{index:02d}", delta, SE)
    return ledger


def main() -> None:
    plan = _planned()
    pinned_digest = plan.digest
    print(f"campaign-start plan digest: {pinned_digest}")
    try:
        plan.record("cfg-00", 0.5, SE)
    except ComparisonLedgerError:
        _check("recording before the seal is refused", True)
    else:
        _check("recording before the seal is refused", False)

    deltas = _noise_deltas()
    best_index = max(range(20), key=lambda i: deltas[i])
    best_id = f"cfg-{best_index:02d}"
    ledger = _recorded(deltas)
    report = evaluate_claim(ledger, best_id, expected_digest=pinned_digest)
    print(render_summary(report))
    _check("20 planned configs register K=20", report.comparison_count == 20)
    _check(
        "uncorrected best looks significant raw (the trap is real)",
        report.uncorrected_best_raw_p is not None
        and report.uncorrected_best_raw_p < 0.05,
    )
    _check("no winner crowned from pure noise", report.verdict is Verdict.FAIL)
    _check(
        "refusal is named multiplicity_refused",
        any(f.kind is FindingKind.MULTIPLICITY_REFUSED for f in report.findings),
    )
    _check("headline prints K beside the delta", "K=20" in report.headline)
    _check(
        "refusal states the delta that would have passed",
        report.required_delta_to_pass is not None
        and report.required_delta_to_pass > deltas[best_index],
    )

    real = deltas[:19] + [0.3]
    real_ledger = _recorded(real)
    report = evaluate_claim(
        real_ledger, "cfg-19", expected_digest=pinned_digest
    )
    print(render_summary(report))
    _check(
        "real 0.3-sigma effect passes the same-size ledger",
        report.verdict is Verdict.PASS,
    )

    # Not reporting losers does not shrink K: record only the noise
    # winner against the full sealed plan and it is still refused.
    partial = _planned().seal().record(best_id, deltas[best_index], SE)
    report = evaluate_claim(partial, best_id, expected_digest=pinned_digest)
    print(render_summary(report))
    _check(
        "unrecorded planned comparisons still count in K",
        report.comparison_count == 20 and report.unrecorded_count == 19,
    )
    _check(
        "winner-only reporting is refused as incomplete results",
        report.verdict is Verdict.FAIL
        and any(
            f.kind is FindingKind.INCOMPLETE_RESULTS for f in report.findings
        ),
    )
    unpinned = evaluate_claim(_recorded(real), "cfg-19")
    _check(
        "unpinned claim cannot crown, even with a real effect",
        unpinned.verdict is Verdict.FAIL
        and any(f.kind is FindingKind.UNPINNED_PLAN for f in unpinned.findings),
    )

    report = evaluate_claim(
        ledger, "cfg-never-planned", expected_digest=pinned_digest
    )
    _check(
        "unregistered claim is a gate failure",
        report.verdict is Verdict.FAIL
        and any(
            f.kind is FindingKind.UNREGISTERED_CLAIM for f in report.findings
        ),
    )
    try:
        ledger.register(
            PlannedComparison(
                entry_id="cfg-late",
                config_id="cfg-late",
                kind=ComparisonKind.CONFIG,
                variant="primary",
            )
        )
    except ComparisonLedgerError:
        _check("sealed ledger refuses late planning", True)
    else:
        _check("sealed ledger refuses late planning", False)

    # Retroactive shrinking: rebuild with only the winner planned.
    # Against the pinned campaign-start digest it crowns nobody.
    shrunk = (
        ComparisonLedger(campaign_id="demo-campaign")
        .register(
            PlannedComparison(
                entry_id=best_id,
                config_id=best_id,
                kind=ComparisonKind.CONFIG,
                variant="primary",
            )
        )
        .seal()
        .record(best_id, deltas[best_index], SE)
    )
    report = evaluate_claim(shrunk, best_id, expected_digest=pinned_digest)
    print(render_summary(report))
    _check(
        "shrunken-K rebuild fails against the pinned digest",
        report.verdict is Verdict.FAIL
        and any(f.kind is FindingKind.DIGEST_MISMATCH for f in report.findings),
    )

    print("comparison-ledger demo: all scenarios hold")


if __name__ == "__main__":
    main()
