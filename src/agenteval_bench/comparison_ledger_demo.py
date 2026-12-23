"""Demo for the comparison ledger + multiplicity control (arena#94).

Scenarios, each asserted by name:
- 20 pure-noise configs (seeded) register K=20; the uncorrected best
  looks significant raw and is refused after Bonferroni control,
  with the uncorrected best and K named in the report;
- a real 0.3-sigma effect in a same-size ledger passes the gate;
- Benjamini-Hochberg agrees on both;
- an unregistered claim fails by name, and a sealed ledger refuses
  late registration, so K cannot shrink or grow under a claim.
"""

from __future__ import annotations

import random

from agenteval_bench.comparison_ledger import (
    ComparisonEntry,
    ComparisonKind,
    ComparisonLedger,
    ComparisonLedgerError,
    CorrectionMethod,
    FindingKind,
    Verdict,
    evaluate_claim,
    render_summary,
)

SE = 0.1


def _check(name: str, condition: bool) -> None:
    print(f"  {'ok' if condition else 'FAIL'}: {name}")
    if not condition:
        raise SystemExit(f"comparison-ledger demo failed: {name}")


def _entry(entry_id: str, delta: float) -> ComparisonEntry:
    return ComparisonEntry(
        entry_id=entry_id,
        config_id=entry_id,
        kind=ComparisonKind.CONFIG,
        delta=delta,
        standard_error=SE,
    )


def _noise() -> tuple[ComparisonEntry, ...]:
    rng = random.Random(0)
    return tuple(
        _entry(f"cfg-{index:02d}", rng.gauss(0.0, SE)) for index in range(20)
    )


def _sealed(
    entries: tuple[ComparisonEntry, ...],
    method: CorrectionMethod = CorrectionMethod.BONFERRONI,
) -> ComparisonLedger:
    ledger = ComparisonLedger(campaign_id="demo-campaign", method=method)
    for entry in entries:
        ledger = ledger.register(entry)
    return ledger.seal()


def main() -> None:
    noise = _noise()
    best = max(noise, key=lambda e: e.delta)
    report = evaluate_claim(_sealed(noise), best.entry_id)
    print(render_summary(report))
    _check("20 noise configs register K=20", report.comparison_count == 20)
    _check(
        "uncorrected best looks significant raw (the trap is real)",
        best.raw_p < 0.05,
    )
    _check("no winner crowned from pure noise", report.verdict is Verdict.FAIL)
    _check(
        "refusal is named multiplicity_refused",
        any(f.kind is FindingKind.MULTIPLICITY_REFUSED for f in report.findings),
    )
    _check("headline prints K beside the delta", "K=20" in report.headline)

    real = noise[:19] + (_entry("cfg-real", 0.3),)
    report = evaluate_claim(_sealed(real), "cfg-real")
    print(render_summary(report))
    _check(
        "real 0.3-sigma effect passes the same-size ledger",
        report.verdict is Verdict.PASS,
    )

    report = evaluate_claim(
        _sealed(noise, CorrectionMethod.BENJAMINI_HOCHBERG), best.entry_id
    )
    _check("BH also refuses the noise winner", report.verdict is Verdict.FAIL)
    report = evaluate_claim(
        _sealed(real, CorrectionMethod.BENJAMINI_HOCHBERG), "cfg-real"
    )
    _check("BH also crowns the real effect", report.verdict is Verdict.PASS)

    ledger = _sealed(noise)
    report = evaluate_claim(ledger, "cfg-never-ran")
    print(render_summary(report))
    _check(
        "unregistered claim is a gate failure",
        report.verdict is Verdict.FAIL
        and any(
            f.kind is FindingKind.UNREGISTERED_CLAIM for f in report.findings
        ),
    )
    try:
        ledger.register(_entry("cfg-late", 0.5))
    except ComparisonLedgerError:
        _check("sealed ledger refuses late registration", True)
    else:
        _check("sealed ledger refuses late registration", False)

    print("comparison-ledger demo: all scenarios hold")


if __name__ == "__main__":
    main()
