"""Differential new-failure gate demo (arena#102).

One new failure blocks even inside a naive absolute threshold; a
candidate with fewer, all-known failures passes and shows the
overlap; an all-known empty delta passes at any baseline size; a
suite mismatch is UNKNOWN, never an empty delta; a forged PASS
does not verify.
"""

from __future__ import annotations

import hashlib
from dataclasses import replace

from agenteval_bench.differential_gate import (
    BaselineKind,
    CaseOutcome,
    DifferentialCase,
    DifferentialGateError,
    DifferentialVerdict,
    Outcome,
    SuiteRun,
    evaluate_differential,
    render_gate_summary,
    require_pass,
)

DIGEST = hashlib.sha256(b"warehouse-benchmark-suite-v3").hexdigest()
IDS = tuple(f"F{i}" for i in range(1, 7))


def _run(run_id: str, failures: set[str], digest: str = DIGEST) -> SuiteRun:
    return SuiteRun(
        run_id=run_id,
        suite_id="warehouse-benchmark",
        suite_digest=digest,
        outcomes=tuple(
            CaseOutcome(c, Outcome.FAIL if c in failures else Outcome.PASS)
            for c in IDS
        ),
    )


def _case(base: set[str], cand: set[str], **kw: object) -> DifferentialCase:
    return DifferentialCase(
        case_ids=IDS,
        baseline_kind=BaselineKind.REPLAY_OF_LIVE,
        baseline=_run("live-1", base),
        candidate=_run("cand-1", cand, **kw),  # type: ignore[arg-type]
    )


def main() -> None:
    base = {"F1", "F2", "F3", "F4", "F5"}

    # One new failure blocks, though 6 absolute failures sit inside
    # a naive threshold of, say, 10.
    report = evaluate_differential(_case(base, base | {"F6"}))
    print(render_gate_summary(report))
    assert report.verdict is DifferentialVerdict.BLOCK
    assert report.new_failures == ("F6",)
    assert report.culprit_set_size == 1

    # Fewer failures, all known: PASS, overlap shown, fixed named.
    report = evaluate_differential(_case(base, {"F1", "F3"}))
    print(render_gate_summary(report))
    assert report.verdict is DifferentialVerdict.PASS
    assert report.baseline_overlap == ("F1", "F3")
    assert report.fixed_failures == ("F2", "F4", "F5")
    require_pass(report)

    # Empty delta passes regardless of baseline size.
    report = evaluate_differential(_case(base, set(base)))
    assert report.verdict is DifferentialVerdict.PASS
    assert report.culprit_set_size == 0

    # A different suite digest is UNKNOWN, not an empty delta.
    other = hashlib.sha256(b"other-suite").hexdigest()
    report = evaluate_differential(_case(base, set(), digest=other))
    assert report.verdict is DifferentialVerdict.UNKNOWN

    # A forged PASS (dataclasses.replace on a BLOCK) does not verify.
    blocked = evaluate_differential(_case(base, base | {"F6"}))
    forged = replace(blocked, verdict=DifferentialVerdict.PASS)
    try:
        require_pass(forged)
    except DifferentialGateError:
        pass
    else:  # pragma: no cover
        raise AssertionError("forged PASS verified")

    print(
        "differential-gate demo: one new failure BLOCKs inside a naive "
        "threshold, all-known delta PASSes with overlap shown, suite "
        "mismatch UNKNOWN, forged PASS refused"
    )


if __name__ == "__main__":
    main()
