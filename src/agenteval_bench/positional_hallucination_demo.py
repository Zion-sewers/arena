"""Demo: positional hallucination probe (issue #78).

Run: PYTHONPATH=src python -m agenteval_bench.positional_hallucination_demo
Exits non-zero unless the complex slice flags tail-degradation, the
simple slice stays no-signal, the recorded decision passes the run
review, and dropping the decision fails it.
"""

from __future__ import annotations

import sys
from pathlib import Path

from agenteval_bench.positional_hallucination import (
    RunReviewVerdict,
    SliceVerdict,
    analyze_positional,
    positional_case_from_json,
    render_positional_summary,
    review_run,
)


def main() -> int:
    example = Path(__file__).resolve().parents[2] / "examples" / "positional-case.json"
    claims, decisions = positional_case_from_json(example.read_text(encoding="utf-8"))
    report = analyze_positional(claims)
    review = review_run(report, decisions)
    print(render_positional_summary(report, review))
    ignored = review_run(report, ())
    print(f"review with the decision dropped: {ignored.verdict.value} "
          f"(missing: {list(ignored.missing_decisions)})")
    by_slice = {s.slice_name: s.verdict for s in report.slices}
    ok = (
        by_slice.get("complex") is SliceVerdict.TAIL_DEGRADATION
        and by_slice.get("simple") is SliceVerdict.NO_SIGNAL
        and review.verdict is RunReviewVerdict.PASS
        and ignored.verdict is RunReviewVerdict.FAIL
    )
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
