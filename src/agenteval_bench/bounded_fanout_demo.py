"""Demo: bounded fan-out gate (arena#90).

An honest plan (separate judge-call and compute ceilings, nested
product inside the total) passes and runs 10x cases without growing
workers. A missing rationale, a shared judge/compute rationale, an
axis mismatch, a silent missing judge kind, and a nested product
above the total each fail by their typed kind. Synthetic fixture,
disclosed as such; it proves the gate mechanics, not any real
provider's rate limit.
"""

from __future__ import annotations

import time
from dataclasses import replace

from agenteval_bench.bounded_fanout import (
    BoundAxis,
    FanoutKind,
    FanoutPlan,
    FanoutPoint,
    Verdict,
    audit_plan,
    render_summary,
    run_bounded,
)

JUDGE_RATIONALE = "provider rate limit allows 4 concurrent judge calls per key"
COMPUTE_RATIONALE = "scoring is CPU bound; 8 workers saturate the runner cores"
TOTAL_RATIONALE = "runner memory holds 48 worker stacks plus case payloads"


def honest_plan() -> FanoutPlan:
    return FanoutPlan(
        name="honest",
        points=(
            FanoutPoint(
                name="case-dispatch",
                kind=FanoutKind.COMPUTE,
                ceiling=8,
                rationale=COMPUTE_RATIONALE,
                bound_axis=BoundAxis.CPU,
            ),
            FanoutPoint(
                name="judge-calls",
                kind=FanoutKind.JUDGE_CALL,
                ceiling=4,
                rationale=JUDGE_RATIONALE,
                bound_axis=BoundAxis.RATE_LIMIT,
                parent="case-dispatch",
            ),
        ),
        # Worst case: 8 case workers + 8 * 4 judge calls = 40.
        total_ceiling=48,
        total_rationale=TOTAL_RATIONALE,
    )


def main() -> int:
    honest = honest_plan()
    judge = honest.points[1]
    cases: list[tuple[str, FanoutPlan, Verdict]] = [
        ("honest separate ceilings, nested product inside total", honest, Verdict.PASS),
        (
            "judge ceiling without a rationale",
            replace(honest, points=(honest.points[0], replace(judge, rationale=""))),
            Verdict.FAIL,
        ),
        (
            "compute ceiling reusing the judge rationale verbatim",
            replace(
                honest,
                points=(replace(honest.points[0], rationale=JUDGE_RATIONALE), judge),
            ),
            Verdict.FAIL,
        ),
        (
            "judge fan-out claiming a CPU bound",
            replace(
                honest,
                points=(honest.points[0], replace(judge, bound_axis=BoundAxis.CPU)),
            ),
            Verdict.FAIL,
        ),
        (
            "judge kind silently missing",
            replace(honest, points=(honest.points[0],)),
            Verdict.FAIL,
        ),
        (
            "nested product above the total ceiling",
            replace(honest, total_ceiling=16),
            Verdict.FAIL,
        ),
    ]
    ok = True
    for label, plan, expected in cases:
        report = audit_plan(plan)
        status = "ok" if report.verdict is expected else "MISMATCH"
        if report.verdict is not expected:
            ok = False
        print(f"[{status}] {label}: expected {expected.value}")
        print(render_summary(report))

    def work(item: int) -> int:
        time.sleep(0.005)
        return item * 2

    small = run_bounded(honest, "case-dispatch", range(20), work)
    large = run_bounded(honest, "case-dispatch", range(200), work)
    bounded = (
        small.ceiling == large.ceiling == 8
        and small.peak_inflight <= 8
        and large.peak_inflight <= 8
        and large.distinct_workers <= 8
        and large.results == tuple(i * 2 for i in range(200))
    )
    print(
        f"[{'ok' if bounded else 'MISMATCH'}] 10x cases (20 -> 200): "
        f"ceiling {large.ceiling}, peak in flight {large.peak_inflight}, "
        f"distinct workers {large.distinct_workers}"
    )
    ok = ok and bounded
    print("demo verdict:", "pass" if ok else "fail")
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
