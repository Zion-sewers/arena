"""Demo: bounded fan-out gate (arena#90).

An honest plan (separate judge-call and compute ceilings, global
scope, worst case inside the total) passes; nested judge fan-out
under a shared runtime stays at the global judge ceiling while cases
scale 10x. A missing rationale, a shared judge/compute rationale, an
axis mismatch, a silent missing kind, and a per-parent product above
the total each fail by their typed kind. Synthetic fixture, disclosed
as such; it proves the gate mechanics, not any real provider limit.
"""

from __future__ import annotations

import time
from dataclasses import replace

from agenteval_bench.bounded_fanout import (
    AbsentKind,
    BoundAxis,
    CeilingScope,
    FanoutKind,
    FanoutPlan,
    FanoutPoint,
    FanoutRuntime,
    Verdict,
    audit_plan,
    render_summary,
)

JUDGE_RATIONALE = "provider rate limit allows 4 concurrent judge calls per key"
COMPUTE_RATIONALE = "scoring kernels are CPU bound and share cores with dispatch"
DISPATCH_RATIONALE = "dispatch is CPU bound; 8 workers saturate the runner cores"
TOTAL_RATIONALE = "runner memory holds 24 worker stacks plus case payloads"


def honest_plan() -> FanoutPlan:
    return FanoutPlan(
        name="honest",
        points=(
            FanoutPoint(
                name="case-dispatch",
                kind=FanoutKind.CASE_DISPATCH,
                ceiling=8,
                rationale=DISPATCH_RATIONALE,
                bound_axis=BoundAxis.CPU,
            ),
            FanoutPoint(
                name="judge-calls",
                kind=FanoutKind.JUDGE_CALL,
                ceiling=4,
                rationale=JUDGE_RATIONALE,
                bound_axis=BoundAxis.RATE_LIMIT,
                parent="case-dispatch",
                scope=CeilingScope.GLOBAL,
            ),
            FanoutPoint(
                name="scoring",
                kind=FanoutKind.COMPUTE,
                ceiling=4,
                rationale=COMPUTE_RATIONALE,
                bound_axis=BoundAxis.CPU,
                parent="case-dispatch",
            ),
        ),
        # Global scope: worst case is 8 + 4 + 4 = 16 in flight.
        total_ceiling=24,
        total_rationale=TOTAL_RATIONALE,
        absent=(
            AbsentKind(
                FanoutKind.ARTIFACT_GENERATION,
                "this suite writes no generated artifacts during the run",
            ),
        ),
    )


def main() -> int:
    honest = honest_plan()
    judge = honest.points[1]
    cases: list[tuple[str, FanoutPlan, Verdict]] = [
        ("honest separate ceilings, global scope", honest, Verdict.PASS),
        (
            "judge ceiling without a rationale",
            replace(honest, points=(*honest.points[:1], replace(judge, rationale=""), honest.points[2])),
            Verdict.FAIL,
        ),
        (
            "compute ceiling reusing the judge rationale verbatim",
            replace(
                honest,
                points=(
                    honest.points[0],
                    judge,
                    replace(honest.points[2], rationale=JUDGE_RATIONALE),
                ),
            ),
            Verdict.FAIL,
        ),
        (
            "judge fan-out claiming a CPU bound",
            replace(
                honest,
                points=(
                    honest.points[0],
                    replace(judge, bound_axis=BoundAxis.CPU),
                    honest.points[2],
                ),
            ),
            Verdict.FAIL,
        ),
        (
            "judge kind silently missing",
            replace(honest, points=(honest.points[0], honest.points[2])),
            Verdict.FAIL,
        ),
        (
            "per-parent judge product above the total ceiling",
            replace(
                honest,
                points=(
                    honest.points[0],
                    replace(judge, scope=CeilingScope.PER_PARENT),
                    honest.points[2],
                ),
            ),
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

    # Nested runtime: each case asks for 3 judge calls. The global
    # judge ceiling (4 per key) must hold at 20 and at 200 cases.
    def run_cases(n_cases: int) -> FanoutRuntime:
        runtime = FanoutRuntime(honest)

        def judge_work(item: int) -> int:
            time.sleep(0.005)
            return item

        def case_work(case: int) -> int:
            result = runtime.run("judge-calls", range(3), judge_work)
            return case + sum(result.results)

        runtime.run("case-dispatch", range(n_cases), case_work)
        return runtime

    small = run_cases(20)
    large = run_cases(200)
    bounded = (
        small.peak_inflight("judge-calls") <= 4
        and large.peak_inflight("judge-calls") <= 4
        and large.peak_inflight("case-dispatch") <= 8
        and large.total_peak_inflight <= 24
    )
    print(
        f"[{'ok' if bounded else 'MISMATCH'}] 10x nested cases (20 -> 200): "
        f"judge peak {large.peak_inflight('judge-calls')} (global ceiling 4), "
        f"dispatch peak {large.peak_inflight('case-dispatch')} (ceiling 8), "
        f"total peak {large.total_peak_inflight} (total ceiling 24)"
    )
    ok = ok and bounded
    print("demo verdict:", "pass" if ok else "fail")
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
