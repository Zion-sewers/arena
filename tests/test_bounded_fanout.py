"""Adversarial tests for the bounded fan-out gate (arena#90).

Acceptance: every fan-out point declares ceiling + rationale + bound
axis and a deterministic check rejects missing declarations before any
case runs; 10x case count does not increase worker count anywhere
(flat, nested, or concurrent invocation); judge-call and compute
fan-out carry separate ceilings with separate rationales.
"""

from __future__ import annotations

import json
import threading
import time
from dataclasses import replace
from pathlib import Path

import pytest
from hypothesis import given, settings
from hypothesis import strategies as st

from agenteval_bench.bounded_fanout import (
    AbsentKind,
    BoundAxis,
    BoundedFanoutError,
    CeilingScope,
    FanoutKind,
    FanoutPlan,
    FanoutPoint,
    FanoutRuntime,
    FindingKind,
    Verdict,
    audit_plan,
    audit_source_tree,
    plan_from_json,
    render_summary,
    require_bounded,
    run_bounded,
)

JUDGE_RATIONALE = "provider rate limit allows 4 concurrent judge calls per key"
COMPUTE_RATIONALE = "scoring kernels are CPU bound and share cores with dispatch"
DISPATCH_RATIONALE = "dispatch is CPU bound; 8 workers saturate the runner cores"
TOTAL_RATIONALE = "runner memory holds 24 worker stacks plus case payloads"
ABSENT_ARTIFACT = AbsentKind(
    FanoutKind.ARTIFACT_GENERATION,
    "this suite writes no generated artifacts during the run",
)


def honest_plan() -> FanoutPlan:
    return FanoutPlan(
        name="honest",
        points=(
            FanoutPoint(
                "case-dispatch",
                FanoutKind.CASE_DISPATCH,
                8,
                DISPATCH_RATIONALE,
                BoundAxis.CPU,
            ),
            FanoutPoint(
                "judge-calls",
                FanoutKind.JUDGE_CALL,
                4,
                JUDGE_RATIONALE,
                BoundAxis.RATE_LIMIT,
                parent="case-dispatch",
                scope=CeilingScope.GLOBAL,
            ),
            FanoutPoint(
                "scoring",
                FanoutKind.COMPUTE,
                4,
                COMPUTE_RATIONALE,
                BoundAxis.CPU,
                parent="case-dispatch",
            ),
        ),
        total_ceiling=24,
        total_rationale=TOTAL_RATIONALE,
        absent=(ABSENT_ARTIFACT,),
    )


def kinds(plan: FanoutPlan) -> set[FindingKind]:
    return {f.kind for f in audit_plan(plan).findings}


def with_judge(plan: FanoutPlan, judge: FanoutPoint) -> FanoutPlan:
    return replace(plan, points=(plan.points[0], judge, plan.points[2]))


def test_honest_plan_passes_with_global_worst_case() -> None:
    report = audit_plan(honest_plan())
    assert report.verdict is Verdict.PASS
    assert report.findings == ()
    # Global scope: 8 dispatch + 4 judge + 4 scoring, no multiplication.
    assert report.worst_case_inflight == 16
    assert "PASS" in render_summary(report)


def test_per_parent_scope_prices_the_product() -> None:
    plan = honest_plan()
    per_parent = with_judge(
        plan, replace(plan.points[1], scope=CeilingScope.PER_PARENT)
    )
    report = audit_plan(per_parent)
    # 8 dispatch + 8*4 judge + 4 scoring = 44, above the total of 24.
    assert report.worst_case_inflight == 44
    assert FindingKind.TOTAL_EXCEEDED in {f.kind for f in report.findings}
    raised = replace(per_parent, total_ceiling=48)
    assert audit_plan(raised).verdict is Verdict.PASS


def test_missing_rationale_fails_before_any_case_runs() -> None:
    plan = honest_plan()
    bad = with_judge(plan, replace(plan.points[1], rationale="  "))
    assert FindingKind.MISSING_RATIONALE in kinds(bad)
    ran: list[int] = []
    with pytest.raises(BoundedFanoutError):
        run_bounded(bad, "case-dispatch", range(5), ran.append)
    assert ran == []


def test_missing_ceiling_and_global_ceiling_shapes_cannot_parse() -> None:
    base = {
        "name": "x",
        "total_ceiling": 24,
        "total_rationale": TOTAL_RATIONALE,
        "points": [
            {
                "name": "judge-calls",
                "kind": "judge_call",
                "rationale": JUDGE_RATIONALE,
                "bound_axis": "rate_limit",
            }
        ],
    }
    with pytest.raises(BoundedFanoutError, match="ceiling"):
        plan_from_json(json.dumps(base))
    global_shape = {**base, "ceiling": 16, "points": []}
    with pytest.raises(BoundedFanoutError, match="unknown keys"):
        plan_from_json(json.dumps(global_shape))


def test_shared_judge_compute_rationale_fails() -> None:
    plan = honest_plan()
    bad = replace(
        plan,
        points=(
            plan.points[0],
            plan.points[1],
            replace(plan.points[2], rationale=JUDGE_RATIONALE),
        ),
    )
    assert FindingKind.SHARED_RATIONALE in kinds(bad)


def test_axis_mismatch_fails_both_directions() -> None:
    plan = honest_plan()
    judge_cpu = with_judge(plan, replace(plan.points[1], bound_axis=BoundAxis.CPU))
    compute_rate = replace(
        plan,
        points=(
            plan.points[0],
            plan.points[1],
            replace(plan.points[2], bound_axis=BoundAxis.RATE_LIMIT),
        ),
    )
    assert FindingKind.AXIS_MISMATCH in kinds(judge_cpu)
    assert FindingKind.AXIS_MISMATCH in kinds(compute_rate)


def test_every_kind_must_be_declared_or_declared_absent() -> None:
    plan = honest_plan()
    no_judge = replace(plan, points=(plan.points[0], plan.points[2]))
    assert FindingKind.MISSING_KIND in kinds(no_judge)
    no_artifact_declaration = replace(plan, absent=())
    assert FindingKind.MISSING_KIND in kinds(no_artifact_declaration)
    declared_absent_judge = replace(
        no_judge,
        absent=(
            ABSENT_ARTIFACT,
            AbsentKind(
                FanoutKind.JUDGE_CALL,
                "deterministic scoring only; no judge calls in this suite",
            ),
        ),
    )
    assert audit_plan(declared_absent_judge).verdict is Verdict.PASS


def test_contradictory_absence_fails() -> None:
    plan = replace(
        honest_plan(),
        absent=(
            ABSENT_ARTIFACT,
            AbsentKind(
                FanoutKind.JUDGE_CALL,
                "deterministic scoring only; no judge calls in this suite",
            ),
        ),
    )
    assert FindingKind.CONTRADICTORY_ABSENCE in kinds(plan)


def test_parent_cycle_unknown_parent_duplicate_and_zero_ceiling() -> None:
    plan = honest_plan()
    cycle = replace(
        plan,
        points=(
            replace(plan.points[0], parent="judge-calls"),
            plan.points[1],
            plan.points[2],
        ),
    )
    assert FindingKind.PARENT_CYCLE in kinds(cycle)
    unknown = with_judge(plan, replace(plan.points[1], parent="ghost"))
    assert FindingKind.UNKNOWN_PARENT in kinds(unknown)
    dup = replace(plan, points=(*plan.points, plan.points[0]))
    assert FindingKind.DUPLICATE_POINT in kinds(dup)
    zero = with_judge(plan, replace(plan.points[1], ceiling=0))
    assert FindingKind.INVALID_CEILING in kinds(zero)


def test_deep_parent_chain_does_not_recurse() -> None:
    points = [
        FanoutPoint(
            "p0", FanoutKind.CASE_DISPATCH, 1, DISPATCH_RATIONALE, BoundAxis.CPU
        )
    ]
    for i in range(1, 3000):
        points.append(
            FanoutPoint(
                f"p{i}",
                FanoutKind.COMPUTE,
                1,
                COMPUTE_RATIONALE,
                BoundAxis.CPU,
                parent=f"p{i - 1}",
            )
        )
    plan = FanoutPlan(
        name="deep",
        points=tuple(points),
        total_ceiling=10000,
        total_rationale=TOTAL_RATIONALE,
        absent=(
            ABSENT_ARTIFACT,
            AbsentKind(
                FanoutKind.JUDGE_CALL,
                "deterministic scoring only; no judge calls in this suite",
            ),
        ),
    )
    assert audit_plan(plan).worst_case_inflight == 3000


def test_programmatic_construction_is_type_checked() -> None:
    with pytest.raises(BoundedFanoutError):
        FanoutPoint(
            "x",
            FanoutKind.JUDGE_CALL,
            True,  # type: ignore[arg-type]
            JUDGE_RATIONALE,
            BoundAxis.RATE_LIMIT,
        )
    with pytest.raises(BoundedFanoutError):
        FanoutPoint(
            "x",
            FanoutKind.JUDGE_CALL,
            4,
            123,  # type: ignore[arg-type]
            BoundAxis.RATE_LIMIT,
        )


def test_empty_plan_and_require_bounded() -> None:
    assert FindingKind.EMPTY_PLAN in kinds(FanoutPlan("e", (), 24, TOTAL_RATIONALE))
    with pytest.raises(BoundedFanoutError, match="missing_kind"):
        require_bounded(replace(honest_plan(), absent=()))


def test_ten_x_flat_case_count_does_not_increase_workers() -> None:
    plan = honest_plan()

    def work(item: int) -> int:
        time.sleep(0.005)
        return item * 2

    small = run_bounded(plan, "case-dispatch", range(20), work)
    large = run_bounded(plan, "case-dispatch", range(200), work)
    assert small.ceiling == large.ceiling == 8
    assert large.peak_inflight <= 8
    assert large.distinct_workers <= 8
    assert large.results == tuple(i * 2 for i in range(200))


def test_ten_x_nested_cases_keep_global_judge_ceiling() -> None:
    plan = honest_plan()

    def run_cases(n_cases: int) -> FanoutRuntime:
        runtime = FanoutRuntime(plan)

        def judge_work(item: int) -> int:
            time.sleep(0.005)
            return item

        def case_work(case: int) -> int:
            return case + sum(runtime.run("judge-calls", range(3), judge_work).results)

        runtime.run("case-dispatch", range(n_cases), case_work)
        return runtime

    small = run_cases(20)
    large = run_cases(200)
    for runtime in (small, large):
        assert runtime.peak_inflight("judge-calls") <= 4
        assert runtime.peak_inflight("case-dispatch") <= 8
        assert runtime.total_peak_inflight <= 24


def test_concurrent_invocations_share_global_ceiling() -> None:
    runtime = FanoutRuntime(honest_plan())

    def work(item: int) -> int:
        time.sleep(0.01)
        return item

    threads = [
        threading.Thread(
            target=lambda: runtime.run("judge-calls", range(30), work)
        )
        for _ in range(4)
    ]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join()
    assert runtime.peak_inflight("judge-calls") <= 4


def test_same_point_reentry_raises_instead_of_deadlocking() -> None:
    runtime = FanoutRuntime(honest_plan())

    def recursive(item: int) -> int:
        return runtime.run("judge-calls", [item], lambda i: i).results[0]

    with pytest.raises(BoundedFanoutError, match="re-entered"):
        runtime.run("judge-calls", [1], recursive)


def test_windowed_submission_and_error_cancels_pending() -> None:
    runtime = FanoutRuntime(honest_plan())
    executed: list[int] = []
    lock = threading.Lock()

    def boom(item: int) -> int:
        with lock:
            executed.append(item)
        if item == 0:
            raise RuntimeError("first case exploded")
        time.sleep(0.05)
        return item

    with pytest.raises(RuntimeError, match="exploded"):
        runtime.run("case-dispatch", iter(range(500)), boom)
    # Window is 2 * ceiling = 16 outstanding; the other ~484 items
    # were never submitted, let alone executed.
    assert len(executed) <= 16


def test_run_preserves_order_propagates_and_refuses_unknown() -> None:
    plan = honest_plan()
    result = run_bounded(plan, "judge-calls", ["a", "b", "c"], str.upper)
    assert result.results == ("A", "B", "C")
    assert result.scope is CeilingScope.GLOBAL
    with pytest.raises(BoundedFanoutError, match="not declared"):
        run_bounded(plan, "ghost", range(3), lambda i: i)


def test_discovery_audit_ties_sites_to_declarations(tmp_path: Path) -> None:
    plan = honest_plan()
    (tmp_path / "declared.py").write_text(
        "from concurrent.futures import ThreadPoolExecutor\n"
        "# fanout: judge-calls\n"
        "pool = ThreadPoolExecutor(max_workers=4)\n",
        encoding="utf-8",
    )
    assert audit_source_tree(plan, tmp_path) == ()

    (tmp_path / "sneaky.py").write_text(
        "from concurrent.futures import ThreadPoolExecutor\n"
        "pool = ThreadPoolExecutor(max_workers=64)\n"
        "other = ThreadPoolExecutor()\n"
        "# fanout: not-a-point\n"
        "third = ThreadPoolExecutor(max_workers=2)\n",
        encoding="utf-8",
    )
    findings = audit_source_tree(plan, tmp_path)
    found = {f.kind for f in findings}
    assert FindingKind.UNDECLARED_FANOUT_SITE in found
    assert FindingKind.UNBOUNDED_EXECUTOR_SITE in found
    assert len(findings) == 4  # undeclared, undeclared+unbounded, unknown marker


def test_strict_json_rejects_bool_ceiling_and_duplicate_keys() -> None:
    config = {
        "name": "x",
        "total_ceiling": True,
        "total_rationale": TOTAL_RATIONALE,
        "points": [],
    }
    with pytest.raises(BoundedFanoutError, match="integer ceiling"):
        plan_from_json(json.dumps(config))
    with pytest.raises(BoundedFanoutError, match="duplicate JSON key"):
        plan_from_json('{"name": "a", "name": "b"}')
    with pytest.raises(BoundedFanoutError, match="not valid JSON"):
        plan_from_json("{nope")


def test_recorded_example_plan_passes() -> None:
    example = (
        Path(__file__).resolve().parents[1] / "examples" / "bounded-fanout-plan.json"
    )
    plan = plan_from_json(example.read_text(encoding="utf-8"))
    report = audit_plan(plan)
    assert report.verdict is Verdict.PASS
    assert report.worst_case_inflight == 18  # 8 + 4 + 4 + 2, all global


def test_cli_exit_codes(tmp_path: Path) -> None:
    from agenteval_bench.bounded_fanout_cli import main

    example = (
        Path(__file__).resolve().parents[1] / "examples" / "bounded-fanout-plan.json"
    )
    assert main(["--plan", str(example)]) == 0

    failing = tmp_path / "failing.json"
    failing.write_text(
        json.dumps(
            {
                "name": "x",
                "total_ceiling": 24,
                "total_rationale": TOTAL_RATIONALE,
                "points": [
                    {
                        "name": "scoring",
                        "kind": "compute",
                        "ceiling": 4,
                        "rationale": COMPUTE_RATIONALE,
                        "bound_axis": "cpu",
                    }
                ],
            }
        ),
        encoding="utf-8",
    )
    assert main(["--plan", str(failing)]) == 1
    assert main(["--plan", str(tmp_path / "missing.json")]) == 2
    malformed = tmp_path / "malformed.json"
    malformed.write_text("{nope", encoding="utf-8")
    assert main(["--plan", str(malformed)]) == 2

    tree = tmp_path / "tree"
    tree.mkdir()
    (tree / "sneaky.py").write_text(
        "from concurrent.futures import ThreadPoolExecutor\n"
        "pool = ThreadPoolExecutor(max_workers=64)\n",
        encoding="utf-8",
    )
    assert main(["--plan", str(example), "--source-root", str(tree)]) == 1


@settings(max_examples=50, deadline=None)
@given(
    dispatch=st.integers(min_value=1, max_value=16),
    judge=st.integers(min_value=1, max_value=16),
    scope=st.sampled_from(list(CeilingScope)),
    extra_total=st.integers(min_value=0, max_value=64),
)
def test_worst_case_formula_and_total_gate(
    dispatch: int, judge: int, scope: CeilingScope, extra_total: int
) -> None:
    judge_workers = judge if scope is CeilingScope.GLOBAL else dispatch * judge
    worst = dispatch + judge_workers + 4  # scoring point, global 4
    plan = FanoutPlan(
        name="prop",
        points=(
            FanoutPoint(
                "case-dispatch",
                FanoutKind.CASE_DISPATCH,
                dispatch,
                DISPATCH_RATIONALE,
                BoundAxis.CPU,
            ),
            FanoutPoint(
                "judge-calls",
                FanoutKind.JUDGE_CALL,
                judge,
                JUDGE_RATIONALE,
                BoundAxis.RATE_LIMIT,
                parent="case-dispatch",
                scope=scope,
            ),
            FanoutPoint(
                "scoring",
                FanoutKind.COMPUTE,
                4,
                COMPUTE_RATIONALE,
                BoundAxis.CPU,
                parent="case-dispatch",
            ),
        ),
        total_ceiling=worst + extra_total,
        total_rationale=TOTAL_RATIONALE,
        absent=(ABSENT_ARTIFACT,),
    )
    report = audit_plan(plan)
    assert report.worst_case_inflight == worst
    assert report.verdict is Verdict.PASS
    tight = replace(plan, total_ceiling=worst - 1)
    assert FindingKind.TOTAL_EXCEEDED in kinds(tight)


def test_discovery_ties_literal_ceiling_to_declaration(tmp_path: Path) -> None:
    plan = honest_plan()
    (tmp_path / "mismatch.py").write_text(
        "from concurrent.futures import ThreadPoolExecutor\n"
        "# fanout: judge-calls\n"
        "pool = ThreadPoolExecutor(max_workers=64)\n",
        encoding="utf-8",
    )
    findings = audit_source_tree(plan, tmp_path)
    assert {f.kind for f in findings} == {FindingKind.CEILING_MISMATCH_AT_SITE}


def test_discovery_runner_exemption_and_alias_abuse(tmp_path: Path) -> None:
    plan = honest_plan()
    (tmp_path / "abuse.py").write_text(
        "from concurrent.futures import ThreadPoolExecutor as Pool\n"
        "# fanout-runner\n"
        "pool = Pool(max_workers=64)\n",
        encoding="utf-8",
    )
    findings = audit_source_tree(plan, tmp_path)
    assert {f.kind for f in findings} == {FindingKind.UNDECLARED_FANOUT_SITE}


def test_launcher_refuses_failing_plan_and_runs_passing_one(
    tmp_path: Path,
) -> None:
    import subprocess
    import sys

    root = Path(__file__).resolve().parents[1]
    example = root / "examples" / "bounded-fanout-plan.json"
    marker = tmp_path / "ran.txt"
    command = [
        sys.executable,
        "-c",
        f"open({str(marker)!r}, 'w').write('ran')",
    ]
    launcher = [sys.executable, str(root / "tools" / "bounded_launch.py")]

    bad_plan = tmp_path / "bad.json"
    bad_plan.write_text(
        json.dumps(
            {
                "name": "x",
                "total_ceiling": 24,
                "total_rationale": TOTAL_RATIONALE,
                "points": [],
            }
        ),
        encoding="utf-8",
    )
    refused = subprocess.run(
        [*launcher, "--plan", str(bad_plan), "--", *command],
        capture_output=True,
        text=True,
        check=False,
    )
    assert refused.returncode == 1
    assert not marker.exists()

    allowed = subprocess.run(
        [
            *launcher,
            "--plan",
            str(example),
            "--source-root",
            str(root / "src"),
            "--",
            *command,
        ],
        capture_output=True,
        text=True,
        check=False,
    )
    assert allowed.returncode == 0, allowed.stderr
    assert marker.read_text(encoding="utf-8") == "ran"
