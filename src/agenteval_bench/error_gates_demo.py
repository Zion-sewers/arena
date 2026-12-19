"""Demo for error-class gates (arena#75): average up, gate still fails."""

from __future__ import annotations

from agenteval_bench.error_gates import (
    ErrorClass,
    Observation,
    RunRecord,
    Severity,
    SliceBudget,
    Verdict,
    evaluate_run,
    render_pack_summary,
)

TAXONOMY = (
    ErrorClass(
        name="wrong_routing",
        severity=Severity.LOW,
        severity_definition="misrouted request, recoverable by transfer",
        max_rate=0.20,
        max_regression_delta=0.05,
    ),
    ErrorClass(
        name="unsupported_confirmation",
        severity=Severity.CRITICAL,
        severity_definition="confirms an action that never happened",
        max_rate=0.001,
    ),
)
BUDGETS = (
    SliceBudget(
        slice_name="general",
        severity=Severity.LOW,
        severity_definition="routine requests",
        max_error_rate=0.25,
        max_error_count=50,
    ),
    SliceBudget(
        slice_name="account_actions",
        severity=Severity.HIGH,
        severity_definition="actions that change account state",
        max_error_rate=0.01,
        max_error_count=1,
    ),
)


def _run(run_id: str, routing_errors: int, critical: int) -> RunRecord:
    obs: list[Observation] = []
    for i in range(100):
        obs.append(
            Observation(f"g{i}", "general", "route_a", "route_a")
        )
    for i in range(routing_errors):
        obs[i] = Observation(
            f"g{i}", "general", "route_a", "route_b", "wrong_routing"
        )
    for i in range(100):
        obs.append(
            Observation(f"a{i}", "account_actions", "confirm", "confirm")
        )
    for i in range(critical):
        obs[100 + i] = Observation(
            f"a{i}",
            "account_actions",
            "confirm",
            "confirmed_done",
            "unsupported_confirmation",
        )
    return RunRecord(run_id=run_id, observations=tuple(obs))


def main() -> None:
    baseline = _run("baseline", routing_errors=20, critical=0)
    # Candidate fixes routing (average accuracy rises) but introduces
    # one unsupported confirmation: the gate must fail it anyway.
    regressed = _run("candidate-regressed", routing_errors=2, critical=1)
    pack = evaluate_run(
        taxonomy=TAXONOMY,
        budgets=BUDGETS,
        baseline=baseline,
        candidate=regressed,
        reviewed_example_ids=["a0"],
    )
    print(render_pack_summary(pack))
    assert pack.candidate_accuracy is not None
    assert pack.baseline_accuracy is not None
    assert pack.candidate_accuracy > pack.baseline_accuracy
    assert pack.verdict is Verdict.FAIL, pack.reasons

    clean = _run("candidate-clean", routing_errors=2, critical=0)
    pack = evaluate_run(
        taxonomy=TAXONOMY,
        budgets=BUDGETS,
        baseline=baseline,
        candidate=clean,
        reviewed_example_ids=[],
    )
    print(render_pack_summary(pack))
    assert pack.verdict is Verdict.PASS, pack.reasons
    assert pack.confusion_matrix["route_a"]["route_b"] == 2

    # Unbudgeted slice: unmeasured blocks like a failure.
    pack = evaluate_run(
        taxonomy=TAXONOMY,
        budgets=BUDGETS[:1],
        baseline=baseline,
        candidate=clean,
        reviewed_example_ids=[],
    )
    assert pack.verdict is Verdict.UNKNOWN, pack.reasons
    print("error-gates demo: average-up regression FAIL, clean PASS, "
          "unbudgeted UNKNOWN")


if __name__ == "__main__":
    main()
