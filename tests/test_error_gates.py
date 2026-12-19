"""Tests for error-class gates and edge-case budgets (arena#75)."""

from __future__ import annotations

import json

import pytest
from hypothesis import given, settings
from hypothesis import strategies as st

from agenteval_bench.error_gates import (
    ErrorClass,
    ErrorGateError,
    Observation,
    RunRecord,
    Severity,
    SliceBudget,
    Verdict,
    case_from_json,
    evaluate_run,
)

TAXONOMY = (
    ErrorClass("wrong_routing", Severity.LOW, "recoverable misroute",
               max_rate=0.20, max_regression_delta=0.05),
    ErrorClass("unsupported_confirmation", Severity.CRITICAL,
               "confirms an action that never happened", max_rate=0.001),
)
BUDGETS = (
    SliceBudget("general", Severity.LOW, "routine", 0.25, 50),
    SliceBudget("account_actions", Severity.HIGH, "state-changing",
                0.01, 1),
)


def make_run(run_id: str, routing: int, critical: int,
             n_general: int = 100, n_account: int = 100) -> RunRecord:
    obs = [Observation(f"g{i}", "general", "a", "a")
           for i in range(n_general)]
    for i in range(routing):
        obs[i] = Observation(f"g{i}", "general", "a", "b", "wrong_routing")
    obs += [Observation(f"a{i}", "account_actions", "c", "c")
            for i in range(n_account)]
    for i in range(critical):
        obs[n_general + i] = Observation(
            f"a{i}", "account_actions", "c", "done",
            "unsupported_confirmation")
    return RunRecord(run_id, tuple(obs))


def judge(baseline: RunRecord, candidate: RunRecord,
          reviewed: list[str] | None = None,
          budgets: tuple[SliceBudget, ...] = BUDGETS):
    return evaluate_run(taxonomy=TAXONOMY, budgets=budgets,
                        baseline=baseline, candidate=candidate,
                        reviewed_example_ids=reviewed or [])


def test_average_improves_but_high_severity_regression_fails() -> None:
    pack = judge(make_run("base", 20, 0), make_run("cand", 2, 1), ["a0"])
    assert pack.candidate_accuracy > pack.baseline_accuracy  # type: ignore[operator]
    assert pack.verdict is Verdict.FAIL
    assert pack.top_high_severity_errors == ("a0",)


def test_clean_candidate_passes_with_pack() -> None:
    pack = judge(make_run("base", 20, 0), make_run("cand", 2, 0))
    assert pack.verdict is Verdict.PASS
    assert pack.confusion_matrix["a"] == {"a": 98, "b": 2}
    assert pack.to_dict()["verdict"] == "PASS"


def test_low_severity_regression_within_tolerance_passes() -> None:
    pack = judge(make_run("base", 10, 0), make_run("cand", 14, 0))
    assert pack.verdict is Verdict.PASS


def test_low_severity_breach_fails() -> None:
    pack = judge(make_run("base", 10, 0), make_run("cand", 60, 0))
    assert pack.verdict is Verdict.FAIL


def test_slice_count_budget_breach_fails_even_under_rate() -> None:
    budgets = (SliceBudget("general", Severity.LOW, "routine", 0.25, 3),
               BUDGETS[1])
    pack = judge(make_run("base", 0, 0), make_run("cand", 4, 0),
                 budgets=budgets)
    assert pack.verdict is Verdict.FAIL
    assert any("slice 'general'" in r for r in pack.reasons)


def test_unbudgeted_slice_is_unknown_not_pass() -> None:
    pack = judge(make_run("base", 0, 0), make_run("cand", 0, 0),
                 budgets=BUDGETS[:1])
    assert pack.verdict is Verdict.UNKNOWN


def test_unreviewed_high_severity_error_is_unknown() -> None:
    # One critical in 2000 keeps the rate inside the gate, isolating
    # the review requirement from the breach.
    base = make_run("base", 0, 1, n_general=1000, n_account=1000)
    cand = make_run("cand", 0, 1, n_general=1000, n_account=1000)
    assert judge(base, cand).verdict is Verdict.UNKNOWN
    assert judge(base, cand, ["a0"]).verdict is Verdict.PASS


def test_phantom_review_is_unknown() -> None:
    pack = judge(make_run("base", 0, 0), make_run("cand", 0, 0), ["nope"])
    assert pack.verdict is Verdict.UNKNOWN


def test_unknown_error_class_is_unknown_never_dropped() -> None:
    obs = [Observation(f"g{i}", "general", "a", "a") for i in range(100)]
    obs[0] = Observation("g0", "general", "a", "b", "mystery_class")
    obs.append(Observation("a0", "account_actions", "c", "c"))
    cand = RunRecord("cand", tuple(obs))
    pack = judge(make_run("base", 0, 0), cand)
    assert pack.verdict is Verdict.UNKNOWN
    assert any("mystery_class" in r for r in pack.reasons)


def test_empty_run_is_unknown() -> None:
    pack = judge(RunRecord("base", ()), make_run("cand", 0, 0))
    assert pack.verdict is Verdict.UNKNOWN


def test_lax_high_severity_gate_refused_at_construction() -> None:
    with pytest.raises(ErrorGateError):
        ErrorClass("bad", Severity.HIGH, "severe", max_rate=0.05)
    with pytest.raises(ErrorGateError):
        ErrorClass("bad", Severity.CRITICAL, "severe", max_rate=0.001,
                   max_regression_delta=0.001)
    with pytest.raises(ErrorGateError):
        SliceBudget("s", Severity.HIGH, "severe", 0.5, 10)


def test_missing_severity_definition_refused() -> None:
    with pytest.raises(ErrorGateError):
        ErrorClass("x", Severity.LOW, "  ", max_rate=0.1)
    with pytest.raises(ErrorGateError):
        SliceBudget("s", Severity.LOW, "", 0.1, 1)


def test_unclassified_or_misclassified_observation_refused() -> None:
    with pytest.raises(ErrorGateError):
        Observation("e1", "general", "a", "b")
    with pytest.raises(ErrorGateError):
        Observation("e2", "general", "a", "a", "wrong_routing")


def test_duplicate_example_id_refused() -> None:
    with pytest.raises(ErrorGateError):
        RunRecord("r", (Observation("e", "general", "a", "a"),
                        Observation("e", "general", "a", "a")))


def test_case_from_json_round_trip_and_malformed() -> None:
    case = {
        "taxonomy": [
            {"name": "wrong_routing", "severity": "low",
             "severity_definition": "recoverable", "max_rate": 0.2,
             "max_regression_delta": 0.05},
            {"name": "unsupported_confirmation", "severity": "critical",
             "severity_definition": "false confirm", "max_rate": 0.001},
        ],
        "budgets": [
            {"slice": "general", "severity": "low",
             "severity_definition": "routine", "max_error_rate": 0.25,
             "max_error_count": 50},
            {"slice": "account_actions", "severity": "high",
             "severity_definition": "state-changing",
             "max_error_rate": 0.01, "max_error_count": 1},
        ],
        "baseline": {"run_id": "b", "observations": [
            {"example_id": "g0", "slice": "general",
             "expected_label": "a", "predicted_label": "a"},
            {"example_id": "a0", "slice": "account_actions",
             "expected_label": "c", "predicted_label": "c"}]},
        "candidate": {"run_id": "c", "observations": [
            {"example_id": "g0", "slice": "general",
             "expected_label": "a", "predicted_label": "a"},
            {"example_id": "a0", "slice": "account_actions",
             "expected_label": "c", "predicted_label": "c"}]},
        "reviewed_example_ids": [],
    }
    pack = case_from_json(json.dumps(case)).run()
    assert pack.verdict is Verdict.PASS
    with pytest.raises(ErrorGateError):
        case_from_json("{not json")
    with pytest.raises(ErrorGateError):
        case_from_json(json.dumps({"taxonomy": []}))


@given(routing=st.integers(0, 40), critical=st.integers(0, 3))
@settings(max_examples=40, deadline=None)
def test_any_new_critical_error_never_passes(routing: int,
                                             critical: int) -> None:
    reviewed = [f"a{i}" for i in range(critical)]
    pack = judge(make_run("base", 20, 0),
                 make_run("cand", routing, critical), reviewed)
    if critical > 0:
        assert pack.verdict is Verdict.FAIL


def test_dropped_budgeted_slice_is_unknown_not_pass() -> None:
    base = make_run("base", 0, 0)
    cand = RunRecord("cand", tuple(
        o for o in make_run("cand", 0, 0).observations
        if o.slice_name == "general"))
    pack = judge(base, cand)
    assert pack.verdict is Verdict.UNKNOWN
    assert any("account_actions" in r for r in pack.reasons)


def test_relabelled_slice_is_unknown() -> None:
    base = make_run("base", 0, 0)
    moved = tuple(
        Observation(o.example_id, "general", o.expected_label,
                    o.predicted_label, o.error_class)
        if o.slice_name == "account_actions" else o
        for o in make_run("cand", 0, 0).observations)
    pack = judge(base, RunRecord("cand", moved))
    assert pack.verdict is Verdict.UNKNOWN


def test_missing_example_is_unknown() -> None:
    base = make_run("base", 0, 0)
    cand = RunRecord("cand", make_run("cand", 0, 0).observations[:-1])
    assert judge(base, cand).verdict is Verdict.UNKNOWN
