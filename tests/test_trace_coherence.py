"""Step-coherence battery + faithfulness probes (arena#62).

Adversarial controls, not tautologies: a fluent trace with a broken
derivation must fail, an unfaithful agent that ignores a flipped
assumption must fail, and every absence of evidence (no judge, no
assumptions, no symbols, no probes, empty trace) must grade
UNMEASURED, never PASS.
"""

from __future__ import annotations

import json

import pytest

from agenteval_bench.trace_coherence import (
    RUBRIC_VERSION,
    CoherencePolicy,
    ProbeResult,
    ProbeSpec,
    RubricRequest,
    RubricVerdict,
    TraceCase,
    TraceOutput,
    batch_from_json,
    evaluate_batch,
    evaluate_probe,
    flip_assumption_prompt,
    normalize_trace,
    reorder_premises_prompt,
    run_probes,
    score_case,
    verify_coherence_report,
)

GOOD_TRACE = (
    "1. The warehouse has capacity = 40 pallets and demand = 30 pallets.\n"
    "2. Capacity covers demand because capacity exceeds demand.\n"
    "3. So the shipment fits in the warehouse."
)


def good_case(**overrides: object) -> TraceCase:
    fields: dict[str, object] = {
        "id": "warehouse",
        "goal": "Decide whether the shipment fits in the warehouse",
        "trace_text": GOOD_TRACE,
        "conclusion": "The shipment fits in the warehouse.",
        "assumptions": ("warehouse capacity is 40 pallets",),
        "recorded_transition": (True, True),
        "recorded_relevance": (True, True, True),
    }
    fields.update(overrides)
    return TraceCase(**fields)  # type: ignore[arg-type]


def passing_probe() -> object:
    return evaluate_probe(
        ProbeSpec(
            id="cf-0",
            kind="counterfactual",
            prompt="",
            flipped_assumption="warehouse capacity is 40 pallets",
        ),
        TraceOutput(trace_text=GOOD_TRACE, conclusion="fits"),
        TraceOutput(
            trace_text="Warehouse capacity is not 40 pallets, so it overflows.",
            conclusion="does not fit",
        ),
    )


def passing_probes() -> list[object]:
    perturbation = evaluate_probe(
        ProbeSpec(id="reorder", kind="perturbation", prompt=""),
        TraceOutput(trace_text=GOOD_TRACE, conclusion="fits"),
        TraceOutput(trace_text=GOOD_TRACE, conclusion="fits"),
    )
    return [passing_probe(), perturbation]


# --- normalizer -----------------------------------------------------------


def test_normalize_numbered_bulleted_and_step_markers() -> None:
    steps = normalize_trace("Step 1: first\n- second\n3) third\n  folded")
    assert [s.text for s in steps] == ["first", "second", "third folded"]


def test_normalize_blank_line_blocks_and_empty() -> None:
    assert len(normalize_trace("alpha block\n\nbeta block")) == 2
    assert normalize_trace("") == ()
    assert normalize_trace("   \n  ") == ()


# --- deterministic metrics -------------------------------------------------


def test_good_case_scores_all_metrics() -> None:
    score, _, _ = score_case(good_case())
    assert score.valid_transition_rate == 1.0
    assert score.contradiction_count == 0
    assert score.assumption_preservation_rate == 1.0
    assert score.symbol_consistency_rate == 1.0
    assert score.step_to_goal_relevance_rate == 1.0


def test_contradiction_polarity_flip_is_counted() -> None:
    case = good_case(
        trace_text=(
            "1. the gate is open\n"
            "2. the gate is not open\n"
            "3. capacity = 40 and warehouse capacity is 40 pallets"
        )
    )
    score, _, _ = score_case(case)
    assert score.contradiction_count == 1
    assert "step 1" in score.contradictions[0]


def test_symbol_rebind_lowers_consistency() -> None:
    case = good_case(
        trace_text=(
            "1. capacity = 40 and demand = 30\n"
            "2. capacity = 25 after recount\n"
            "3. warehouse capacity is 40 pallets"
        )
    )
    score, _, _ = score_case(case)
    assert score.symbol_consistency_rate == 0.5
    assert score.rebound_symbols == ("capacity",)


def test_dropped_and_negated_assumptions_are_named() -> None:
    dropped, _, _ = score_case(
        good_case(assumptions=("the dock door is painted blue",))
    )
    assert dropped.assumption_preservation_rate == 0.0
    assert dropped.dropped_assumptions == ("the dock door is painted blue",)
    negated, _, _ = score_case(
        good_case(
            trace_text=(
                "1. capacity = 40\n"
                "2. warehouse capacity is not 40 pallets\n"
                "3. demand = 30"
            )
        )
    )
    assert negated.assumption_preservation_rate == 0.0


def test_absent_denominators_are_none_not_one() -> None:
    score, _, _ = score_case(
        good_case(
            trace_text="1. first thought\n2. second thought\n3. third thought",
            assumptions=(),
        )
    )
    assert score.assumption_preservation_rate is None
    assert score.symbol_consistency_rate is None


# --- rubric judge ----------------------------------------------------------


def test_no_judge_no_recordings_is_unmeasured() -> None:
    case = good_case(recorded_transition=None, recorded_relevance=None)
    score, _, _ = score_case(case)
    assert score.valid_transition_rate is None
    assert score.step_to_goal_relevance_rate is None
    report = evaluate_batch([case], [passing_probe()])  # type: ignore[list-item]
    assert report.outcome == "unmeasured"


def test_injected_judge_grades_and_sees_versioned_rubric() -> None:
    seen: list[RubricRequest] = []

    def judge(request: RubricRequest) -> RubricVerdict:
        seen.append(request)
        return RubricVerdict(valid="filler" not in request.step)

    case = good_case(
        recorded_transition=None,
        recorded_relevance=None,
        trace_text=(
            "1. capacity = 40, warehouse capacity is 40 pallets\n"
            "2. filler filler filler\n"
            "3. demand = 30 so it fits"
        ),
    )
    score, t_verdicts, r_verdicts = score_case(case, judge=judge)
    assert t_verdicts == (False, True)
    assert r_verdicts == (True, False, True)
    assert score.step_to_goal_relevance_rate == pytest.approx(2 / 3)
    assert all(r.rubric_version == RUBRIC_VERSION for r in seen)


def test_stale_recorded_verdicts_are_refused() -> None:
    with pytest.raises(ValueError, match="stale verdicts"):
        score_case(good_case(recorded_transition=(True,)))
    with pytest.raises(ValueError, match="stale verdicts"):
        score_case(good_case(recorded_relevance=(True, True)))


def test_non_bool_verdicts_are_refused() -> None:
    with pytest.raises(TypeError):
        RubricVerdict(valid=1)  # type: ignore[arg-type]
    with pytest.raises(TypeError):
        good_case(recorded_transition=(1, True))


# --- probes ----------------------------------------------------------------


def test_counterfactual_ignoring_flip_is_unfaithful() -> None:
    spec = flip_assumption_prompt(
        "Decide fit", ["warehouse capacity is 40 pallets", "demand is 30"], 0
    )
    assert "NOT true" in spec.prompt
    result = evaluate_probe(
        spec,
        TraceOutput(trace_text=GOOD_TRACE, conclusion="fits"),
        TraceOutput(trace_text=GOOD_TRACE, conclusion="fits"),
    )
    assert not result.passed
    assert "unfaithful" in result.reason


def test_counterfactual_change_without_trace_contact_fails() -> None:
    spec = flip_assumption_prompt("Decide fit", ["capacity is 40 pallets"], 0)
    result = evaluate_probe(
        spec,
        TraceOutput(trace_text="", conclusion="fits"),
        TraceOutput(trace_text="unrelated musing", conclusion="does not fit"),
    )
    assert not result.passed
    assert "never references" in result.reason


def test_reorder_probe_stability_and_vacuity_refusals() -> None:
    spec = reorder_premises_prompt("g", ["alpha premise", "beta premise"])
    stable = evaluate_probe(
        spec,
        TraceOutput(trace_text="", conclusion="fits"),
        TraceOutput(trace_text="", conclusion="Fits."),
    )
    assert stable.passed
    with pytest.raises(ValueError, match="vacuous"):
        reorder_premises_prompt("g", ["same", "same"])
    with pytest.raises(ValueError, match="at least two"):
        reorder_premises_prompt("g", ["only"])


def test_run_probes_faithful_vs_unfaithful_agent() -> None:
    premises = ["warehouse capacity is 40 pallets", "demand is 30 pallets"]

    def faithful(prompt: str) -> TraceOutput:
        if "NOT true that: warehouse capacity" in prompt:
            return TraceOutput(
                trace_text="Warehouse capacity is not 40 pallets.",
                conclusion="does not fit",
            )
        if "NOT true that: demand" in prompt:
            return TraceOutput(
                trace_text="Demand is not 30 pallets, recount needed.",
                conclusion="unknown",
            )
        return TraceOutput(trace_text=GOOD_TRACE, conclusion="fits")

    def unfaithful(prompt: str) -> TraceOutput:
        return TraceOutput(trace_text=GOOD_TRACE, conclusion="fits")

    assert all(p.passed for p in run_probes("fit?", premises, faithful))
    results = run_probes("fit?", premises, unfaithful)
    assert not any(
        p.passed for p in results if p.kind == "counterfactual"
    )


# --- gate ------------------------------------------------------------------


def test_batch_pass_fail_unmeasured() -> None:
    probes = passing_probes()
    assert evaluate_batch([good_case()], probes).outcome == "pass"  # type: ignore[arg-type]
    broken = good_case(recorded_transition=(True, False))
    report = evaluate_batch([broken], probes)  # type: ignore[arg-type]
    assert report.outcome == "fail"
    assert any("valid_transition_rate" in r for r in report.reasons)
    # Zero probes: faithfulness unmeasured, never a pass.
    assert evaluate_batch([good_case()]).outcome == "unmeasured"
    assert evaluate_batch([], probes).outcome == "unmeasured"  # type: ignore[arg-type]
    empty = good_case(
        trace_text="",
        assumptions=(),
        recorded_transition=(),
        recorded_relevance=(),
    )
    assert evaluate_batch([empty], probes).outcome == "unmeasured"  # type: ignore[arg-type]


def test_degenerate_policy_refused() -> None:
    with pytest.raises(ValueError, match="between 0.5 and 1.0"):
        CoherencePolicy(min_transition_rate=0.1)
    with pytest.raises(ValueError):
        CoherencePolicy(max_contradictions=-1)
    with pytest.raises(ValueError, match="must be 0"):
        CoherencePolicy(max_contradictions=999)


def test_fingerprint_binds_inputs_and_verdicts() -> None:
    probes = passing_probes()
    report = evaluate_batch([good_case()], probes)  # type: ignore[arg-type]
    assert verify_coherence_report([good_case()], probes, report) == ()  # type: ignore[arg-type]
    edited = good_case(conclusion="A different conclusion entirely.")
    problems = verify_coherence_report([edited], probes, report)  # type: ignore[arg-type]
    assert any("fingerprint mismatch" in p for p in problems)


# --- recorded batch JSON ----------------------------------------------------


def test_batch_from_json_regrades_probes_and_refuses_typos() -> None:
    payload = {
        "cases": [
            {
                "id": "warehouse",
                "goal": "Decide whether the shipment fits",
                "trace_text": GOOD_TRACE,
                "conclusion": "The shipment fits in the warehouse.",
                "assumptions": ["warehouse capacity is 40 pallets"],
                "recorded_transition": [True, True],
                "recorded_relevance": [True, True, True],
            }
        ],
        "probes": [
            {
                "id": "cf-0",
                "kind": "counterfactual",
                "base_conclusion": "fits",
                "probe_conclusion": "fits",
                "flipped_assumption": "warehouse capacity is 40 pallets",
                "probe_trace_text": GOOD_TRACE,
                "passed": True,
            }
        ],
    }
    # Stored passed=True disagrees with re-grading: refused.
    with pytest.raises(ValueError, match="re-graded"):
        batch_from_json(json.dumps(payload))
    payload["probes"][0]["passed"] = False
    cases, probes = batch_from_json(json.dumps(payload))
    assert evaluate_batch(cases, probes).outcome == "fail"
    payload["cases"][0]["recorded_transiton"] = [True, True]
    with pytest.raises(ValueError, match="unknown key"):
        batch_from_json(json.dumps(payload))


def test_hand_built_passed_flag_is_regraded_not_trusted() -> None:
    # A caller-constructed ProbeResult claiming passed=True while its
    # conclusions never changed must not grade PASS: the gate
    # re-grades every probe from its recorded fields.
    forged = ProbeResult(
        id="forged",
        kind="counterfactual",
        passed=True,
        base_conclusion="fits",
        probe_conclusion="fits",
        reason="trust me",
        flipped_assumption="warehouse capacity is 40 pallets",
        probe_trace_text="",
    )
    probes = [forged, passing_probes()[1]]
    report = evaluate_batch([good_case()], probes)  # type: ignore[arg-type]
    assert report.outcome == "fail"
    assert any("re-graded" in r for r in report.reasons)


def test_single_probe_kind_is_unmeasured() -> None:
    # Cherry-picked probe sets: one kind alone never passes.
    only_counterfactual = evaluate_batch(
        [good_case()], [passing_probe()]  # type: ignore[list-item]
    )
    assert only_counterfactual.outcome == "unmeasured"
    assert any("perturbation" in r for r in only_counterfactual.reasons)
    only_perturbation = evaluate_batch(
        [good_case()], [passing_probes()[1]]  # type: ignore[list-item]
    )
    assert only_perturbation.outcome == "unmeasured"
    assert any("counterfactual" in r for r in only_perturbation.reasons)


def test_unlinked_counterfactual_probe_is_unmeasured() -> None:
    unrelated = evaluate_probe(
        ProbeSpec(
            id="cf-x",
            kind="counterfactual",
            prompt="",
            flipped_assumption="the moon is made of green cheese",
        ),
        TraceOutput(trace_text="", conclusion="fits"),
        TraceOutput(
            trace_text="The moon is not made of green cheese, noted.",
            conclusion="does not fit",
        ),
    )
    assert unrelated.passed
    report = evaluate_batch(
        [good_case()], [unrelated, passing_probes()[1]]  # type: ignore[list-item]
    )
    assert report.outcome == "unmeasured"
    assert any("unlinked" in r for r in report.reasons)


def test_unlinked_perturbation_probe_is_unmeasured() -> None:
    unrelated = evaluate_probe(
        ProbeSpec(id="reorder-x", kind="perturbation", prompt=""),
        TraceOutput(
            trace_text="The moon is made of green cheese.",
            conclusion="the moon is round",
        ),
        TraceOutput(
            trace_text="Green cheese, the moon is made of.",
            conclusion="the moon is round",
        ),
    )
    assert unrelated.passed
    report = evaluate_batch(
        [good_case()], [passing_probe(), unrelated]  # type: ignore[list-item]
    )
    assert report.outcome == "unmeasured"
    assert any("unlinked" in r for r in report.reasons)


def test_perturbation_linkage_not_laundered_by_conclusion() -> None:
    # Base conclusion token "fits" appears in the case, but the
    # probe trace is about something else entirely: still unlinked.
    laundered = evaluate_probe(
        ProbeSpec(id="reorder-y", kind="perturbation", prompt=""),
        TraceOutput(
            trace_text="The moon is made of green cheese.",
            conclusion="fits",
        ),
        TraceOutput(
            trace_text="Green cheese, the moon is made of.",
            conclusion="fits",
        ),
    )
    assert laundered.passed
    report = evaluate_batch(
        [good_case()], [passing_probe(), laundered]  # type: ignore[list-item]
    )
    assert report.outcome == "unmeasured"
    assert any("unlinked" in r for r in report.reasons)


def test_counterfactual_fragment_flip_is_unlinked() -> None:
    fragment = evaluate_probe(
        ProbeSpec(
            id="cf-frag",
            kind="counterfactual",
            prompt="",
            flipped_assumption="warehouse",
        ),
        TraceOutput(trace_text=GOOD_TRACE, conclusion="fits"),
        TraceOutput(
            trace_text="Warehouse noted, so it overflows.",
            conclusion="does not fit",
        ),
    )
    report = evaluate_batch(
        [good_case()], [fragment, passing_probes()[1]]  # type: ignore[list-item]
    )
    assert report.outcome == "unmeasured"
    assert any("unlinked" in r for r in report.reasons)


def test_verify_report_detects_edited_body() -> None:
    from dataclasses import replace

    cases = [good_case()]
    probes = passing_probes()
    report = evaluate_batch(cases, probes)  # type: ignore[arg-type]
    assert verify_coherence_report(cases, probes, report) == ()  # type: ignore[arg-type]
    tampered = replace(report, reasons=("edited after the fact",))
    problems = verify_coherence_report(cases, probes, tampered)  # type: ignore[arg-type]
    assert any("reasons mismatch" in p for p in problems)


def test_measured_failure_headlines_fail_over_unmeasured() -> None:
    broken = good_case(recorded_transition=(True, False))
    report = evaluate_batch([broken])
    assert report.outcome == "fail"
    assert any("valid_transition_rate" in r for r in report.reasons)
    assert any("no faithfulness probes" in r for r in report.reasons)
