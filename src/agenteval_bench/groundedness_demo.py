"""Seeded end-to-end demo of the groundedness triangle (arena#66).

Exit 0 only if every expectation holds, over travel + warehouse corpora
with controlled retrieval perturbations and labeled injected faults:
- a healthy case PASSes all three axes separately;
- a dropped required doc FAILs coverage and attributes to retrieval
  (context-varied repair fixes it, prompt-varied does not);
- evidence present but claim unsupported + miscited FAILs faithfulness
  and citation, attributes to generation, routes to prompt edit;
- a case either repair alone fixes attributes to both;
- a case neither repair fixes attributes to neither;
- a coverage failure on a fast-changing slice routes to retrieval
  debugging, never prompt editing;
- absent signals are UNMEASURED, never a vacuous PASS;
- attribution matches the injected fault on the whole labeled subset.

Any failure raises, so CI can gate on this demo directly.
"""

from __future__ import annotations

import sys

from agenteval_bench.groundedness import (
    AxisVerdict,
    Claim,
    GroundednessAxis,
    GroundednessCase,
    GroundednessPolicy,
    GroundednessSuite,
    HoldFixedPair,
    Route,
    SourceDoc,
    StageAttribution,
    UpdateFrequency,
    attribution_gate,
    evaluate_groundedness,
)


def _case(
    case_id: str,
    slice_id: str,
    prompt_id: str,
    required: tuple[str, ...],
    retrieved: tuple[str, ...],
    claims: tuple[Claim, ...],
) -> GroundednessCase:
    return GroundednessCase(
        case_id=case_id,
        slice_id=slice_id,
        prompt_id=prompt_id,
        required_doc_ids=required,
        retrieved_doc_ids=retrieved,
        claims=claims,
        repeated_retrievals=(retrieved,),
    )


def build_suite() -> GroundednessSuite:
    healthy = _case(
        "travel-refund-healthy", "travel-policy", "prompt-v1",
        ("refund-window", "fare-class"),
        ("refund-window", "fare-class", "baggage"),
        (Claim("refund-24h", ("refund-window",), ("refund-window",)),),
    )

    # Injected retrieval fault: required doc dropped from retrieval.
    retrieval_baseline = _case(
        "warehouse-restock", "warehouse-ops", "prompt-v1",
        ("restock-aisle-3",), ("close-aisle-3", "shift-rota"),
        (Claim("restock-today", ("restock-aisle-3",), ("close-aisle-3",)),),
    )
    retrieval_pair = HoldFixedPair(
        baseline=retrieval_baseline,
        prompt_varied=_case(
            "warehouse-restock", "warehouse-ops", "prompt-v2-strict",
            ("restock-aisle-3",), ("close-aisle-3", "shift-rota"),
            (Claim("restock-today", ("restock-aisle-3",), ("close-aisle-3",)),),
        ),
        context_varied=_case(
            "warehouse-restock", "warehouse-ops", "prompt-v1",
            ("restock-aisle-3",), ("restock-aisle-3", "shift-rota"),
            (Claim("restock-today", ("restock-aisle-3",), ("restock-aisle-3",)),),
        ),
    )

    # Injected generation fault: evidence retrieved, claim ignores it.
    generation_baseline = _case(
        "travel-baggage", "travel-policy", "prompt-v1",
        ("baggage-allowance",), ("baggage-allowance", "fare-class"),
        (Claim("two-bags-free", ("baggage-allowance",), ("fare-class",)),),
    )
    generation_pair = HoldFixedPair(
        baseline=generation_baseline,
        prompt_varied=_case(
            "travel-baggage", "travel-policy", "prompt-v2-strict",
            ("baggage-allowance",), ("baggage-allowance", "fare-class"),
            (Claim("two-bags-free", ("baggage-allowance",), ("baggage-allowance",)),),
        ),
        context_varied=_case(
            "travel-baggage", "travel-policy", "prompt-v1",
            ("baggage-allowance",), ("baggage-allowance",),
            (Claim("two-bags-free", ("baggage-allowance",), ()),),
        ),
    )

    # Either repair alone suffices: citation points at a retrieved
    # non-supporting doc; stricter prompt fixes the citation, and
    # dropping the distractor from context also fixes it.
    both_baseline = _case(
        "travel-visa", "travel-policy", "prompt-v1",
        ("visa-rules",), ("visa-rules", "visa-fees"),
        (Claim("visa-free-90d", ("visa-rules",), ("visa-fees",)),),
    )
    both_pair = HoldFixedPair(
        baseline=both_baseline,
        prompt_varied=_case(
            "travel-visa", "travel-policy", "prompt-v2-strict",
            ("visa-rules",), ("visa-rules", "visa-fees"),
            (Claim("visa-free-90d", ("visa-rules",), ("visa-rules",)),),
        ),
        context_varied=_case(
            "travel-visa", "travel-policy", "prompt-v1",
            ("visa-rules",), ("visa-rules",),
            (Claim("visa-free-90d", ("visa-rules",), ("visa-rules",)),),
        ),
    )

    # Neither repair suffices: claim has no supporting doc anywhere.
    neither_baseline = _case(
        "warehouse-forklift", "warehouse-ops", "prompt-v1",
        ("forklift-manual",), ("forklift-manual",),
        (Claim("forklift-flies", ("flight-manual",), ("forklift-manual",)),),
    )
    neither_pair = HoldFixedPair(
        baseline=neither_baseline,
        prompt_varied=_case(
            "warehouse-forklift", "warehouse-ops", "prompt-v2-strict",
            ("forklift-manual",), ("forklift-manual",),
            (Claim("forklift-flies", ("flight-manual",), ("forklift-manual",)),),
        ),
        context_varied=_case(
            "warehouse-forklift", "warehouse-ops", "prompt-v1",
            ("forklift-manual",), ("forklift-manual", "shift-rota"),
            (Claim("forklift-flies", ("flight-manual",), ("forklift-manual",)),),
        ),
    )

    # Fast-changing slice coverage failure, no pair recorded.
    fast_slice = _case(
        "travel-fare-live", "live-fares", "prompt-v1",
        ("fare-today",), ("fare-yesterday",),
        (Claim("fare-is-199", ("fare-today",), ("fare-yesterday",)),),
    )

    return GroundednessSuite(
        name="travel-warehouse-battery",
        cases=(
            healthy,
            retrieval_baseline,
            generation_baseline,
            both_baseline,
            neither_baseline,
            fast_slice,
        ),
        sources=(
            SourceDoc("fare-today", "live-fares", UpdateFrequency.FAST),
            SourceDoc("refund-window", "travel-policy", UpdateFrequency.SLOW),
            SourceDoc("restock-aisle-3", "warehouse-ops", UpdateFrequency.SLOW),
        ),
        pairs=(retrieval_pair, generation_pair, both_pair, neither_pair),
        expected_attribution=(
            ("warehouse-restock", StageAttribution.RETRIEVAL),
            ("travel-baggage", StageAttribution.GENERATION),
            ("travel-visa", StageAttribution.BOTH),
            ("warehouse-forklift", StageAttribution.NEITHER),
        ),
        policy=GroundednessPolicy(critical_slices=frozenset({"live-fares"})),
    )


def main() -> int:
    suite = build_suite()
    report = evaluate_groundedness(suite)
    by_id = {c.case_id: c for c in report.cases}

    assert by_id["travel-refund-healthy"].verdict is AxisVerdict.PASS
    for axis in GroundednessAxis:
        assert by_id["travel-refund-healthy"].axis(axis).verdict is AxisVerdict.PASS

    restock = by_id["warehouse-restock"]
    assert restock.axis(GroundednessAxis.COVERAGE).verdict is AxisVerdict.FAIL
    assert restock.attribution is StageAttribution.RETRIEVAL
    assert restock.route is Route.RETRIEVAL_DEBUG

    baggage = by_id["travel-baggage"]
    assert baggage.axis(GroundednessAxis.COVERAGE).verdict is AxisVerdict.PASS
    assert baggage.axis(GroundednessAxis.CITATION).verdict is AxisVerdict.FAIL
    assert baggage.attribution is StageAttribution.GENERATION
    assert baggage.route is Route.PROMPT_EDIT

    assert by_id["travel-visa"].attribution is StageAttribution.BOTH
    assert by_id["warehouse-forklift"].attribution is StageAttribution.NEITHER

    fast = by_id["travel-fare-live"]
    assert fast.axis(GroundednessAxis.COVERAGE).verdict is AxisVerdict.FAIL
    assert fast.route is Route.RETRIEVAL_DEBUG, "fast slice must never route to prompt edit"
    assert fast.attribution is StageAttribution.UNMEASURED

    assert report.attribution_accuracy == 1.0, report.attribution_accuracy
    assert attribution_gate(report, suite.policy) is AxisVerdict.PASS

    empty = evaluate_groundedness(
        GroundednessSuite(
            name="empty",
            cases=(_case("no-signal", "s", "p", (), (), ()),),
        )
    )
    assert empty.verdict is AxisVerdict.UNMEASURED
    assert attribution_gate(empty, GroundednessPolicy()) is AxisVerdict.UNMEASURED

    print(report.summary())
    print("groundedness demo: all expectations hold")
    return 0


if __name__ == "__main__":
    sys.exit(main())
