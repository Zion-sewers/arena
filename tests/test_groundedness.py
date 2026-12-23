"""Groundedness triangle tests (arena#66).

Adversarial intent: a collapsed score must be structurally absent,
absent signals must never PASS, hold-fixed pairs that change both
factors must be refused, and a fast-changing slice coverage failure
must never route to prompt editing.
"""

from __future__ import annotations

import dataclasses
import json

import pytest

from agenteval_bench.groundedness import (
    AxisVerdict,
    Claim,
    GroundednessAxis,
    GroundednessCase,
    GroundednessPolicy,
    GroundednessReport,
    GroundednessSuite,
    HoldFixedPair,
    Route,
    SourceDoc,
    StageAttribution,
    UpdateFrequency,
    evaluate_groundedness,
    groundedness_suite_from_json,
    route_failure,
)
from agenteval_bench.groundedness_demo import build_suite


def case(**overrides: object) -> GroundednessCase:
    base: dict[str, object] = {
        "case_id": "c1",
        "slice_id": "s1",
        "prompt_id": "p1",
        "required_doc_ids": ("doc-a",),
        "retrieved_doc_ids": ("doc-a",),
        "claims": (Claim("claim-1", ("doc-a",), ("doc-a",)),),
        "repeated_retrievals": (("doc-a",),),
    }
    base.update(overrides)
    return GroundednessCase(**base)  # type: ignore[arg-type]


def suite(*cases: GroundednessCase, **overrides: object) -> GroundednessSuite:
    return GroundednessSuite(name="t", cases=cases, **overrides)  # type: ignore[arg-type]


def test_healthy_case_passes_each_axis_separately() -> None:
    report = evaluate_groundedness(suite(case()))
    assert report.verdict is AxisVerdict.PASS
    for axis in GroundednessAxis:
        assert report.axis_verdict(axis) is AxisVerdict.PASS
        assert report.cases[0].axis(axis).value == 1.0


def test_no_collapsed_groundedness_score_field_exists() -> None:
    field_names = {f.name for f in dataclasses.fields(GroundednessReport)}
    assert not any("score" in name or "aggregate" in name for name in field_names)
    payload = evaluate_groundedness(suite(case())).to_dict()
    assert "score" not in json.dumps(payload)
    assert set(payload["axis_verdicts"]) == {"coverage", "faithfulness", "citation"}  # type: ignore[arg-type]


def test_axes_fail_independently() -> None:
    # Coverage fails, faithfulness/citation still graded on what arrived.
    report = evaluate_groundedness(
        suite(case(required_doc_ids=("doc-a", "doc-b")))
    )
    result = report.cases[0]
    assert result.axis(GroundednessAxis.COVERAGE).verdict is AxisVerdict.FAIL
    assert result.axis(GroundednessAxis.COVERAGE).value == 0.5
    assert result.axis(GroundednessAxis.FAITHFULNESS).verdict is AxisVerdict.PASS
    assert result.axis(GroundednessAxis.CITATION).verdict is AxisVerdict.PASS
    assert result.missing_required == ("doc-b",)


def test_true_but_unretrieved_support_is_unfaithful() -> None:
    # Claim supported by a doc that exists but was not retrieved:
    # memory-true is still an evidence-gate failure.
    report = evaluate_groundedness(
        suite(case(claims=(Claim("claim-1", ("doc-z",), ("doc-a",)),)))
    )
    result = report.cases[0]
    assert result.axis(GroundednessAxis.FAITHFULNESS).verdict is AxisVerdict.FAIL
    assert result.unsupported_claims == ("claim-1",)


@pytest.mark.parametrize(
    ("cited", "reason"),
    [
        ((), "uncited"),
        (("doc-z",), "cites-unretrieved"),
        (("doc-b",), "cites-non-supporting"),
    ],
)
def test_citation_failure_reasons_named(
    cited: tuple[str, ...], reason: str
) -> None:
    report = evaluate_groundedness(
        suite(
            case(
                retrieved_doc_ids=("doc-a", "doc-b"),
                claims=(Claim("claim-1", ("doc-a",), cited),),
            )
        )
    )
    result = report.cases[0]
    assert result.axis(GroundednessAxis.CITATION).verdict is AxisVerdict.FAIL
    assert result.citation_failures == (("claim-1", reason),)


def test_absent_signals_are_unmeasured_never_pass() -> None:
    report = evaluate_groundedness(
        suite(case(required_doc_ids=(), retrieved_doc_ids=(), claims=(), repeated_retrievals=()))
    )
    assert report.verdict is AxisVerdict.UNMEASURED
    for axis in GroundednessAxis:
        assert report.cases[0].axis(axis).verdict is AxisVerdict.UNMEASURED
        assert report.cases[0].axis(axis).value is None
    assert report.cases[0].rank_instability is None
    assert report.attribution_gate_verdict is AxisVerdict.UNMEASURED


def test_critical_slice_tolerates_no_missing_coverage() -> None:
    relaxed = GroundednessPolicy(min_coverage=0.5)
    strict = GroundednessPolicy(
        min_coverage=0.5, critical_slices=frozenset({"s1"})
    )
    partial = case(required_doc_ids=("doc-a", "doc-b"))
    assert (
        evaluate_groundedness(suite(partial, policy=relaxed))
        .cases[0].axis(GroundednessAxis.COVERAGE).verdict
        is AxisVerdict.PASS
    )
    assert (
        evaluate_groundedness(suite(partial, policy=strict))
        .cases[0].axis(GroundednessAxis.COVERAGE).verdict
        is AxisVerdict.FAIL
    )


def test_rank_instability_measured_and_gated() -> None:
    unstable = case(
        retrieved_doc_ids=("doc-a", "doc-b"),
        repeated_retrievals=(("doc-a", "doc-c"),),
    )
    result = evaluate_groundedness(suite(unstable)).cases[0]
    assert result.rank_instability == pytest.approx(1.0 - 1.0 / 3.0)
    assert result.axis(GroundednessAxis.COVERAGE).verdict is AxisVerdict.FAIL
    tolerant = GroundednessPolicy(max_rank_instability=0.9)
    assert (
        evaluate_groundedness(suite(unstable, policy=tolerant))
        .cases[0].axis(GroundednessAxis.COVERAGE).verdict
        is AxisVerdict.PASS
    )


def _pair(**overrides: GroundednessCase) -> HoldFixedPair:
    baseline = case(
        retrieved_doc_ids=("doc-b",),
        claims=(Claim("claim-1", ("doc-a",), ("doc-b",)),),
    )
    parts: dict[str, GroundednessCase] = {
        "baseline": baseline,
        "prompt_varied": case(
            prompt_id="p2",
            retrieved_doc_ids=("doc-b",),
            claims=(Claim("claim-1", ("doc-a",), ("doc-b",)),),
        ),
        "context_varied": case(
            retrieved_doc_ids=("doc-a",),
            claims=(Claim("claim-1", ("doc-a",), ("doc-a",)),),
        ),
    }
    parts.update(overrides)
    return HoldFixedPair(**parts)


def test_attribution_retrieval_when_only_context_repair_works() -> None:
    baseline = _pair().baseline
    report = evaluate_groundedness(suite(baseline, pairs=(_pair(),)))
    assert report.cases[0].attribution is StageAttribution.RETRIEVAL
    assert report.cases[0].route is Route.RETRIEVAL_DEBUG


def test_hold_fixed_contract_enforced() -> None:
    with pytest.raises(ValueError, match="hold retrieved context fixed"):
        _pair(prompt_varied=case(prompt_id="p2", retrieved_doc_ids=("doc-a",)))
    with pytest.raises(ValueError, match="actually vary the prompt"):
        _pair(prompt_varied=case(retrieved_doc_ids=("doc-b",)))
    with pytest.raises(ValueError, match="hold the prompt fixed"):
        _pair(context_varied=case(prompt_id="p2", retrieved_doc_ids=("doc-a",)))
    with pytest.raises(ValueError, match="actually vary retrieved context"):
        _pair(context_varied=case(retrieved_doc_ids=("doc-b",)))
    with pytest.raises(ValueError, match="required_doc_ids fixed"):
        _pair(
            context_varied=case(
                required_doc_ids=("doc-a", "doc-b"),
                retrieved_doc_ids=("doc-a", "doc-b"),
            )
        )


def test_fast_slice_coverage_failure_never_routes_to_prompt() -> None:
    for attribution in StageAttribution:
        route = route_failure(
            attribution, coverage_failed=True, fast_changing_slice=True
        )
        assert route is Route.RETRIEVAL_DEBUG
    report = evaluate_groundedness(
        suite(
            case(slice_id="live", retrieved_doc_ids=("doc-b",)),
            sources=(SourceDoc("doc-a", "live", UpdateFrequency.FAST),),
        )
    )
    assert report.cases[0].route is Route.RETRIEVAL_DEBUG
    assert report.cases[0].attribution is StageAttribution.UNMEASURED


def test_coverage_regression_on_fast_slice_routes_to_retrieval() -> None:
    current = case(slice_id="live", retrieved_doc_ids=("doc-b",))
    baseline = case(slice_id="live", retrieved_doc_ids=("doc-a",))
    report = evaluate_groundedness(
        suite(
            current,
            sources=(SourceDoc("doc-a", "live", UpdateFrequency.FAST),),
            baseline_cases=(baseline,),
        )
    )
    slice_result = report.slices[0]
    assert slice_result.coverage_regression is True
    assert slice_result.route is Route.RETRIEVAL_DEBUG
    assert slice_result.baseline_mean_coverage == 1.0
    assert slice_result.mean_coverage == 0.0


def test_labeled_battery_attribution_matches_injected_faults() -> None:
    demo_suite = build_suite()
    report = evaluate_groundedness(demo_suite)
    assert report.labeled_cases == 4
    assert report.attribution_accuracy == 1.0
    assert report.attribution_gate_verdict is AxisVerdict.PASS


def test_wrong_label_fails_attribution_gate() -> None:
    baseline = _pair().baseline
    report = evaluate_groundedness(
        suite(
            baseline,
            pairs=(_pair(),),
            expected_attribution=(("c1", StageAttribution.GENERATION),),
        )
    )
    assert report.attribution_accuracy == 0.0
    assert report.attribution_gate_verdict is AxisVerdict.FAIL


def test_json_round_trip_and_strictness() -> None:
    text = json.dumps(
        {
            "name": "recorded",
            "cases": [
                {
                    "case_id": "c1",
                    "slice_id": "s1",
                    "prompt_id": "p1",
                    "required_doc_ids": ["doc-a"],
                    "retrieved_doc_ids": ["doc-a"],
                    "repeated_retrievals": [["doc-a"]],
                    "claims": [
                        {
                            "claim_id": "claim-1",
                            "supporting_doc_ids": ["doc-a"],
                            "cited_doc_ids": ["doc-a"],
                        }
                    ],
                }
            ],
        }
    )
    loaded = groundedness_suite_from_json(text)
    assert evaluate_groundedness(loaded).verdict is AxisVerdict.PASS

    with pytest.raises(ValueError, match="unknown key"):
        groundedness_suite_from_json('{"name": "x", "cases": [], "score": 1}')
    with pytest.raises(ValueError, match="unknown key"):
        groundedness_suite_from_json(
            '{"name": "x", "cases": [{"case_id": "c", "slice_id": "s",'
            ' "prompt_id": "p", "verdict": "PASS"}]}'
        )
    with pytest.raises(TypeError):
        groundedness_suite_from_json(
            '{"name": "x", "cases": [], "policy": {"min_coverage": true}}'
        )
    with pytest.raises(ValueError, match="update_frequency"):
        groundedness_suite_from_json(
            '{"name": "x", "cases": [], "sources": [{"doc_id": "d",'
            ' "slice_id": "s", "update_frequency": "hourly"}]}'
        )


def test_boundary_validation() -> None:
    with pytest.raises(ValueError, match="duplicates"):
        case(retrieved_doc_ids=("doc-a", "doc-a"))
    with pytest.raises(TypeError):
        case(retrieved_doc_ids=["doc-a"])  # type: ignore[arg-type]
    with pytest.raises(ValueError, match=r"\[0, 1\]"):
        GroundednessPolicy(min_coverage=1.5)
    with pytest.raises(ValueError, match="unknown case"):
        suite(case(), expected_attribution=(("nope", StageAttribution.BOTH),))
    with pytest.raises(TypeError):
        evaluate_groundedness({"name": "x"})  # type: ignore[arg-type]


def test_relabeling_ground_truth_cannot_manufacture_attribution() -> None:
    with pytest.raises(ValueError, match="supporting_doc_ids fixed"):
        _pair(
            prompt_varied=case(
                prompt_id="p2",
                retrieved_doc_ids=("doc-b",),
                claims=(Claim("claim-1", ("doc-b",), ("doc-b",)),),
            )
        )
    with pytest.raises(ValueError, match="supporting_doc_ids fixed"):
        _pair(
            prompt_varied=case(
                prompt_id="p2", retrieved_doc_ids=("doc-b",), claims=()
            )
        )
    with pytest.raises(ValueError, match="repeated_retrievals fixed"):
        _pair(
            prompt_varied=case(
                prompt_id="p2",
                retrieved_doc_ids=("doc-b",),
                claims=(Claim("claim-1", ("doc-a",), ("doc-b",)),),
                repeated_retrievals=(("doc-b",),),
            )
        )


def test_pair_baseline_must_equal_suite_case() -> None:
    pair = _pair()
    with pytest.raises(ValueError, match="must equal the suite case"):
        suite(case(), pairs=(pair,))


def test_no_repeated_runs_is_unmeasured_coverage() -> None:
    report = evaluate_groundedness(suite(case(repeated_retrievals=())))
    result = report.cases[0]
    assert result.axis(GroundednessAxis.COVERAGE).verdict is AxisVerdict.UNMEASURED
    assert report.verdict is AxisVerdict.UNMEASURED


def test_wrong_attribution_label_fails_report_verdict() -> None:
    baseline = _pair().baseline
    report = evaluate_groundedness(
        suite(
            baseline,
            pairs=(_pair(),),
            expected_attribution=(("c1", StageAttribution.GENERATION),),
        )
    )
    assert report.attribution_accuracy == 0.0
    assert report.verdict is AxisVerdict.FAIL


def test_attribution_credit_requires_failing_paired_case() -> None:
    with pytest.raises(ValueError, match="non-failing"):
        evaluate_groundedness(
            suite(case(), expected_attribution=(("c1", StageAttribution.NEITHER),))
        )
    failing_unpaired = case(retrieved_doc_ids=("doc-b",), repeated_retrievals=(("doc-b",),))
    with pytest.raises(ValueError, match="unpaired"):
        evaluate_groundedness(
            suite(
                failing_unpaired,
                expected_attribution=(("c1", StageAttribution.RETRIEVAL),),
            )
        )
    with pytest.raises(ValueError, match="never 'unmeasured'"):
        evaluate_groundedness(
            suite(
                _pair().baseline,
                pairs=(_pair(),),
                expected_attribution=(("c1", StageAttribution.UNMEASURED),),
            )
        )


def test_repair_that_breaks_another_axis_is_not_a_repair() -> None:
    baseline = case(
        required_doc_ids=("doc-a", "doc-b"),
        retrieved_doc_ids=("doc-a", "doc-b", "doc-c"),
        repeated_retrievals=(("doc-a", "doc-b", "doc-c"),),
        claims=(Claim("claim-1", ("doc-a",), ("doc-c",)),),
    )
    pair = HoldFixedPair(
        baseline=baseline,
        prompt_varied=case(
            prompt_id="p2",
            required_doc_ids=("doc-a", "doc-b"),
            retrieved_doc_ids=("doc-a", "doc-b", "doc-c"),
            repeated_retrievals=(("doc-a", "doc-b", "doc-c"),),
            claims=(Claim("claim-1", ("doc-a",), ("doc-c",)),),
        ),
        context_varied=case(
            required_doc_ids=("doc-a", "doc-b"),
            retrieved_doc_ids=("doc-a",),
            repeated_retrievals=(("doc-a",),),
            claims=(Claim("claim-1", ("doc-a",), ("doc-a",)),),
        ),
    )
    report = evaluate_groundedness(suite(baseline, pairs=(pair,)))
    assert report.cases[0].attribution is StageAttribution.NEITHER


def test_reversed_ranking_is_unstable() -> None:
    report = evaluate_groundedness(
        suite(
            case(
                retrieved_doc_ids=("doc-a", "doc-b"),
                repeated_retrievals=(("doc-b", "doc-a"),),
            )
        )
    )
    assert report.cases[0].rank_instability == 1.0
    assert report.cases[0].axis(GroundednessAxis.COVERAGE).verdict is AxisVerdict.FAIL


def test_unknown_freshness_regression_never_passes() -> None:
    policy = GroundednessPolicy(min_coverage=0.5)
    current = case(
        required_doc_ids=("doc-a", "doc-b"),
        retrieved_doc_ids=("doc-a",),
        repeated_retrievals=(("doc-a",),),
    )
    baseline = case(
        required_doc_ids=("doc-a", "doc-b"),
        retrieved_doc_ids=("doc-a", "doc-b"),
        repeated_retrievals=(("doc-a", "doc-b"),),
    )
    report = evaluate_groundedness(
        suite(current, baseline_cases=(baseline,), policy=policy)
    )
    assert report.slices[0].coverage_regression is True
    assert report.verdict is AxisVerdict.UNMEASURED


def test_baseline_join_validated_and_matched() -> None:
    with pytest.raises(ValueError, match="unknown case"):
        suite(case(), baseline_cases=(case(case_id="nope"),))
    with pytest.raises(ValueError, match="slice_id must match"):
        suite(case(), baseline_cases=(case(slice_id="other"),))
    with pytest.raises(ValueError, match="conflicting update_frequency"):
        suite(
            case(),
            sources=(
                SourceDoc("doc-a", "s1", UpdateFrequency.FAST),
                SourceDoc("doc-b", "s1", UpdateFrequency.SLOW),
            ),
        )
    # Adding a new hard case must not fabricate a regression.
    current = case()
    hard_new = case(
        case_id="c2",
        retrieved_doc_ids=("doc-b",),
        repeated_retrievals=(("doc-b",),),
    )
    report = evaluate_groundedness(
        suite(
            current,
            hard_new,
            sources=(SourceDoc("doc-a", "s1", UpdateFrequency.FAST),),
            baseline_cases=(case(),),
        )
    )
    assert report.slices[0].coverage_regression is False


def test_fast_regression_fails_verdict_and_prints_slice() -> None:
    policy = GroundednessPolicy(min_coverage=0.5)
    current = case(
        required_doc_ids=("doc-a", "doc-b"),
        retrieved_doc_ids=("doc-a",),
        repeated_retrievals=(("doc-a",),),
    )
    baseline = case(
        required_doc_ids=("doc-a", "doc-b"),
        retrieved_doc_ids=("doc-a", "doc-b"),
        repeated_retrievals=(("doc-a", "doc-b"),),
    )
    report = evaluate_groundedness(
        suite(
            current,
            sources=(SourceDoc("doc-a", "s1", UpdateFrequency.FAST),),
            baseline_cases=(baseline,),
            policy=policy,
        )
    )
    assert report.slices[0].coverage_regression is True
    assert report.verdict is AxisVerdict.FAIL
    assert "slice s1" in report.summary()
    assert "route=retrieval-debug" in report.summary()
