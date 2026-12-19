"""Groundedness triangle tests (arena#66).

Adversarial intent: each axis must fail on its own when its stage
fails, no aggregate score may exist, attribution must match the
injected fault, and a stale fast-changing slice must never route
to prompt editing.
"""

from __future__ import annotations

import dataclasses
import json
import math

import pytest

from agenteval_bench.groundedness import (
    Attribution,
    Axis,
    AxisExpectations,
    AxisVerdict,
    Claim,
    CollapsedScoreError,
    FixRoute,
    GroundednessCase,
    GroundednessPolicy,
    RetrievedDoc,
    SourceDoc,
    UpdateFrequency,
    attribute_failure,
    cases_from_json,
    collapse_axes,
    evaluate_case,
    route_fix,
    route_recorded_case,
    run_battery,
    sources_from_json,
)


def retrieved(*doc_ids: str) -> tuple[RetrievedDoc, ...]:
    return tuple(
        RetrievedDoc(doc_id=d, rank=i + 1) for i, d in enumerate(doc_ids)
    )


def claim(cid: str, supporting: tuple[str, ...], cited: tuple[str, ...]) -> Claim:
    return Claim(claim_id=cid, supporting_doc_ids=supporting, cited_doc_ids=cited)


def base_case(**overrides: object) -> GroundednessCase:
    fields: dict[str, object] = {
        "case_id": "c1",
        "slice_name": "travel",
        "required_doc_ids": ("a", "b"),
        "retrieved": retrieved("a", "b"),
        "claims": (claim("k1", ("a",), ("a",)), claim("k2", ("b",), ("b",))),
    }
    fields.update(overrides)
    return GroundednessCase(**fields)  # type: ignore[arg-type]


class TestAxesSeparate:
    def test_all_pass(self) -> None:
        report = evaluate_case(base_case())
        assert report.all_axes_pass
        assert report.coverage.rate == 1.0

    def test_coverage_fails_alone_when_required_missing(self) -> None:
        # Claims only use retrieved evidence: faithful and correctly
        # cited, but coverage still fails. One score would hide it.
        case = base_case(
            retrieved=retrieved("a"),
            claims=(claim("k1", ("a",), ("a",)),),
        )
        report = evaluate_case(case)
        assert report.coverage.verdict is AxisVerdict.FAIL
        assert report.coverage.misses == ("b",)
        assert report.faithfulness.verdict is AxisVerdict.PASS
        assert report.citation_correctness.verdict is AxisVerdict.PASS
        assert not report.all_axes_pass

    def test_faithfulness_requires_retrieved_support_not_corpus(self) -> None:
        # Supporting doc exists in the corpus (declared) but was not
        # retrieved: the claim is not grounded in shown evidence.
        case = base_case(
            required_doc_ids=("a",),
            retrieved=retrieved("a"),
            claims=(claim("k1", ("elsewhere",), ("elsewhere",)),),
        )
        report = evaluate_case(case)
        assert report.coverage.verdict is AxisVerdict.PASS
        assert report.faithfulness.verdict is AxisVerdict.FAIL
        assert report.faithfulness.misses == ("k1",)

    def test_citation_fails_alone_when_wrong_doc_cited(self) -> None:
        # Claim supported by retrieved a, but cites b: faithful,
        # citation-incorrect. The axes must not merge.
        case = base_case(claims=(claim("k1", ("a",), ("b",)),))
        report = evaluate_case(case)
        assert report.faithfulness.verdict is AxisVerdict.PASS
        assert report.citation_correctness.verdict is AxisVerdict.FAIL

    def test_uncited_claim_is_citation_incorrect_never_vacuous(self) -> None:
        case = base_case(claims=(claim("k1", ("a",), ()),))
        report = evaluate_case(case)
        assert report.citation_correctness.verdict is AxisVerdict.FAIL
        assert report.citation_correctness.rate == 0.0

    def test_one_bad_citation_among_good_fails_claim(self) -> None:
        case = base_case(claims=(claim("k1", ("a",), ("a", "b")),))
        assert evaluate_case(case).citation_correctness.verdict is AxisVerdict.FAIL

    def test_empty_ground_truth_is_unmeasured_never_pass(self) -> None:
        case = base_case(required_doc_ids=(), claims=())
        report = evaluate_case(case)
        assert report.coverage.verdict is AxisVerdict.UNMEASURED
        assert report.faithfulness.verdict is AxisVerdict.UNMEASURED
        assert report.citation_correctness.verdict is AxisVerdict.UNMEASURED
        assert report.coverage.rate is None
        assert not report.all_axes_pass

    def test_no_aggregate_field_and_collapse_refused(self) -> None:
        report = evaluate_case(base_case())
        field_names = {f.name for f in dataclasses.fields(report)}
        assert not (field_names & {"score", "overall", "groundedness", "aggregate"})
        with pytest.raises(CollapsedScoreError):
            collapse_axes(report)
        assert "score" not in json.dumps(report.to_dict())

    def test_per_axis_expected_verdicts_checked(self) -> None:
        case = base_case(
            retrieved=retrieved("a"),
            claims=(claim("k1", ("a",), ("a",)),),
            expected=AxisExpectations(
                coverage=AxisVerdict.FAIL,
                faithfulness=AxisVerdict.PASS,
                citation_correctness=AxisVerdict.PASS,
            ),
        )
        assert evaluate_case(case).expected_mismatches == ()
        wrong = base_case(
            expected=AxisExpectations(
                coverage=AxisVerdict.FAIL,
                faithfulness=AxisVerdict.PASS,
                citation_correctness=AxisVerdict.PASS,
            )
        )
        assert evaluate_case(wrong).expected_mismatches == (Axis.COVERAGE,)

    def test_thresholds_gate_per_axis(self) -> None:
        case = base_case(retrieved=retrieved("a"))
        policy = GroundednessPolicy(coverage_threshold=0.5)
        report = evaluate_case(case, policy)
        assert report.coverage.rate == 0.5
        assert report.coverage.verdict is AxisVerdict.PASS
        # Faithfulness still gates at 1.0 on the same case.
        assert report.faithfulness.verdict is AxisVerdict.FAIL

    def test_invalid_policy_and_case_shapes_refused(self) -> None:
        with pytest.raises(ValueError):
            GroundednessPolicy(coverage_threshold=0.0)
        with pytest.raises(ValueError):
            GroundednessPolicy(coverage_threshold=1.5)
        with pytest.raises(ValueError):
            base_case(required_doc_ids=("a", "a"))
        with pytest.raises(ValueError):
            RetrievedDoc(doc_id="a", rank=0)
        with pytest.raises(ValueError):
            base_case(
                retrieved=(
                    RetrievedDoc(doc_id="a", rank=1),
                    RetrievedDoc(doc_id="b", rank=1),
                )
            )


def gen_fixed(claims: tuple[Claim, ...]):  # type: ignore[no-untyped-def]
    def generate(prompt: str, retrieved_ids: tuple[str, ...]) -> tuple[Claim, ...]:
        return claims

    return generate


class TestAttribution:
    def test_retrieval_fault(self) -> None:
        case = base_case(retrieved=retrieved("a"), claims=())
        report = attribute_failure(
            case,
            gen_fixed((claim("k1", ("a",), ("a",)), claim("k2", ("b",), ("b",)))),
            baseline_prompt="p1",
            variant_prompt="p2",
        )
        assert report.attribution is Attribution.RETRIEVAL
        assert report.prompt_varied.coverage.verdict is AxisVerdict.FAIL
        assert report.retrieval_varied.all_axes_pass

    def test_generation_fault(self) -> None:
        case = base_case(claims=())

        def generate(prompt: str, ids: tuple[str, ...]) -> tuple[Claim, ...]:
            if prompt == "p2":
                return (claim("k1", ("a",), ("a",)),)
            return (claim("k1", ("a",), ("a",)), claim("bad", ("ghost",), ("ghost",)))

        report = attribute_failure(
            case, generate, baseline_prompt="p1", variant_prompt="p2"
        )
        assert report.attribution is Attribution.GENERATION
        assert report.retrieval_varied.faithfulness.verdict is AxisVerdict.FAIL

    def test_joint_fault_is_both(self) -> None:
        case = base_case(retrieved=retrieved("a"), claims=())

        def generate(prompt: str, ids: tuple[str, ...]) -> tuple[Claim, ...]:
            claims = [claim("k1", ("a",), ("a",)), claim("k2", ("b",), ("b",))]
            if prompt != "p2":
                claims.append(claim("bad", ("ghost",), ("ghost",)))
            return tuple(claims)

        report = attribute_failure(
            case, generate, baseline_prompt="p1", variant_prompt="p2"
        )
        assert report.attribution is Attribution.BOTH

    def test_oracle_only_adds_required_docs(self) -> None:
        # Oracle retrieval grounds required docs only; a claim
        # supported by a non-required doc stays ungrounded under
        # retrieval variation, so generation owns that failure.
        case = base_case(
            required_doc_ids=("a",), retrieved=retrieved("a"), claims=()
        )

        def generate(prompt: str, ids: tuple[str, ...]) -> tuple[Claim, ...]:
            if prompt == "p2":
                return (claim("k1", ("a",), ("a",)),)
            return (claim("k1", ("a",), ("a",)), claim("k2", ("b",), ("b",)))

        report = attribute_failure(
            case, generate, baseline_prompt="p1", variant_prompt="p2"
        )
        assert report.attribution is Attribution.GENERATION
        assert report.retrieval_varied.faithfulness.verdict is AxisVerdict.FAIL

    def test_ungroundable_is_neither_and_passing_is_neither(self) -> None:
        case = base_case(claims=())
        report = attribute_failure(
            case,
            gen_fixed((claim("bad", ("ghost",), ("ghost",)),)),
            baseline_prompt="p1",
            variant_prompt="p2",
        )
        assert report.attribution is Attribution.NEITHER
        passing = attribute_failure(
            case,
            gen_fixed((claim("k1", ("a",), ("a",)), claim("k2", ("b",), ("b",)))),
            baseline_prompt="p1",
            variant_prompt="p2",
        )
        assert passing.attribution is Attribution.NEITHER
        assert passing.baseline.all_axes_pass

    def test_same_prompt_refused(self) -> None:
        with pytest.raises(ValueError):
            attribute_failure(
                base_case(claims=()),
                gen_fixed(()),
                baseline_prompt="p1",
                variant_prompt="p1",
            )

    def test_hold_fixed_cells_actually_hold_one_side_fixed(self) -> None:
        seen: list[tuple[str, tuple[str, ...]]] = []

        def generate(prompt: str, ids: tuple[str, ...]) -> tuple[Claim, ...]:
            seen.append((prompt, ids))
            return (claim("k1", ("a",), ("a",)), claim("k2", ("b",), ("b",)))

        case = base_case(retrieved=retrieved("a", "distractor"), claims=())
        attribute_failure(case, generate, baseline_prompt="p1", variant_prompt="p2")
        # baseline, prompt-varied (same retrieval), retrieval-varied
        # (same prompt, oracle first, distractor kept), both-varied.
        assert seen == [
            ("p1", ("a", "distractor")),
            ("p2", ("a", "distractor")),
            ("p1", ("a", "b", "distractor")),
            ("p2", ("a", "b", "distractor")),
        ]

    def test_battery_mismatch_and_unlabeled_named(self) -> None:
        case = base_case(retrieved=retrieved("a"), claims=())
        report = attribute_failure(
            case,
            gen_fixed((claim("k1", ("a",), ("a",)), claim("k2", ("b",), ("b",)))),
            baseline_prompt="p1",
            variant_prompt="p2",
        )
        ok = run_battery({"c1": Attribution.RETRIEVAL}, (report,))
        assert ok.matches_injected_faults
        wrong = run_battery({"c1": Attribution.GENERATION}, (report,))
        assert wrong.mismatches == ("c1",)
        unlabeled = run_battery({}, (report,))
        assert unlabeled.mismatches == ("c1",)
        missing = run_battery({"ghost-case": Attribution.BOTH}, ())
        assert missing.mismatches == ("ghost-case",)


class TestFreshnessRouting:
    def stale_fast_sources(self) -> dict[str, SourceDoc]:
        return {
            "a": SourceDoc("a", "travel", UpdateFrequency.FAST, 5.0),
            "b": SourceDoc("b", "travel", UpdateFrequency.SLOW, 5.0),
        }

    def test_stale_fast_coverage_failure_forbids_prompt_edit(self) -> None:
        case = base_case(retrieved=retrieved("b"))
        decision = route_fix(
            case,
            evaluate_case(case),
            Attribution.GENERATION,  # even mislabeled generation
            sources=self.stale_fast_sources(),
        )
        assert decision.route is FixRoute.RETRIEVAL_DEBUG
        assert decision.prompt_edit_allowed is False

    def test_coverage_regression_on_stale_fast_slice_routes_retrieval(self) -> None:
        # Coverage passes a lenient threshold but regressed from
        # the recorded baseline: still retrieval, never prompt.
        case = base_case(retrieved=retrieved("b"))
        report = evaluate_case(case, GroundednessPolicy(coverage_threshold=0.5))
        assert report.coverage.verdict is AxisVerdict.PASS
        decision = route_fix(
            case,
            report,
            Attribution.GENERATION,
            sources=self.stale_fast_sources(),
            baseline_coverage_rate=1.0,
        )
        assert decision.route is FixRoute.RETRIEVAL_DEBUG
        assert decision.prompt_edit_allowed is False

    def test_fresh_fast_slice_does_not_override_generation(self) -> None:
        case = base_case()
        sources = {"a": SourceDoc("a", "travel", UpdateFrequency.FAST, 0.5)}
        decision = route_fix(
            case, evaluate_case(case), Attribution.GENERATION, sources=sources
        )
        assert decision.route is FixRoute.PROMPT_EDIT
        assert decision.prompt_edit_allowed is True

    def test_stale_slow_slice_does_not_trigger_fast_rule(self) -> None:
        case = base_case(retrieved=retrieved("b"))
        sources = {"a": SourceDoc("a", "travel", UpdateFrequency.SLOW, 5.0)}
        assert not sources["a"].is_stale
        decision = route_fix(
            case, evaluate_case(case), Attribution.GENERATION, sources=sources
        )
        assert decision.route is FixRoute.PROMPT_EDIT

    def test_attribution_routes(self) -> None:
        case = base_case()
        report = evaluate_case(case)
        assert route_fix(case, report, Attribution.RETRIEVAL).route is (
            FixRoute.RETRIEVAL_DEBUG
        )
        assert route_fix(case, report, Attribution.BOTH).route is FixRoute.BOTH_STAGES
        neither = route_fix(case, report, Attribution.NEITHER)
        assert neither.route is FixRoute.ESCALATE
        assert neither.prompt_edit_allowed is False

    def test_stale_required_source_attributes_retrieval(self) -> None:
        case = base_case(retrieved=retrieved("b"), claims=())
        report = attribute_failure(
            case,
            gen_fixed((claim("k1", ("a",), ("a",)), claim("k2", ("b",), ("b",)))),
            baseline_prompt="p1",
            variant_prompt="p2",
            sources=self.stale_fast_sources(),
        )
        assert report.attribution is Attribution.RETRIEVAL
        assert report.stale_required_doc_ids == ("a",)


class TestJsonBoundary:
    def test_round_trip(self) -> None:
        text = json.dumps(
            [
                {
                    "case_id": "c1",
                    "slice": "travel",
                    "required_doc_ids": ["a"],
                    "retrieved": [{"doc_id": "a", "rank": 1}],
                    "claims": [
                        {
                            "claim_id": "k1",
                            "supporting_doc_ids": ["a"],
                            "cited_doc_ids": ["a"],
                        }
                    ],
                    "expected": {
                        "coverage": "pass",
                        "faithfulness": "pass",
                        "citation_correctness": "pass",
                    },
                }
            ]
        )
        cases = cases_from_json(text)
        assert evaluate_case(cases[0]).all_axes_pass
        assert evaluate_case(cases[0]).expected_mismatches == ()

    def test_malformed_refused(self) -> None:
        for bad in (
            "not json",
            "[]",
            '[{"case_id": 3}]',
            (
                '[{"case_id": "c", "slice": "s", "required_doc_ids": [],'
                ' "retrieved": [{"doc_id": "a", "rank": true}], "claims": []}]'
            ),
            (
                '[{"case_id": "c", "slice": "s", "required_doc_ids": [],'
                ' "retrieved": [], "claims": [],'
                ' "expected": {"coverage": "great", "faithfulness": "pass",'
                ' "citation_correctness": "pass"}}]'
            ),
        ):
            with pytest.raises((ValueError, TypeError)):
                cases_from_json(bad)

    def test_sources_parsed_and_validated(self) -> None:
        sources = sources_from_json(
            '[{"doc_id": "a", "slice": "travel",'
            ' "update_frequency": "fast", "age_days": 5}]'
        )
        assert sources["a"].is_stale
        with pytest.raises(ValueError):
            sources_from_json(
                '[{"doc_id": "a", "slice": "s",'
                ' "update_frequency": "hourly", "age_days": 1}]'
            )


class TestRecordedRouting:
    def test_coverage_only_routes_retrieval(self) -> None:
        case = base_case(retrieved=retrieved("a"), claims=(claim("k1", ("a",), ("a",)),))
        decision = route_recorded_case(case, evaluate_case(case))
        assert decision.route is FixRoute.RETRIEVAL_DEBUG
        assert decision.prompt_edit_allowed is False

    def test_generation_only_routes_prompt(self) -> None:
        case = base_case(claims=(claim("bad", ("ghost",), ("ghost",)),))
        decision = route_recorded_case(case, evaluate_case(case))
        assert decision.route is FixRoute.PROMPT_EDIT
        assert decision.prompt_edit_allowed is True

    def test_both_sides_route_both_stages(self) -> None:
        case = base_case(retrieved=retrieved("a"))
        decision = route_recorded_case(case, evaluate_case(case))
        assert decision.route is FixRoute.BOTH_STAGES

    def test_stale_fast_slice_overrides_both_to_retrieval(self) -> None:
        case = base_case(retrieved=retrieved("b"))
        sources = {"a": SourceDoc("a", "travel", UpdateFrequency.FAST, 5.0)}
        decision = route_recorded_case(case, evaluate_case(case), sources=sources)
        assert decision.route is FixRoute.RETRIEVAL_DEBUG
        assert decision.prompt_edit_allowed is False

    def test_slow_stale_source_does_not_override_attribution(self) -> None:
        # Regression: the freshness override is fast-slice only. A
        # slow source past its budget must not mask the hold-fixed
        # evidence (here: prompt variant fixes, oracle does not
        # need to, because coverage already passes).
        case = base_case(claims=())
        sources = {"a": SourceDoc("a", "travel", UpdateFrequency.SLOW, 45.0)}
        assert sources["a"].is_stale

        def generate(prompt: str, ids: tuple[str, ...]) -> tuple[Claim, ...]:
            if prompt == "p2":
                return (claim("k1", ("a",), ("a",)), claim("k2", ("b",), ("b",)))
            return (claim("bad", ("ghost",), ("ghost",)),)

        report = attribute_failure(
            case, generate, baseline_prompt="p1", variant_prompt="p2",
            sources=sources,
        )
        assert report.stale_required_doc_ids == ()
        assert report.attribution is Attribution.GENERATION


class TestFiniteInputs:
    def test_nan_age_refused_never_fresh(self) -> None:
        # NaN comparisons are false, so a NaN age would read as
        # not stale and let a fast-slice failure route to prompt
        # editing. Refuse at construction and at the JSON boundary.
        with pytest.raises(ValueError):
            SourceDoc("a", "travel", UpdateFrequency.FAST, math.nan)
        with pytest.raises(ValueError):
            SourceDoc("a", "travel", UpdateFrequency.FAST, math.inf)
        with pytest.raises(ValueError):
            sources_from_json(
                '[{"doc_id": "a", "slice": "s",'
                ' "update_frequency": "fast", "age_days": NaN}]'
            )

    def test_nan_threshold_refused(self) -> None:
        with pytest.raises(ValueError):
            GroundednessPolicy(coverage_threshold=math.nan)
