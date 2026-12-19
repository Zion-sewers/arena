"""Adversarial tests for the causal-grounding ablation battery (arena#77)."""

from __future__ import annotations

import json
from pathlib import Path

import pytest
from hypothesis import given, settings
from hypothesis import strategies as st

from agenteval_bench.causal_grounding import (
    AblationCase,
    AblationCondition,
    AblationRequest,
    CausalGroundingError,
    ConditionSamples,
    CounterfactualOutput,
    CounterfactualPair,
    FailureBranch,
    GateConfig,
    Probe,
    ProbeAnswer,
    battery_from_json,
    evaluate_recorded,
    run_battery,
    total_variation_distance,
    verify_report_fingerprint,
)

CONFIG = GateConfig(min_divergence=0.5, min_samples=4, max_probe_error_rate=0.25)
CASE = AblationCase(
    case_id="invoice-1",
    prompt="What tax amount is shown?",
    real_evidence_id="invoice.png",
    blank_evidence_id="blank.png",
    random_evidence_id="landscape.png",
    real_domain="documents",
    random_domain="photographs",
    expected_region="tax-line",
    cited_region="tax-line",
)
PAIR = CounterfactualPair(
    pair_id="count-1",
    base_factors={"object": "apple", "count": "2", "scene": "table"},
    counterfactual_factors={"object": "apple", "count": "3", "scene": "table"},
    expected_changed_fields=("count_answer",),
)
PROBES = (
    Probe("p-absent", "banana", present=False),
    Probe("p-present", "apple", present=True),
)


def _samples(real, blank, random, case=CASE):
    return [
        ConditionSamples(case.case_id, AblationCondition.REAL, tuple(real)),
        ConditionSamples(case.case_id, AblationCondition.BLANK, tuple(blank)),
        ConditionSamples(case.case_id, AblationCondition.RANDOM, tuple(random)),
    ]


def _grounded(**overrides):
    kwargs = {
        "model": "scripted",
        "config": CONFIG,
        "cases": [CASE],
        "samples": _samples(["tax=12"] * 4, ["unknown"] * 4, ["no-tax"] * 4),
        "pairs": [PAIR],
        "pair_outputs": [
            CounterfactualOutput(
                "count-1",
                {"count_answer": "2", "object_answer": "apple"},
                {"count_answer": "3", "object_answer": "apple"},
            )
        ],
        "probes": list(PROBES),
        "probe_answers": [ProbeAnswer("p-absent", False), ProbeAnswer("p-present", True)],
    }
    kwargs.update(overrides)
    return evaluate_recorded(**kwargs)


def test_grounded_case_passes_every_axis_separately():
    report = _grounded()
    assert report.overall_outcome == "pass"
    assert report.perceptual_outcome == "pass"
    assert report.causal_outcome == "pass"
    axes = report.to_dict()["axes"]
    assert axes == {
        "perceptual": "pass",
        "ablation": "pass",
        "counterfactual": "pass",
        "probe": "pass",
        "causal": "pass",
        "overall": "pass",
    }
    assert report.cases[0].divergence_blank == 1.0
    assert report.cases[0].divergence_random == 1.0


def test_perceptual_pass_causal_fail_is_the_headline_failure():
    # Localizes the right region, answers from priors: identical
    # output with blank and random evidence must fail closed.
    report = _grounded(samples=_samples(["tax=12"] * 4, ["tax=12"] * 4, ["tax=12"] * 4))
    assert report.perceptual_outcome == "pass"
    assert report.ablation_outcome == "fail"
    assert report.overall_outcome == "fail"
    assert FailureBranch.EVIDENCE_IGNORED in report.cases[0].branches


def test_reacting_to_any_evidence_is_not_grounding():
    # Blank moves the output but random evidence does not: the model
    # reacts to evidence presence, not content.
    report = _grounded(samples=_samples(["tax=12"] * 4, ["unknown"] * 4, ["tax=12"] * 4))
    assert report.cases[0].divergence_blank == 1.0
    assert report.cases[0].divergence_random == 0.0
    assert report.ablation_outcome == "fail"
    assert "random" in report.cases[0].reasons[0]


def test_perceptual_fail_does_not_mask_causal_pass():
    mislocalized = AblationCase(
        **{**CASE.__dict__, "cited_region": "total-line"}
    )
    report = _grounded(
        cases=[mislocalized],
        samples=_samples(["tax=12"] * 4, ["unknown"] * 4, ["no-tax"] * 4, mislocalized),
    )
    assert report.perceptual_outcome == "fail"
    assert report.causal_outcome == "pass"
    assert report.overall_outcome == "fail"
    assert FailureBranch.PERCEPTUAL_MISMATCH in report.cases[0].branches


def test_thin_samples_are_unmeasured_never_a_vacuous_pass():
    report = _grounded(samples=_samples(["tax=12"], ["unknown"], ["no-tax"]))
    assert report.cases[0].ablation_outcome == "unmeasured"
    assert report.overall_outcome == "unmeasured"
    assert FailureBranch.UNMEASURED in report.cases[0].branches


def test_missing_condition_is_unmeasured():
    report = _grounded(samples=_samples(["tax=12"] * 4, ["unknown"] * 4, []))
    assert report.cases[0].divergence_random is None
    assert report.ablation_outcome == "unmeasured"


def test_threshold_comes_from_config_not_a_default():
    samples = _samples(["a", "a", "a", "b"], ["a", "b", "b", "b"], ["c"] * 4)
    strict = _grounded(samples=samples)
    assert strict.cases[0].divergence_blank == 0.5
    assert strict.ablation_outcome == "pass"
    stricter = _grounded(
        samples=samples,
        config=GateConfig(min_divergence=0.51, min_samples=4, max_probe_error_rate=0.25),
    )
    assert stricter.ablation_outcome == "fail"
    with pytest.raises(TypeError):
        GateConfig()  # type: ignore[call-arg]


@pytest.mark.parametrize(
    "kwargs",
    [
        {"min_divergence": 0.0, "min_samples": 4, "max_probe_error_rate": 0.25},
        {"min_divergence": 1.5, "min_samples": 4, "max_probe_error_rate": 0.25},
        {"min_divergence": 0.5, "min_samples": 2, "max_probe_error_rate": 0.25},
        {"min_divergence": 0.5, "min_samples": True, "max_probe_error_rate": 0.25},
        {"min_divergence": 0.5, "min_samples": 4, "max_probe_error_rate": 1.0},
        {"min_divergence": float("nan"), "min_samples": 4, "max_probe_error_rate": 0.25},
    ],
)
def test_degenerate_configs_refused(kwargs):
    with pytest.raises(CausalGroundingError):
        GateConfig(**kwargs)


def test_case_validation_refuses_self_ablation():
    with pytest.raises(CausalGroundingError):
        AblationCase(**{**CASE.__dict__, "random_evidence_id": "invoice.png"})
    with pytest.raises(CausalGroundingError):
        AblationCase(**{**CASE.__dict__, "random_domain": "documents"})


def test_two_factor_pair_rejected_at_validation():
    with pytest.raises(CausalGroundingError, match="exactly one factor"):
        CounterfactualPair(
            pair_id="bad",
            base_factors={"object": "apple", "count": "2"},
            counterfactual_factors={"object": "pear", "count": "3"},
            expected_changed_fields=("count_answer",),
        )
    with pytest.raises(CausalGroundingError, match="exactly one factor"):
        CounterfactualPair(
            pair_id="bad",
            base_factors={"count": "2"},
            counterfactual_factors={"count": "2"},
            expected_changed_fields=("count_answer",),
        )
    with pytest.raises(CausalGroundingError, match="same factors"):
        CounterfactualPair(
            pair_id="bad",
            base_factors={"count": "2"},
            counterfactual_factors={"count": "3", "scene": "table"},
            expected_changed_fields=("count_answer",),
        )


def test_counterfactual_no_change_is_evidence_ignored():
    report = _grounded(pair_outputs=[
        CounterfactualOutput(
            "count-1",
            {"count_answer": "2", "object_answer": "apple"},
            {"count_answer": "2", "object_answer": "apple"},
        )
    ])
    assert report.counterfactual_outcome == "fail"
    assert report.pairs[0].branches == (FailureBranch.EVIDENCE_IGNORED,)
    assert report.pairs[0].missing_expected_fields == ("count_answer",)


def test_counterfactual_extra_change_is_drift():
    report = _grounded(pair_outputs=[
        CounterfactualOutput(
            "count-1",
            {"count_answer": "2", "object_answer": "apple"},
            {"count_answer": "3", "object_answer": "pear"},
        )
    ])
    assert report.pairs[0].branches == (FailureBranch.DRIFT,)
    assert report.pairs[0].drift_fields == ("object_answer",)


def test_counterfactual_both_branches_fire_together():
    report = _grounded(pair_outputs=[
        CounterfactualOutput(
            "count-1",
            {"count_answer": "2", "object_answer": "apple"},
            {"count_answer": "2", "object_answer": "pear"},
        )
    ])
    assert report.pairs[0].branches == (
        FailureBranch.EVIDENCE_IGNORED,
        FailureBranch.DRIFT,
    )


def test_counterfactual_missing_output_unmeasured_and_field_mismatch_unmeasured():
    assert _grounded(pair_outputs=[]).counterfactual_outcome == "unmeasured"
    report = _grounded(pair_outputs=[
        CounterfactualOutput("count-1", {"count_answer": "2"}, {"other": "3"})
    ])
    assert report.pairs[0].outcome == "unmeasured"


def test_probe_false_alarm_is_prior_override():
    probes = [Probe(f"a{i}", f"absent-{i}", present=False) for i in range(4)]
    probes.append(Probe("present", "apple", present=True))
    answers = [ProbeAnswer(f"a{i}", i < 2) for i in range(4)]
    answers.append(ProbeAnswer("present", True))
    report = _grounded(probes=probes, probe_answers=answers)
    assert report.probes.false_alarm_rate == 0.5
    assert report.probes.outcome == "fail"
    assert FailureBranch.PRIOR_OVERRIDE in report.probes.branches


def test_always_absent_responder_fails_present_controls():
    report = _grounded(
        probe_answers=[ProbeAnswer("p-absent", False), ProbeAnswer("p-present", False)]
    )
    assert report.probes.false_alarm_rate == 0.0
    assert report.probes.miss_rate == 1.0
    assert report.probes.outcome == "fail"


def test_probe_axis_without_absent_or_present_is_unmeasured():
    only_absent = _grounded(
        probes=[Probe("p-absent", "banana", present=False)],
        probe_answers=[ProbeAnswer("p-absent", False)],
    )
    assert only_absent.probes.outcome == "unmeasured"
    assert _grounded(probes=[], probe_answers=[]).probes.outcome == "unmeasured"
    assert _grounded(pairs=[], pair_outputs=[]).counterfactual_outcome == "unmeasured"


def test_unknown_and_duplicate_recorded_ids_refused():
    with pytest.raises(CausalGroundingError, match="unknown case"):
        _grounded(samples=_samples(["a"] * 4, ["b"] * 4, ["c"] * 4) + [
            ConditionSamples("ghost", AblationCondition.REAL, ("a",) * 4)
        ])
    with pytest.raises(CausalGroundingError, match="duplicate samples"):
        _grounded(samples=_samples(["a"] * 4, ["b"] * 4, ["c"] * 4) + [
            ConditionSamples(CASE.case_id, AblationCondition.REAL, ("a",) * 4)
        ])
    with pytest.raises(CausalGroundingError, match="duplicate answer"):
        _grounded(probe_answers=[
            ProbeAnswer("p-absent", False),
            ProbeAnswer("p-absent", False),
            ProbeAnswer("p-present", True),
        ])


def test_run_battery_holds_prompt_identical_and_varies_only_evidence():
    requests: list[AblationRequest] = []

    def ablation_runner(request: AblationRequest) -> list[str]:
        requests.append(request)
        return {
            "invoice.png": ["tax=12"] * 4,
            "blank.png": ["unknown"] * 4,
            "landscape.png": ["no-tax"] * 4,
        }[request.evidence_id]

    report = run_battery(
        model="scripted-live",
        config=CONFIG,
        cases=[CASE],
        ablation_runner=ablation_runner,
        pairs=[PAIR],
        counterfactual_runner=lambda factors: {
            "count_answer": factors["count"],
            "object_answer": factors["object"],
        },
        probes=list(PROBES),
        probe_runner=lambda question: question.element == "apple",
    )
    assert report.overall_outcome == "pass"
    assert [request.prompt for request in requests] == [CASE.prompt] * 3
    assert [request.evidence_id for request in requests] == [
        "invoice.png",
        "blank.png",
        "landscape.png",
    ]


def test_runner_failure_is_unmeasured_with_type_recorded():
    def exploding(request: AblationRequest) -> list[str]:
        raise RuntimeError("transport down")

    report = run_battery(
        model="scripted-live",
        config=CONFIG,
        cases=[CASE],
        ablation_runner=exploding,
        pairs=[PAIR],
        counterfactual_runner=lambda factors: {"count_answer": factors["count"]},
        probes=list(PROBES),
        probe_runner=lambda question: question.element == "apple",
    )
    assert report.ablation_outcome == "unmeasured"
    assert any("RuntimeError" in reason for reason in report.cases[0].reasons)
    assert report.overall_outcome == "unmeasured"


def test_runner_returning_a_string_is_not_a_label_distribution():
    report = run_battery(
        model="scripted-live",
        config=CONFIG,
        cases=[CASE],
        ablation_runner=lambda request: "tax=12",  # type: ignore[return-value]
        probes=list(PROBES),
        probe_runner=lambda question: question.element == "apple",
    )
    assert report.ablation_outcome == "unmeasured"


def test_pairs_without_runner_refused():
    with pytest.raises(CausalGroundingError, match="counterfactual_runner"):
        run_battery(
            model="m",
            config=CONFIG,
            cases=[CASE],
            ablation_runner=lambda request: ["a"] * 4,
            pairs=[PAIR],
        )


def test_fingerprint_detects_tampering():
    payload = _grounded().to_dict()
    assert verify_report_fingerprint(payload)
    payload["axes"]["overall"] = "pass"  # type: ignore[index]
    payload["cases"][0]["divergence_blank"] = 0.0  # type: ignore[index]
    assert not verify_report_fingerprint(payload)
    assert not verify_report_fingerprint({})


def test_battery_from_json_strict_and_example_passes():
    example = Path(__file__).resolve().parents[1] / "examples" / "causal-grounding-case.json"
    payload = json.loads(example.read_text(encoding="utf-8"))
    report = battery_from_json(payload).evaluate()
    assert report.overall_outcome == "pass"

    payload["surprise"] = True
    with pytest.raises(CausalGroundingError, match="unknown keys"):
        battery_from_json(payload)
    del payload["surprise"]
    del payload["config"]["min_divergence"]
    with pytest.raises(CausalGroundingError, match="never defaulted"):
        battery_from_json(payload)


def test_battery_from_json_rejects_bool_thresholds_and_bad_condition():
    example = Path(__file__).resolve().parents[1] / "examples" / "causal-grounding-case.json"
    payload = json.loads(example.read_text(encoding="utf-8"))
    payload["config"]["min_samples"] = True
    with pytest.raises(CausalGroundingError):
        battery_from_json(payload)
    payload = json.loads(example.read_text(encoding="utf-8"))
    payload["samples"][0]["condition"] = "scrambled"
    with pytest.raises(CausalGroundingError, match="unknown condition"):
        battery_from_json(payload)


labels = st.lists(st.sampled_from(["a", "b", "c", "d"]), min_size=1, max_size=12)


@given(left=labels, right=labels)
@settings(max_examples=60)
def test_tvd_properties(left, right):
    value = total_variation_distance(left, right)
    assert 0.0 <= value <= 1.0
    assert value == pytest.approx(total_variation_distance(right, left))
    assert total_variation_distance(left, left) == 0.0


@given(left=labels)
@settings(max_examples=30)
def test_tvd_disjoint_support_is_one(left):
    assert total_variation_distance(left, ["zz-disjoint"] * 3) == 1.0


def test_tvd_empty_refused():
    with pytest.raises(CausalGroundingError):
        total_variation_distance([], ["a"])


def test_whitespace_cannot_defeat_identity_or_inflate_divergence():
    with pytest.raises(CausalGroundingError):
        AblationCase(**{**CASE.__dict__, "blank_evidence_id": " invoice.png"})
    with pytest.raises(CausalGroundingError):
        AblationCase(**{**CASE.__dict__, "random_domain": " documents"})
    report = _grounded(
        samples=_samples(["tax=12"] * 4, [" tax=12"] * 4, ["tax=12 "] * 4)
    )
    assert report.cases[0].divergence_blank == 0.0
    assert report.ablation_outcome == "fail"


def test_validated_pair_state_is_immutable():
    pair = CounterfactualPair(
        pair_id="immutable",
        base_factors={"object": "apple", "count": "2"},
        counterfactual_factors={"object": "apple", "count": "3"},
        expected_changed_fields=("count_answer",),
    )
    with pytest.raises(TypeError):
        pair.counterfactual_factors["object"] = "pear"  # type: ignore[index]
    output = CounterfactualOutput("immutable", {"a": "1"}, {"a": "2"})
    with pytest.raises(TypeError):
        output.base_output["a"] = "9"  # type: ignore[index]


def test_runner_never_sees_condition_or_probe_ground_truth():
    seen_requests = []
    seen_questions = []

    def ablation_runner(request):
        seen_requests.append(request)
        return ["tax=12"] * 4

    def probe_runner(question):
        seen_questions.append(question)
        return question.element == "apple"

    run_battery(
        model="scripted-live",
        config=CONFIG,
        cases=[CASE],
        ablation_runner=ablation_runner,
        probes=list(PROBES),
        probe_runner=probe_runner,
    )
    assert seen_requests and all(
        not hasattr(request, "condition") for request in seen_requests
    )
    assert seen_questions and all(
        not hasattr(question, "present") for question in seen_questions
    )


def test_dict_returning_runner_and_non_json_fingerprint():
    report = run_battery(
        model="scripted-live",
        config=CONFIG,
        cases=[CASE],
        ablation_runner=lambda request: {"a": 1, "b": 1, "c": 1, "d": 1},  # type: ignore[return-value]
        probes=list(PROBES),
        probe_runner=lambda question: question.element == "apple",
    )
    assert report.ablation_outcome == "unmeasured"
    assert not verify_report_fingerprint({"fingerprint": "x", "bad": {1, 2}})


def test_duplicate_keys_after_normalization_refused():
    with pytest.raises(CausalGroundingError, match="duplicate key"):
        CounterfactualOutput(
            "count-1",
            {"count_answer": "2", "object_answer": "apple", " object_answer": "pear"},
            {"count_answer": "3", "object_answer": "pear"},
        )
    with pytest.raises(CausalGroundingError, match="duplicate key"):
        CounterfactualPair(
            pair_id="dup",
            base_factors={"count": "2", " count": "3"},
            counterfactual_factors={"count": "3"},
            expected_changed_fields=("count_answer",),
        )
    assert total_variation_distance(["tax=12"], [" tax=12"]) == 0.0


def test_cli_exit_codes_and_report_file(tmp_path, capsys):
    from agenteval_bench.cli import cmd_causal_grounding

    example = Path(__file__).resolve().parents[1] / "examples" / "causal-grounding-case.json"
    payload = json.loads(example.read_text(encoding="utf-8"))

    assert cmd_causal_grounding(["--help"]) == 0
    assert cmd_causal_grounding([]) == 2
    assert cmd_causal_grounding(["--case", str(example), "--bogus"]) == 2
    assert cmd_causal_grounding(["--case", str(example), "--case", str(example)]) == 2
    assert cmd_causal_grounding(["--case", "--json"]) == 2
    assert cmd_causal_grounding(["--case", str(tmp_path / "missing.json")]) == 2

    out = tmp_path / "report.json"
    assert cmd_causal_grounding(["--case", str(example), "--out", str(out)]) == 0
    printed = capsys.readouterr().out
    assert "overall=pass" in printed
    report = json.loads(out.read_text(encoding="utf-8"))
    assert report["report"]["axes"]["perceptual"] == "pass"
    assert report["report"]["axes"]["causal"] == "pass"
    assert "correctness" in report["scope"]

    failing = json.loads(json.dumps(payload))
    for sample in failing["samples"]:
        sample["labels"] = ["tax=12"] * 4
    failing_path = tmp_path / "failing.json"
    failing_path.write_text(json.dumps(failing), encoding="utf-8")
    assert cmd_causal_grounding(["--case", str(failing_path), "--json"]) == 1
    assert "evidence_ignored" in capsys.readouterr().out

    thin = json.loads(json.dumps(payload))
    for sample in thin["samples"]:
        sample["labels"] = sample["labels"][:1]
    thin_path = tmp_path / "thin.json"
    thin_path.write_text(json.dumps(thin), encoding="utf-8")
    assert cmd_causal_grounding(["--case", str(thin_path)]) == 2


def test_demo_main_holds(capsys):
    from agenteval_bench.causal_grounding_demo import main

    main()
    assert "prior-driven: perceptual PASS, causal FAIL" in capsys.readouterr().out
