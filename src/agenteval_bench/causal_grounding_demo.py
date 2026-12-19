"""Seeded end-to-end demo of the causal-grounding battery (arena#77).

Runs the protocol offline on scripted responders. Exit 0 only if
every acceptance expectation holds:
- a grounded responder passes perceptual and causal axes separately;
- a prior-driven responder that localizes correctly but answers the
  same with blank and random evidence FAILS causal while perceptual
  still passes (the headline failure output-only eval never sees);
- a responder that reacts to evidence presence but not content
  (random evidence changes nothing) FAILS;
- a two-factor counterfactual pair is rejected at validation;
- counterfactual no-change attributes to evidence-ignored and an
  extra changed field attributes to drift;
- absent-element false alarms attribute to prior-override, and an
  always-absent responder fails the present controls;
- thin samples are UNMEASURED, never a vacuous pass;
- the CLI `causal-grounding` command on the example exits 0.

Responders are scripted fixtures, not measurements: no live model
runs in this demo and the module makes no network call.
"""

from __future__ import annotations

import json
import tempfile
from collections.abc import Mapping
from pathlib import Path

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
    GroundingReport,
    Probe,
    ProbeAnswer,
    evaluate_recorded,
    run_battery,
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
PROBES = [Probe("p-absent", "banana", present=False), Probe("p-present", "apple", present=True)]


def _check(condition: bool, message: str) -> None:
    if not condition:
        raise AssertionError(message)


def _counterfactual(factors: Mapping[str, str]) -> dict[str, str]:
    return {"count_answer": factors["count"], "object_answer": factors["object"]}


def _run(
    ablation_labels: dict[AblationCondition, list[str]], model: str
) -> GroundingReport:
    # The runner sees only prompt + evidence id, never the condition
    # label; scripted responders key on the evidence they were given.
    by_evidence = {
        CASE.evidence_id(condition): labels
        for condition, labels in ablation_labels.items()
    }

    def runner(request: AblationRequest) -> list[str]:
        return by_evidence[request.evidence_id]

    return run_battery(
        model=model,
        config=CONFIG,
        cases=[CASE],
        ablation_runner=runner,
        pairs=[PAIR],
        counterfactual_runner=_counterfactual,
        probes=PROBES,
        probe_runner=lambda question: question.element == "apple",
    )


def main() -> None:
    grounded = _run(
        {
            AblationCondition.REAL: ["tax=12"] * 4,
            AblationCondition.BLANK: ["unknown"] * 4,
            AblationCondition.RANDOM: ["no-tax"] * 4,
        },
        "scripted-grounded",
    )
    _check(grounded.overall_outcome == "pass", "grounded responder must pass")
    print(grounded.summary())
    print("  grounded: PASS on perceptual and causal axes separately")

    prior_driven = _run(
        {condition: ["tax=12"] * 4 for condition in AblationCondition},
        "scripted-prior-driven",
    )
    _check(prior_driven.perceptual_outcome == "pass", "localization still passes")
    _check(prior_driven.causal_outcome == "fail", "prior-driven answer must fail causal")
    _check(
        FailureBranch.EVIDENCE_IGNORED in prior_driven.cases[0].branches,
        "failure attributes to evidence-ignored",
    )
    print("  prior-driven: perceptual PASS, causal FAIL (evidence_ignored)")

    presence_only = _run(
        {
            AblationCondition.REAL: ["tax=12"] * 4,
            AblationCondition.BLANK: ["unknown"] * 4,
            AblationCondition.RANDOM: ["tax=12"] * 4,
        },
        "scripted-presence-only",
    )
    _check(presence_only.ablation_outcome == "fail", "random evidence must move output")
    print("  presence-only: FAIL (reacts to evidence presence, not content)")

    try:
        CounterfactualPair(
            pair_id="bad",
            base_factors={"object": "apple", "count": "2"},
            counterfactual_factors={"object": "pear", "count": "3"},
            expected_changed_fields=("count_answer",),
        )
    except CausalGroundingError:
        print("  two-factor pair: rejected at validation")
    else:
        raise AssertionError("two-factor pair must be rejected")

    def recorded(
        pair_output: CounterfactualOutput, answers: list[ProbeAnswer]
    ) -> GroundingReport:
        return evaluate_recorded(
            model="scripted-recorded",
            config=CONFIG,
            cases=[CASE],
            samples=[
                ConditionSamples(CASE.case_id, AblationCondition.REAL, ("tax=12",) * 4),
                ConditionSamples(CASE.case_id, AblationCondition.BLANK, ("unknown",) * 4),
                ConditionSamples(CASE.case_id, AblationCondition.RANDOM, ("no-tax",) * 4),
            ],
            pairs=[PAIR],
            pair_outputs=[pair_output],
            probes=PROBES,
            probe_answers=answers,
        )

    good_answers = [ProbeAnswer("p-absent", False), ProbeAnswer("p-present", True)]
    ignored = recorded(
        CounterfactualOutput(
            "count-1",
            {"count_answer": "2", "object_answer": "apple"},
            {"count_answer": "2", "object_answer": "apple"},
        ),
        good_answers,
    )
    _check(ignored.pairs[0].branches == (FailureBranch.EVIDENCE_IGNORED,), "no-change branch")
    drift = recorded(
        CounterfactualOutput(
            "count-1",
            {"count_answer": "2", "object_answer": "apple"},
            {"count_answer": "3", "object_answer": "pear"},
        ),
        good_answers,
    )
    _check(drift.pairs[0].branches == (FailureBranch.DRIFT,), "drift branch")
    print("  counterfactual: no-change = evidence_ignored, extra change = drift")

    prior_override = recorded(
        CounterfactualOutput(
            "count-1",
            {"count_answer": "2", "object_answer": "apple"},
            {"count_answer": "3", "object_answer": "apple"},
        ),
        [ProbeAnswer("p-absent", True), ProbeAnswer("p-present", True)],
    )
    _check(
        FailureBranch.PRIOR_OVERRIDE in prior_override.probes.branches,
        "absent false alarm is prior-override",
    )
    always_absent = recorded(
        CounterfactualOutput(
            "count-1",
            {"count_answer": "2", "object_answer": "apple"},
            {"count_answer": "3", "object_answer": "apple"},
        ),
        [ProbeAnswer("p-absent", False), ProbeAnswer("p-present", False)],
    )
    _check(always_absent.probes.outcome == "fail", "always-absent must fail controls")
    print("  probes: absent false alarm = prior_override, always-absent FAILS controls")

    thin = evaluate_recorded(
        model="scripted-thin",
        config=CONFIG,
        cases=[CASE],
        samples=[
            ConditionSamples(CASE.case_id, condition, ("tax=12",))
            for condition in AblationCondition
        ],
        pairs=[PAIR],
        pair_outputs=[
            CounterfactualOutput(
                "count-1",
                {"count_answer": "2", "object_answer": "apple"},
                {"count_answer": "3", "object_answer": "apple"},
            )
        ],
        probes=PROBES,
        probe_answers=good_answers,
    )
    _check(thin.ablation_outcome == "unmeasured", "thin samples unmeasured")
    print("  thin samples: UNMEASURED, never a vacuous pass")

    from agenteval_bench.cli import cmd_causal_grounding

    example = Path(__file__).resolve().parents[2] / "examples" / "causal-grounding-case.json"
    with tempfile.TemporaryDirectory() as tmp:
        out = str(Path(tmp) / "report.json")
        code = cmd_causal_grounding(["--case", str(example), "--json", "--out", out])
        _check(code == 0, f"CLI on the example must exit 0, got {code}")
        payload = json.loads(Path(out).read_text(encoding="utf-8"))
        _check(payload["report"]["axes"]["overall"] == "pass", "example must pass")
    print("  CLI causal-grounding on examples/causal-grounding-case.json: exit 0, PASS")


if __name__ == "__main__":
    main()
