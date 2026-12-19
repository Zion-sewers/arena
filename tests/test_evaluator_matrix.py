"""Tests for the evaluator-to-failure-mode matrix (arena#69).

Adversarial intent: the matrix is a running check, not advice. Every
way to sneak the wrong evaluator past it must fail loudly: heavier
without justification, lighter with justification, evaluator without a
failure mode, unknown names, whitespace justification, incomplete or
self-contradictory registries, and a run that would record a
deterministic score under judge or human provenance.
"""

from pathlib import Path

import pytest

from agenteval_bench.engine import EvalRunner
from agenteval_bench.evaluator_matrix import (
    EscalationCondition,
    EscalationSignals,
    EvaluatorClass,
    EvaluatorMatrixError,
    FailureMode,
    default_evaluator_matrix,
    load_evaluator_matrix,
    matrix_from_mapping,
)
from agenteval_bench.models import EvalCase, EvalSuite, ExpectedOutput

EXAMPLES = Path(__file__).resolve().parent.parent / "examples"


def _write(tmp_path: Path, content: str, name: str = "suite.yaml") -> str:
    path = tmp_path / name
    path.write_text(content, encoding="utf-8")
    return str(path)


def _case(**overrides: object) -> EvalCase:
    fields: dict[str, object] = {
        "id": "case-1",
        "input": "question",
        "expected": ExpectedOutput(contains=["answer"]),
    }
    fields.update(overrides)
    return EvalCase(**fields)  # type: ignore[arg-type]


# --- The shipped registry ---


def test_shipped_registry_maps_every_failure_mode_cheapest_first() -> None:
    matrix = default_evaluator_matrix()
    prescribed = {
        mode: matrix.entry_for(mode).evaluator for mode in FailureMode
    }
    assert prescribed == {
        FailureMode.STRUCTURAL_CONTRACT: EvaluatorClass.DETERMINISTIC,
        FailureMode.TRACE_ACTION_CLAIM: EvaluatorClass.DETERMINISTIC,
        FailureMode.LABELED_TARGET: EvaluatorClass.REFERENCE,
        FailureMode.OPEN_ENDED_QUALITY: EvaluatorClass.LLM_JUDGE,
        FailureMode.POLICY_AMBIGUITY: EvaluatorClass.HUMAN,
    }
    assert matrix.version == 1


def test_ladder_rank_is_cheapest_first() -> None:
    ranks = [kind.rank for kind in EvaluatorClass]
    assert ranks == sorted(ranks)
    assert EvaluatorClass.DETERMINISTIC.rank < EvaluatorClass.HUMAN.rank


# --- validate_case: the refusal rules ---


def test_prescribed_evaluator_passes_and_omitted_defaults_to_it() -> None:
    matrix = default_evaluator_matrix()
    verdict = matrix.validate_case(
        "c", FailureMode.LABELED_TARGET, EvaluatorClass.REFERENCE, None
    )
    assert verdict is not None
    assert verdict.assigned is EvaluatorClass.REFERENCE
    assert verdict.justified_override is False
    defaulted = matrix.validate_case("c", FailureMode.LABELED_TARGET, None, None)
    assert defaulted is not None
    assert defaulted.assigned is EvaluatorClass.REFERENCE


def test_heavier_evaluator_without_justification_is_refused() -> None:
    matrix = default_evaluator_matrix()
    with pytest.raises(EvaluatorMatrixError, match="without an"):
        matrix.validate_case(
            "c",
            FailureMode.STRUCTURAL_CONTRACT,
            EvaluatorClass.LLM_JUDGE,
            None,
        )


def test_heavier_evaluator_with_whitespace_justification_is_refused() -> None:
    matrix = default_evaluator_matrix()
    with pytest.raises(EvaluatorMatrixError, match="without an"):
        matrix.validate_case(
            "c",
            FailureMode.STRUCTURAL_CONTRACT,
            EvaluatorClass.HUMAN,
            "   ",
        )


def test_heavier_evaluator_with_justification_is_a_recorded_override() -> None:
    matrix = default_evaluator_matrix()
    verdict = matrix.validate_case(
        "c",
        FailureMode.STRUCTURAL_CONTRACT,
        EvaluatorClass.REFERENCE,
        "labels exist for this slice and catch semantic drift",
    )
    assert verdict is not None
    assert verdict.justified_override is True
    assert verdict.prescribed is EvaluatorClass.DETERMINISTIC


def test_lighter_evaluator_is_refused_even_with_justification() -> None:
    matrix = default_evaluator_matrix()
    with pytest.raises(EvaluatorMatrixError, match="lighter"):
        matrix.validate_case(
            "c",
            FailureMode.OPEN_ENDED_QUALITY,
            EvaluatorClass.DETERMINISTIC,
            "exact match is cheaper",
        )


def test_evaluator_without_failure_mode_is_refused() -> None:
    matrix = default_evaluator_matrix()
    with pytest.raises(EvaluatorMatrixError, match="without a failure_mode"):
        matrix.validate_case("c", None, EvaluatorClass.DETERMINISTIC, None)
    assert matrix.validate_case("c", None, None, None) is None


# --- Registry parsing: incomplete or contradictory registries refuse ---


def _registry(**overrides: object) -> dict[str, object]:
    entries = [
        {"failure_mode": "structural_contract", "evaluator": "deterministic"},
        {"failure_mode": "trace_action_claim", "evaluator": "deterministic"},
        {"failure_mode": "labeled_target", "evaluator": "reference"},
        {"failure_mode": "open_ended_quality", "evaluator": "llm_judge"},
        {"failure_mode": "policy_ambiguity", "evaluator": "human"},
    ]
    data: dict[str, object] = {"version": 1, "entries": entries}
    data.update(overrides)
    return data


def test_registry_missing_a_failure_mode_is_refused() -> None:
    data = _registry()
    entries = data["entries"]
    assert isinstance(entries, list)
    data["entries"] = entries[:-1]
    with pytest.raises(EvaluatorMatrixError, match="incomplete"):
        matrix_from_mapping(data)


def test_registry_with_duplicate_failure_mode_is_refused() -> None:
    data = _registry()
    entries = data["entries"]
    assert isinstance(entries, list)
    entries.append({"failure_mode": "labeled_target", "evaluator": "human"})
    with pytest.raises(EvaluatorMatrixError, match="Duplicate"):
        matrix_from_mapping(data)


def test_registry_escalating_to_a_lighter_evaluator_is_refused() -> None:
    data = _registry()
    entries = data["entries"]
    assert isinstance(entries, list)
    entries[3] = {
        "failure_mode": "open_ended_quality",
        "evaluator": "llm_judge",
        "escalations": [
            {"condition": "high_risk_slice", "escalate_to": "deterministic"}
        ],
    }
    with pytest.raises(EvaluatorMatrixError, match="not heavier"):
        matrix_from_mapping(data)


def test_registry_variance_escalation_without_threshold_is_refused() -> None:
    data = _registry()
    entries = data["entries"]
    assert isinstance(entries, list)
    entries[3] = {
        "failure_mode": "open_ended_quality",
        "evaluator": "llm_judge",
        "escalations": [
            {
                "condition": "judge_score_variance_above_band",
                "escalate_to": "human",
            }
        ],
    }
    with pytest.raises(EvaluatorMatrixError, match="threshold"):
        matrix_from_mapping(data)


def test_registry_unknown_keys_and_names_are_refused() -> None:
    with pytest.raises(EvaluatorMatrixError, match="unknown key"):
        matrix_from_mapping(_registry(surprise=True))
    data = _registry()
    entries = data["entries"]
    assert isinstance(entries, list)
    entries[0] = {"failure_mode": "vibes", "evaluator": "deterministic"}
    with pytest.raises(EvaluatorMatrixError, match="failure_mode"):
        matrix_from_mapping(data)


# --- Suite loading: the authoring-time gate ---


def test_suite_rejects_heavier_evaluator_without_justification(
    tmp_path: Path,
) -> None:
    path = _write(
        tmp_path,
        """
name: bad-suite
version: 1
cases:
  - id: schema-case
    failure_mode: structural_contract
    evaluator: llm_judge
    input: "return json"
    expected:
      json_schema:
        required: ["status"]
""",
    )
    with pytest.raises(EvaluatorMatrixError, match="schema-case"):
        EvalSuite.from_yaml(path)


def test_suite_accepts_justified_override_and_records_it(tmp_path: Path) -> None:
    path = _write(
        tmp_path,
        """
name: override-suite
version: 1
cases:
  - id: schema-case
    failure_mode: structural_contract
    evaluator: reference
    justification: "labeled targets exist for this slice"
    input: "return json"
    expected:
      contains: ["status"]
""",
    )
    suite = EvalSuite.from_yaml(path)
    case = suite.cases[0]
    assert case.failure_mode is FailureMode.STRUCTURAL_CONTRACT
    assert case.evaluator is EvaluatorClass.REFERENCE
    assert case.evaluator_justification == "labeled targets exist for this slice"


def test_suite_rejects_unknown_failure_mode_name(tmp_path: Path) -> None:
    path = _write(
        tmp_path,
        """
name: typo-suite
version: 1
cases:
  - id: case-1
    failure_mode: structural
    input: "q"
    expected:
      contains: ["a"]
""",
    )
    with pytest.raises(EvaluatorMatrixError, match="failure_mode"):
        EvalSuite.from_yaml(path)


def test_require_failure_mode_rejects_undeclared_case(tmp_path: Path) -> None:
    path = _write(
        tmp_path,
        """
name: strict-suite
version: 1
require_failure_mode: true
cases:
  - id: undeclared
    input: "q"
    expected:
      contains: ["a"]
""",
    )
    with pytest.raises(EvaluatorMatrixError, match="undeclared"):
        EvalSuite.from_yaml(path)


def test_undeclared_suite_is_refused_by_default(tmp_path: Path) -> None:
    # Omitting the declaration is not a bypass: YAML suites require it
    # unless the suite file explicitly opts out.
    path = _write(
        tmp_path,
        """
name: legacy-suite
version: 1
cases:
  - id: case-1
    input: "q"
    expected:
      contains: ["a"]
""",
    )
    with pytest.raises(EvaluatorMatrixError, match="case-1"):
        EvalSuite.from_yaml(path)


def test_explicit_opt_out_is_refused(tmp_path: Path) -> None:
    path = _write(
        tmp_path,
        """
name: legacy-suite
version: 1
require_failure_mode: false
cases:
  - id: case-1
    failure_mode: labeled_target
    evaluator: reference
    input: "q"
    expected:
      contains: ["a"]
""",
    )
    with pytest.raises(EvaluatorMatrixError, match="refused"):
        EvalSuite.from_yaml(path)


def test_weaker_local_registry_is_refused(tmp_path: Path) -> None:
    # A local registry may be stricter than the shipped matrix, never
    # weaker: prescribing deterministic for open-ended quality would
    # let the author legalize the wrong evaluator by redefining it.
    _write(
        tmp_path,
        """
version: 1
entries:
  - failure_mode: structural_contract
    evaluator: deterministic
    escalations:
      - condition: policy_ambiguity_detected
        escalate_to: human
  - failure_mode: trace_action_claim
    evaluator: deterministic
    escalations:
      - condition: judge_validator_disagreement
        escalate_to: human
      - condition: policy_ambiguity_detected
        escalate_to: human
  - failure_mode: labeled_target
    evaluator: reference
    escalations:
      - condition: judge_validator_disagreement
        escalate_to: human
      - condition: policy_ambiguity_detected
        escalate_to: human
  - failure_mode: open_ended_quality
    evaluator: deterministic
    escalations:
      - condition: high_risk_slice
        escalate_to: human
  - failure_mode: policy_ambiguity
    evaluator: human
    escalations: []
""",
        name="weak-matrix.yaml",
    )
    path = _write(
        tmp_path,
        """
name: weak-matrix-suite
version: 1
evaluator_matrix: weak-matrix.yaml
cases:
  - id: tone-case
    failure_mode: open_ended_quality
    evaluator: deterministic
    input: "be nice"
    expected:
      contains: ["thanks"]
""",
    )
    with pytest.raises(EvaluatorMatrixError, match="may not redefine"):
        EvalSuite.from_yaml(path)


def test_suite_can_reference_its_own_registry(tmp_path: Path) -> None:
    _write(
        tmp_path,
        """
version: 7
entries:
  - failure_mode: structural_contract
    evaluator: reference
  - failure_mode: trace_action_claim
    evaluator: deterministic
  - failure_mode: labeled_target
    evaluator: reference
  - failure_mode: open_ended_quality
    evaluator: llm_judge
  - failure_mode: policy_ambiguity
    evaluator: human
""",
        name="my-matrix.yaml",
    )
    path = _write(
        tmp_path,
        """
name: custom-matrix-suite
version: 1
evaluator_matrix: my-matrix.yaml
cases:
  - id: schema-case
    failure_mode: structural_contract
    evaluator: deterministic
    input: "return json"
    expected:
      contains: ["status"]
""",
    )
    # The custom registry prescribes reference for structural_contract,
    # heavier than the shipped deterministic: redefining the cheapest
    # reliable evaluator would legitimize the heavier class without a
    # justification, so the registry itself is refused.
    with pytest.raises(EvaluatorMatrixError, match="may not redefine"):
        EvalSuite.from_yaml(path)
    assert load_evaluator_matrix(tmp_path / "my-matrix.yaml").version == 7


def test_stricter_local_registry_is_accepted(tmp_path: Path) -> None:
    # Same prescriptions as shipped, plus an added escalation and a
    # narrower variance band: stricter is allowed.
    _write(
        tmp_path,
        """
version: 2
entries:
  - failure_mode: structural_contract
    evaluator: deterministic
    escalations:
      - condition: policy_ambiguity_detected
        escalate_to: human
      - condition: high_risk_slice
        escalate_to: human
  - failure_mode: trace_action_claim
    evaluator: deterministic
    escalations:
      - condition: judge_validator_disagreement
        escalate_to: human
      - condition: policy_ambiguity_detected
        escalate_to: human
  - failure_mode: labeled_target
    evaluator: reference
    escalations:
      - condition: judge_validator_disagreement
        escalate_to: human
      - condition: policy_ambiguity_detected
        escalate_to: human
  - failure_mode: open_ended_quality
    evaluator: llm_judge
    escalations:
      - condition: judge_score_variance_above_band
        escalate_to: human
        threshold: 0.05
      - condition: high_risk_slice
        escalate_to: human
      - condition: policy_ambiguity_detected
        escalate_to: human
  - failure_mode: policy_ambiguity
    evaluator: human
    escalations: []
""",
        name="strict-matrix.yaml",
    )
    path = _write(
        tmp_path,
        """
name: strict-matrix-suite
version: 1
evaluator_matrix: strict-matrix.yaml
cases:
  - id: schema-case
    failure_mode: structural_contract
    evaluator: deterministic
    input: "return json"
    expected:
      contains: ["status"]
""",
    )
    suite = EvalSuite.from_yaml(path)
    assert suite.matrix is not None
    assert suite.matrix.version == 2


def test_local_registry_dropping_an_escalation_is_refused(
    tmp_path: Path,
) -> None:
    _write(
        tmp_path,
        """
version: 1
entries:
  - failure_mode: structural_contract
    evaluator: deterministic
    escalations: []
  - failure_mode: trace_action_claim
    evaluator: deterministic
    escalations:
      - condition: judge_validator_disagreement
        escalate_to: human
      - condition: policy_ambiguity_detected
        escalate_to: human
  - failure_mode: labeled_target
    evaluator: reference
    escalations:
      - condition: judge_validator_disagreement
        escalate_to: human
      - condition: policy_ambiguity_detected
        escalate_to: human
  - failure_mode: open_ended_quality
    evaluator: llm_judge
    escalations:
      - condition: judge_score_variance_above_band
        escalate_to: human
        threshold: 0.15
      - condition: high_risk_slice
        escalate_to: human
      - condition: policy_ambiguity_detected
        escalate_to: human
  - failure_mode: policy_ambiguity
    evaluator: human
    escalations: []
""",
        name="dropped-matrix.yaml",
    )
    path = _write(
        tmp_path,
        """
name: dropped-matrix-suite
version: 1
evaluator_matrix: dropped-matrix.yaml
cases:
  - id: schema-case
    failure_mode: structural_contract
    evaluator: deterministic
    input: "return json"
    expected:
      contains: ["status"]
""",
    )
    with pytest.raises(EvaluatorMatrixError, match="drops the shipped"):
        EvalSuite.from_yaml(path)


def test_golden_example_suite_declares_every_case() -> None:
    suite = EvalSuite.from_yaml(str(EXAMPLES / "support-agent.yaml"))
    assert suite.require_failure_mode is True
    assert all(case.failure_mode is not None for case in suite.cases)


# --- Run time: provenance, escalation, refusal ---


def test_run_records_provenance_and_evaluator_mix() -> None:
    suite = EvalSuite(
        name="mix",
        cases=[
            _case(
                id="schema",
                failure_mode=FailureMode.STRUCTURAL_CONTRACT,
                evaluator=EvaluatorClass.DETERMINISTIC,
            ),
            _case(
                id="labeled",
                failure_mode=FailureMode.LABELED_TARGET,
                evaluator=EvaluatorClass.REFERENCE,
            ),
            _case(id="legacy"),
        ],
    )
    result = EvalRunner().run(suite, lambda _input: "the answer")
    by_id = {r.case_id: r for r in result.results}
    assert by_id["schema"].details["evaluator"] == "deterministic"
    assert by_id["schema"].details["evaluator_prescribed"] == "deterministic"
    assert by_id["labeled"].details["evaluator"] == "reference"
    assert by_id["labeled"].details["scorer"] == "deterministic"
    assert by_id["legacy"].details["failure_mode"] is None
    assert by_id["legacy"].details["evaluator"] is None
    assert by_id["labeled"].details["evaluator_matrix_version"] == 1
    # Undeclared cases are counted as undeclared, never folded into
    # the deterministic count the matrix actually checked.
    assert result.evaluator_mix() == {
        "deterministic": 1,
        "reference": 1,
        "undeclared": 1,
    }
    assert "undeclared=1" in result.summary()


def test_run_evaluates_and_records_escalation_conditions() -> None:
    suite = EvalSuite(
        name="escalation",
        cases=[
            _case(
                id="labeled",
                failure_mode=FailureMode.LABELED_TARGET,
                evaluator=EvaluatorClass.REFERENCE,
            )
        ],
    )
    result = EvalRunner().run(
        suite,
        lambda _input: "the answer",
        escalation_signals={
            "labeled": EscalationSignals(
                judge_validator_disagreement=True, policy_ambiguity=True
            )
        },
    )
    details = result.results[0].details
    assert details["escalations_evaluated"] == [
        EscalationCondition.JUDGE_VALIDATOR_DISAGREEMENT.value,
        EscalationCondition.POLICY_AMBIGUITY_DETECTED.value,
    ]
    assert details["escalations_triggered"] == [
        "judge_validator_disagreement",
        "policy_ambiguity_detected",
    ]
    # Heaviest triggered target wins: human over llm_judge.
    assert details["escalate_to"] == "human"


def test_unmeasured_variance_never_triggers_escalation() -> None:
    matrix = default_evaluator_matrix()
    outcome = matrix.evaluate_escalations(
        FailureMode.OPEN_ENDED_QUALITY, EscalationSignals()
    )
    assert outcome.triggered == ()
    assert outcome.escalate_to is None
    assert (
        EscalationCondition.JUDGE_SCORE_VARIANCE_ABOVE_BAND in outcome.evaluated
    )
    fired = matrix.evaluate_escalations(
        FailureMode.OPEN_ENDED_QUALITY,
        EscalationSignals(judge_score_variance=0.2),
    )
    assert fired.escalate_to is EvaluatorClass.HUMAN
    at_band = matrix.evaluate_escalations(
        FailureMode.OPEN_ENDED_QUALITY,
        EscalationSignals(judge_score_variance=0.15),
    )
    assert at_band.triggered == ()


def test_run_refuses_matrix_violation_before_calling_the_agent() -> None:
    suite = EvalSuite(
        name="violating",
        cases=[
            _case(
                failure_mode=FailureMode.STRUCTURAL_CONTRACT,
                evaluator=EvaluatorClass.REFERENCE,
            )
        ],
    )
    calls: list[str] = []

    def agent(prompt: str) -> str:
        calls.append(prompt)
        return "the answer"

    with pytest.raises(EvaluatorMatrixError, match="justification"):
        EvalRunner().run(suite, agent)
    assert calls == []


def test_run_refuses_to_grade_judge_or_human_cases_deterministically() -> None:
    suite = EvalSuite(
        name="judge-case",
        cases=[
            _case(
                failure_mode=FailureMode.OPEN_ENDED_QUALITY,
                evaluator=EvaluatorClass.LLM_JUDGE,
            )
        ],
    )
    with pytest.raises(EvaluatorMatrixError, match="no llm_judge transport"):
        EvalRunner().run(suite, lambda _input: "the answer")


def test_invalid_case_fields_are_refused_at_construction() -> None:
    with pytest.raises(TypeError, match="failure_mode"):
        _case(failure_mode="structural_contract")
    with pytest.raises(ValueError, match="justification"):
        _case(evaluator_justification="  ")
    with pytest.raises(ValueError, match="judge_score_variance"):
        EscalationSignals(judge_score_variance=-1.0)
