"""Adversarial tests for stage-substitution honesty (arena#83).

The failure mode under test: a substituted pipeline stage (simulated
OCR fed dataset text) producing a score that gets reported as an
end-to-end result or copied into release evidence. Every rule is
pinned against a case that would flip it if the declaration changed.
"""

from __future__ import annotations

import json
import math

import pytest

from agenteval_bench.stage_substitution import (
    ClaimKind,
    ReleaseGateEvidence,
    ReportClaim,
    RunCase,
    ScoreRecord,
    StageDeclaration,
    StageMode,
    StageSubstitutionError,
    SubstitutionKind,
    Verdict,
    audit_run,
    case_from_json,
    check_release_gate,
    generate_report,
    render_summary,
)


def executed(name, critical=True):
    return StageDeclaration(
        name=name, mode=StageMode.EXECUTED, critical_path=critical
    )


def substituted(name, critical=True):
    return StageDeclaration(
        name=name,
        mode=StageMode.SUBSTITUTED,
        substitution=f"{name} substituted with dataset-provided ground truth",
        substitution_kind=SubstitutionKind.GROUND_TRUTH,
        critical_path=critical,
    )


def case(claim_kind=ClaimKind.STAGE_ISOLATED, stages=None, scores=None):
    return RunCase(
        run_id="run-1",
        stages=stages or (substituted("ocr"), executed("ner")),
        scores=scores
        or (ScoreRecord(name="ner_f1", stage="ner", value=0.43),),
        claims=(
            ReportClaim(name="headline", kind=claim_kind, score="ner_f1"),
        ),
    )


# --- declaration is mandatory -------------------------------------------


def test_missing_mode_fails_at_authoring():
    with pytest.raises(StageSubstitutionError, match="missing mode"):
        case_from_json('{"stages": [{"name": "ocr"}]}')


def test_empty_manifest_fails():
    with pytest.raises(StageSubstitutionError, match="at least one"):
        RunCase(stages=())


def test_substituted_without_kind_fails():
    with pytest.raises(StageSubstitutionError, match="substitution_kind"):
        StageDeclaration(
            name="ocr",
            mode=StageMode.SUBSTITUTED,
            substitution="OCR substituted with dataset-provided text",
        )


@pytest.mark.parametrize(
    "vague", ["", "clean run", "simulated", "ground truth", "stub", "oracle"]
)
def test_vague_substitution_description_fails(vague):
    with pytest.raises(StageSubstitutionError, match="named precisely"):
        StageDeclaration(
            name="ocr",
            mode=StageMode.SUBSTITUTED,
            substitution=vague,
            substitution_kind=SubstitutionKind.ORACLE,
        )


def test_executed_stage_with_substitution_description_fails():
    with pytest.raises(StageSubstitutionError, match="must not carry"):
        StageDeclaration(
            name="ocr",
            mode=StageMode.EXECUTED,
            substitution="OCR substituted with dataset-provided text",
        )


def test_duplicate_stage_names_fail():
    with pytest.raises(StageSubstitutionError, match="duplicate stage"):
        RunCase(stages=(executed("ocr"), executed("ocr")))


def test_score_on_undeclared_stage_fails():
    with pytest.raises(StageSubstitutionError, match="undeclared stage"):
        case(scores=(ScoreRecord(name="x", stage="ghost", value=1.0),))


def test_claim_on_unrecorded_score_fails():
    with pytest.raises(StageSubstitutionError, match="unrecorded score"):
        RunCase(
            stages=(executed("ocr"),),
            claims=(
                ReportClaim(
                    name="c", kind=ClaimKind.END_TO_END, score="ghost"
                ),
            ),
        )


@pytest.mark.parametrize("bad", [True, math.nan, math.inf, "0.43"])
def test_non_finite_or_bool_score_value_fails(bad):
    with pytest.raises(StageSubstitutionError, match="finite"):
        ScoreRecord(name="x", stage="ocr", value=bad)


# --- end-to-end claim rejection and downstream flags --------------------


def test_end_to_end_claim_from_isolated_run_rejected():
    report = audit_run(case(claim_kind=ClaimKind.END_TO_END))
    assert report.verdict is Verdict.FAIL
    assert report.rejections[0].claim == "headline"
    assert "ocr" in report.rejections[0].reason
    assert report.accepted_claims == ()


def test_report_generator_raises_on_end_to_end_claim():
    with pytest.raises(StageSubstitutionError, match="rejected"):
        generate_report(case(claim_kind=ClaimKind.END_TO_END))


def test_honest_stage_isolated_claim_passes():
    report = generate_report(case())
    assert report.verdict is Verdict.PASS
    assert report.accepted_claims == ("headline",)
    assert report.is_stage_isolated


def test_downstream_score_flagged_with_isolating_stage():
    report = audit_run(case())
    finding = report.scores[0]
    assert finding.stage_isolated
    assert finding.isolated_by == ("ocr",)


def test_substituted_stage_own_score_flagged():
    report = audit_run(
        case(scores=(ScoreRecord(name="ner_f1", stage="ocr", value=1.0),))
    )
    assert report.scores[0].stage_isolated


def test_upstream_score_not_flagged_by_downstream_substitution():
    stages = (executed("ocr"), substituted("ner"))
    report = audit_run(
        case(
            stages=stages,
            scores=(ScoreRecord(name="ner_f1", stage="ocr", value=0.9),),
        )
    )
    assert not report.scores[0].stage_isolated
    assert report.scores[0].isolated_by == ()


def test_end_to_end_claim_rejected_even_when_substitution_is_downstream():
    # The claim is about the whole pipeline; a substituted stage
    # anywhere in it invalidates an end-to-end headline.
    stages = (executed("ocr"), substituted("ner"))
    report = audit_run(
        case(
            claim_kind=ClaimKind.END_TO_END,
            stages=stages,
            scores=(ScoreRecord(name="ner_f1", stage="ocr", value=0.9),),
        )
    )
    assert report.verdict is Verdict.FAIL


def test_fully_executed_run_supports_end_to_end_claim():
    stages = (executed("ocr"), executed("ner"))
    report = generate_report(case(claim_kind=ClaimKind.END_TO_END, stages=stages))
    assert report.verdict is Verdict.PASS
    assert not report.is_stage_isolated
    assert report.executed_stage_rate == 1.0


def test_executed_stage_rate_counts_declared_stages():
    report = audit_run(case())
    assert report.executed_stage_rate == 0.5


def test_no_scores_or_claims_is_unknown_never_pass():
    assert audit_run(RunCase(stages=(executed("ocr"),))).verdict is Verdict.UNKNOWN
    only_scores = RunCase(
        stages=(executed("ocr"),),
        scores=(ScoreRecord(name="s", stage="ocr", value=1.0),),
    )
    assert audit_run(only_scores).verdict is Verdict.UNKNOWN


# --- release-gate evidence ----------------------------------------------


def test_release_gate_rejects_isolated_critical_score():
    report = audit_run(case())
    decision = check_release_gate(
        report, ReleaseGateEvidence(score_names=("ner_f1",))
    )
    assert not decision.allowed
    assert decision.verdict is Verdict.FAIL
    assert decision.rejected_scores == ("ner_f1",)
    assert "stage_isolated" in decision.reason


def test_release_gate_allows_isolated_non_critical_score():
    stages = (substituted("ocr"), executed("ner", critical=False))
    report = audit_run(case(stages=stages))
    decision = check_release_gate(
        report, ReleaseGateEvidence(score_names=("ner_f1",))
    )
    assert decision.allowed


def test_release_gate_critical_override_rejects_non_critical_stage():
    stages = (substituted("ocr"), executed("ner", critical=False))
    report = audit_run(case(stages=stages))
    decision = check_release_gate(
        report,
        ReleaseGateEvidence(score_names=("ner_f1",)),
        critical_stages=("ocr", "ner"),
    )
    assert not decision.allowed


def test_release_gate_unknown_critical_stage_fails_closed():
    report = audit_run(case())
    decision = check_release_gate(
        report,
        ReleaseGateEvidence(score_names=("ner_f1",)),
        critical_stages=("ghost",),
    )
    assert not decision.allowed
    assert "undeclared" in decision.reason


def test_release_gate_empty_or_unknown_evidence_never_allowed():
    report = audit_run(case())
    empty = check_release_gate(report, ReleaseGateEvidence(score_names=()))
    assert not empty.allowed
    assert empty.verdict is Verdict.UNKNOWN
    unknown = check_release_gate(
        report, ReleaseGateEvidence(score_names=("ghost",))
    )
    assert not unknown.allowed
    assert unknown.rejected_scores == ("ghost",)


def test_release_gate_allows_fully_executed_evidence():
    stages = (executed("ocr"), executed("ner"))
    report = audit_run(case(claim_kind=ClaimKind.END_TO_END, stages=stages))
    decision = check_release_gate(
        report, ReleaseGateEvidence(score_names=("ner_f1",))
    )
    assert decision.allowed
    assert decision.verdict is Verdict.PASS


# --- strict JSON ----------------------------------------------------------


def test_case_from_json_round_trip():
    payload = {
        "run_id": "invoice-simulated-ocr",
        "stages": [
            {
                "name": "ocr",
                "mode": "substituted",
                "substitution": "OCR substituted with dataset-provided text",
                "substitution_kind": "ground_truth",
            },
            {"name": "ner", "mode": "executed"},
        ],
        "scores": [{"name": "ner_f1", "stage": "ner", "value": 0.43}],
        "claims": [
            {"name": "headline", "kind": "stage_isolated", "score": "ner_f1"}
        ],
    }
    parsed = case_from_json(json.dumps(payload))
    report = audit_run(parsed)
    assert report.verdict is Verdict.PASS
    assert report.scores[0].stage_isolated
    assert parsed.stages[0].critical_path is True


@pytest.mark.parametrize(
    "payload",
    [
        '{"stages": [{"name": "ocr", "mode": "ran"}]}',
        '{"stages": [{"name": "ocr", "mode": "executed", "extra": 1}]}',
        '{"stages": [{"name": "ocr", "mode": "executed"}], "bogus": 1}',
        (
            '{"stages": [{"name": "ocr", "mode": "executed",'
            ' "critical_path": "yes"}]}'
        ),
        (
            '{"stages": [{"name": "ocr", "mode": "executed"}],'
            ' "scores": [{"name": "s", "stage": "ocr", "value": true}]}'
        ),
        (
            '{"stages": [{"name": "ocr", "mode": "executed"}],'
            ' "scores": [{"name": "s", "stage": "ocr", "value": 1.0}],'
            ' "claims": [{"name": "c", "score": "s"}]}'
        ),
        "not json",
    ],
)
def test_case_from_json_rejects_malformed(payload):
    with pytest.raises(StageSubstitutionError):
        case_from_json(payload)


def test_render_summary_names_substitution_and_flag():
    summary = render_summary(audit_run(case()))
    assert "stage-substitution verdict: pass" in summary
    assert "STAGE ocr: substituted" in summary
    assert "stage_isolated" in summary


def test_report_to_dict_carries_flags():
    data = audit_run(case()).to_dict()
    assert data["stage_isolated_run"] is True
    assert data["scores"][0]["stage_isolated"] is True
    assert data["scores"][0]["isolated_by"] == ["ocr"]
    assert data["executed_stage_rate"] == 0.5
