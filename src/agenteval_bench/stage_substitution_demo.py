"""Demo for stage-substitution honesty (arena#83).

Scenarios, each asserted by name:
- simulated OCR (dataset text substituted) with an end-to-end claim
  is rejected by the report generator, and the downstream NER score
  carries the stage_isolated flag;
- the same run with an honest stage-isolated claim passes, but its
  isolated score is refused as release-gate evidence;
- a fully executed run supports an end-to-end claim and release
  evidence;
- a manifest with a missing stage declaration fails at authoring.
"""

from __future__ import annotations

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


def _check(name: str, condition: bool) -> None:
    print(f"  {'ok' if condition else 'FAIL'}: {name}")
    if not condition:
        raise SystemExit(f"stage-substitution demo failed: {name}")


def _simulated_ocr_case(claim_kind: ClaimKind) -> RunCase:
    return RunCase(
        run_id="invoice-simulated-ocr",
        stages=(
            StageDeclaration(
                name="ocr",
                mode=StageMode.SUBSTITUTED,
                substitution="OCR substituted with dataset-provided text",
                substitution_kind=SubstitutionKind.GROUND_TRUTH,
            ),
            StageDeclaration(name="ner", mode=StageMode.EXECUTED),
        ),
        scores=(
            ScoreRecord(name="ner_labeled_f1", stage="ner", value=0.43),
        ),
        claims=(
            ReportClaim(
                name="automation_success",
                kind=claim_kind,
                score="ner_labeled_f1",
                text="automation success 0.43",
            ),
        ),
    )


def main() -> None:
    dishonest = _simulated_ocr_case(ClaimKind.END_TO_END)
    report = audit_run(dishonest)
    print(render_summary(report))
    _check("end-to-end claim from isolated run fails", report.verdict is Verdict.FAIL)
    _check(
        "downstream NER score is stage_isolated",
        report.scores[0].stage_isolated
        and report.scores[0].isolated_by == ("ocr",),
    )
    try:
        generate_report(dishonest)
    except StageSubstitutionError:
        _check("report generator rejects the claim", True)
    else:
        _check("report generator rejects the claim", False)

    honest = _simulated_ocr_case(ClaimKind.STAGE_ISOLATED)
    report = generate_report(honest)
    print(render_summary(report))
    _check("honest stage-isolated claim passes", report.verdict is Verdict.PASS)
    gate = check_release_gate(
        report, ReleaseGateEvidence(score_names=("ner_labeled_f1",))
    )
    _check("isolated score refused as release evidence", not gate.allowed)

    executed = RunCase(
        run_id="invoice-real-ocr",
        stages=(
            StageDeclaration(name="ocr", mode=StageMode.EXECUTED),
            StageDeclaration(name="ner", mode=StageMode.EXECUTED),
        ),
        scores=(ScoreRecord(name="ner_labeled_f1", stage="ner", value=0.31),),
        claims=(
            ReportClaim(
                name="automation_success",
                kind=ClaimKind.END_TO_END,
                score="ner_labeled_f1",
            ),
        ),
    )
    report = generate_report(executed)
    print(render_summary(report))
    _check("fully executed end-to-end claim passes", report.verdict is Verdict.PASS)
    _check("executed score is not isolated", not report.scores[0].stage_isolated)
    gate = check_release_gate(
        report, ReleaseGateEvidence(score_names=("ner_labeled_f1",))
    )
    _check("executed score allowed as release evidence", gate.allowed)

    try:
        case_from_json(
            '{"stages": [{"name": "ocr"},'
            ' {"name": "ner", "mode": "executed"}]}'
        )
    except StageSubstitutionError:
        _check("missing stage declaration fails at authoring", True)
    else:
        _check("missing stage declaration fails at authoring", False)

    print("stage-substitution demo: all scenarios hold")


if __name__ == "__main__":
    main()
