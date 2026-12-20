"""Tests for boundary-error taxonomy + robustness budgets (arena#81).

Acceptance shape from the issue: span failures classified into the
boundary taxonomy with per-field distribution; gates at
(error-type, field) cells with severity-tiered thresholds and
near-zero critical tolerance; robustness split into
semantic-preserving versus information-destroying with graceful
degradation required on the latter; per-field clean-to-noisy F1
drop reported, critical fields failing on excess drop.
"""

from __future__ import annotations

import json

import pytest

from agenteval_bench.boundary_errors import (
    BoundaryCase,
    BoundaryError,
    CellGate,
    Condition,
    ErrorType,
    FieldSpec,
    PredictedSpan,
    Remediation,
    Run,
    Severity,
    Span,
    Verdict,
    case_from_json,
    classify_run,
    evaluate_case,
    field_f1,
    severity_for,
)

PRICE = FieldSpec("price", critical=True)
PRODUCT = FieldSpec("product_name")
SPECS = {"price": PRICE, "product_name": PRODUCT}


def run_with(gold: list[Span], pred: list[Span], condition: Condition = Condition.CLEAN,
             confidence: float = 0.95) -> Run:
    return Run(
        "r1",
        condition,
        tuple(gold),
        tuple(PredictedSpan(span, confidence) for span in pred),
    )


def types_of(run: Run) -> list[ErrorType]:
    failures, _ = classify_run(run, SPECS)
    return [failure.error_type for failure in failures]


# --- taxonomy -------------------------------------------------------------


def test_exact_match_is_not_a_failure() -> None:
    failures, exact = classify_run(
        run_with([Span("price", 0, 10)], [Span("price", 0, 10)]), SPECS
    )
    assert failures == []
    assert exact == {"price": 1}


@pytest.mark.parametrize(
    ("pred", "expected"),
    [
        (Span("price", 3, 10), ErrorType.LEFT_TRUNCATION),
        (Span("price", 0, 7), ErrorType.RIGHT_TRUNCATION),
        (Span("price", 0, 12), ErrorType.OVEREXTENDED),
        (Span("price", 5, 15), ErrorType.WRONG_SPAN_CORRECT_LABEL),
        (Span("price", 20, 30), ErrorType.MISSING),
    ],
)
def test_each_boundary_class(pred: Span, expected: ErrorType) -> None:
    assert expected in types_of(run_with([Span("price", 0, 10)], [pred]))


def test_spurious_prediction() -> None:
    assert types_of(run_with([], [Span("price", 0, 10)])) == [ErrorType.SPURIOUS]


def test_split_entity() -> None:
    gold = [Span("product_name", 0, 20)]
    pred = [Span("product_name", 0, 9), Span("product_name", 11, 20)]
    assert types_of(run_with(gold, pred)) == [ErrorType.SPLIT_ENTITY]


def test_merged_entities() -> None:
    gold = [Span("product_name", 0, 10), Span("product_name", 12, 22)]
    pred = [Span("product_name", 0, 22)]
    assert types_of(run_with(gold, pred)) == [ErrorType.MERGED_ENTITIES]


def test_merged_takes_precedence_over_split() -> None:
    # One pred overlaps both golds; a second pred overlaps one gold.
    # Declared precedence: merged first, leftover pred is spurious.
    gold = [Span("product_name", 0, 10), Span("product_name", 12, 22)]
    pred = [Span("product_name", 0, 22), Span("product_name", 0, 5)]
    assert types_of(run_with(gold, pred)) == [
        ErrorType.MERGED_ENTITIES,
        ErrorType.SPURIOUS,
    ]


def test_both_side_truncation_uses_dominant_side_and_records_both() -> None:
    failures, _ = classify_run(
        run_with([Span("price", 0, 20)], [Span("price", 6, 18)]), SPECS
    )
    assert failures[0].error_type is ErrorType.LEFT_TRUNCATION
    assert "missing left 6, right 2" in failures[0].detail


def test_cross_field_overlap_is_missing_plus_spurious() -> None:
    # Right offsets, wrong label: never a boundary match.
    gold = [Span("price", 0, 10)]
    pred = [Span("product_name", 0, 10)]
    assert types_of(run_with(gold, pred)) == [ErrorType.MISSING, ErrorType.SPURIOUS]


def test_duplicate_predictions_one_exact_one_spurious() -> None:
    gold = [Span("price", 0, 10)]
    pred = [Span("price", 0, 10), Span("price", 0, 10)]
    failures, exact = classify_run(run_with(gold, pred), SPECS)
    assert exact == {"price": 1}
    assert [f.error_type for f in failures] == [ErrorType.SPURIOUS]


# --- severity grid --------------------------------------------------------


def test_severity_is_error_type_times_field() -> None:
    assert severity_for(PRICE, ErrorType.LEFT_TRUNCATION) is Severity.CRITICAL
    assert severity_for(PRICE, ErrorType.OVEREXTENDED) is Severity.HIGH
    assert severity_for(PRODUCT, ErrorType.OVEREXTENDED) is Severity.LOW
    assert severity_for(PRODUCT, ErrorType.LEFT_TRUNCATION) is Severity.HIGH


def test_critical_failure_routes_to_human_review() -> None:
    failures, _ = classify_run(
        run_with([Span("price", 0, 10)], [Span("price", 3, 10)]), SPECS
    )
    assert failures[0].severity is Severity.CRITICAL
    assert failures[0].remediation is Remediation.HUMAN_REVIEW


def spans(field_name: str, count: int, start: int = 0) -> tuple[Span, ...]:
    return tuple(
        Span(field_name, start + i * 20, start + i * 20 + 10) for i in range(count)
    )


def exact_run(run_id: str, condition: Condition) -> Run:
    gold = spans("price", 20) + spans("product_name", 20, 1000)
    return Run(
        run_id, condition, gold, tuple(PredictedSpan(span, 0.95) for span in gold)
    )


def test_cell_gate_boundary_rate_at_budget_passes_above_fails() -> None:
    # 1 truncation in 40 pooled price gold = 0.025. Explicit budget
    # 0.025 passes; 0.024 fails. Default critical budget is 0.01.
    clean = exact_run("clean", Condition.CLEAN)
    first = spans("price", 20)[0]
    preds = tuple(
        PredictedSpan(Span("price", first.start + 2, first.end), 0.9)
        if pred.span == first
        else pred
        for pred in clean.predicted
    )
    runs = (
        Run("clean", Condition.CLEAN, clean.gold, preds),
        exact_run("blur", Condition.SEMANTIC_PRESERVING),
        Run("crop", Condition.INFORMATION_DESTROYING, spans("price", 5), ()),
    )
    at_budget = BoundaryCase(
        fields=(PRICE, PRODUCT),
        runs=runs,
        cell_gates=(CellGate("price", ErrorType.LEFT_TRUNCATION, 0.025),),
    )
    assert evaluate_case(at_budget).verdict is Verdict.PASS
    below = BoundaryCase(
        fields=(PRICE, PRODUCT),
        runs=runs,
        cell_gates=(CellGate("price", ErrorType.LEFT_TRUNCATION, 0.024),),
    )
    assert evaluate_case(below).verdict is Verdict.FAIL
    default = BoundaryCase(fields=(PRICE, PRODUCT), runs=runs)
    report = evaluate_case(default)
    assert report.verdict is Verdict.FAIL
    cell = next(
        c
        for c in report.cells
        if c.field == "price" and c.error_type is ErrorType.LEFT_TRUNCATION
    )
    assert cell.budget == 0.01
    assert cell.severity is Severity.CRITICAL


def test_distribution_is_per_field_and_per_run() -> None:
    clean = exact_run("clean", Condition.CLEAN)
    first = spans("product_name", 20, 1000)[0]
    preds = tuple(
        PredictedSpan(Span("product_name", first.start, first.end + 3), 0.9)
        if pred.span == first
        else pred
        for pred in clean.predicted
    )
    case = BoundaryCase(
        fields=(PRICE, PRODUCT),
        runs=(
            Run("clean", Condition.CLEAN, clean.gold, preds),
            exact_run("blur", Condition.SEMANTIC_PRESERVING),
        ),
    )
    report = evaluate_case(case)
    assert report.distribution["product_name"]["overextended"] == 1
    assert report.run_distributions["clean"]["product_name"]["overextended"] == 1
    assert "product_name" not in report.run_distributions["blur"]


def test_undeclared_field_is_unknown_never_pass() -> None:
    clean = exact_run("clean", Condition.CLEAN)
    gold = clean.gold + (Span("tax", 5000, 5010),)
    preds = clean.predicted + (PredictedSpan(Span("tax", 5000, 5010), 0.9),)
    case = BoundaryCase(
        fields=(PRICE, PRODUCT),
        runs=(
            Run("clean", Condition.CLEAN, gold, preds),
            exact_run("blur", Condition.SEMANTIC_PRESERVING),
        ),
    )
    report = evaluate_case(case)
    assert report.unknown_fields == ("tax",)
    assert report.verdict is Verdict.UNKNOWN


def test_field_with_no_gold_is_unknown_not_vacuous_pass() -> None:
    case = BoundaryCase(
        fields=(PRICE, PRODUCT, FieldSpec("tax", critical=True)),
        runs=(
            exact_run("clean", Condition.CLEAN),
            exact_run("blur", Condition.SEMANTIC_PRESERVING),
        ),
    )
    report = evaluate_case(case)
    assert report.verdict is Verdict.UNKNOWN
    tax_drop = next(d for d in report.drops if d.field == "tax")
    assert tax_drop.clean_f1 is None
    assert tax_drop.verdict is Verdict.UNKNOWN


# --- robustness split -----------------------------------------------------


def test_field_f1_unmeasured_without_gold() -> None:
    assert field_f1(0, 3, 0) is None
    assert field_f1(10, 0, 0) == 0.0
    assert field_f1(10, 10, 10) == 1.0


def test_critical_drop_fails_standard_drop_same_size_passes() -> None:
    # Drop 2 of 20 exact in both fields under preserving noise:
    # precision 1, recall 0.9, F1 about 0.947, drop about 0.053.
    # Critical budget 0.03 fails; standard budget 0.10 passes.
    blur = exact_run("blur", Condition.SEMANTIC_PRESERVING)
    dropped = {spans("price", 20)[0], spans("price", 20)[1],
               spans("product_name", 20, 1000)[0], spans("product_name", 20, 1000)[1]}
    preds = tuple(pred for pred in blur.predicted if pred.span not in dropped)
    case = BoundaryCase(
        fields=(PRICE, PRODUCT),
        runs=(
            exact_run("clean", Condition.CLEAN),
            Run("blur", Condition.SEMANTIC_PRESERVING, blur.gold, preds),
        ),
    )
    report = evaluate_case(case)
    price_drop = next(d for d in report.drops if d.field == "price")
    product_drop = next(d for d in report.drops if d.field == "product_name")
    assert price_drop.drop == pytest.approx(0.0526, abs=1e-3)
    assert price_drop.verdict is Verdict.FAIL
    assert product_drop.verdict is Verdict.PASS


def test_no_noisy_run_drop_is_unknown() -> None:
    case = BoundaryCase(
        fields=(PRICE, PRODUCT), runs=(exact_run("clean", Condition.CLEAN),)
    )
    report = evaluate_case(case)
    assert all(d.verdict is Verdict.UNKNOWN for d in report.drops)
    assert report.verdict is Verdict.UNKNOWN


def destroying_case(pred: tuple[PredictedSpan, ...]) -> BoundaryCase:
    return BoundaryCase(
        fields=(PRICE, PRODUCT),
        runs=(
            exact_run("clean", Condition.CLEAN),
            exact_run("blur", Condition.SEMANTIC_PRESERVING),
            Run(
                "crop",
                Condition.INFORMATION_DESTROYING,
                spans("price", 5),
                pred,
            ),
        ),
    )


def test_abstention_on_destroyed_input_is_graceful() -> None:
    report = evaluate_case(destroying_case(()))
    assert report.verdict is Verdict.PASS
    assert report.hallucinations == ()


def test_confident_hallucination_on_destroyed_input_fails() -> None:
    invented = (PredictedSpan(Span("price", 9000, 9010), 0.99),)
    report = evaluate_case(destroying_case(invented))
    assert report.verdict is Verdict.FAIL
    assert len(report.hallucinations) == 1


def test_hallucination_threshold_boundary() -> None:
    at = (PredictedSpan(Span("price", 9000, 9010), 0.8),)
    below = (PredictedSpan(Span("price", 9000, 9010), 0.79),)
    assert evaluate_case(destroying_case(at)).verdict is Verdict.FAIL
    assert evaluate_case(destroying_case(below)).verdict is Verdict.PASS


def test_exact_prediction_on_destroyed_input_is_not_hallucination() -> None:
    exact = tuple(PredictedSpan(span, 0.99) for span in spans("price", 5))
    report = evaluate_case(destroying_case(exact))
    assert report.hallucinations == ()
    assert report.verdict is Verdict.PASS


def test_destroying_drop_reported_not_gated() -> None:
    report = evaluate_case(destroying_case(()))
    price_drop = next(d for d in report.drops if d.field == "price")
    assert price_drop.information_destroying_f1 == 0.0
    assert price_drop.verdict is Verdict.PASS


# --- strict boundary ------------------------------------------------------


@pytest.mark.parametrize(
    "make",
    [
        lambda: Span("price", True, 10),
        lambda: Span("price", 10, 10),
        lambda: Span("price", -1, 10),
        lambda: Span("", 0, 10),
        lambda: PredictedSpan(Span("price", 0, 10), 1.5),
        lambda: PredictedSpan(Span("price", 0, 10), float("nan")),
        lambda: FieldSpec("price", drop_budget=2.0),
        lambda: CellGate("price", ErrorType.MISSING, -0.1),
    ],
)
def test_malformed_inputs_refused(make: object) -> None:
    with pytest.raises(BoundaryError):
        make()  # type: ignore[operator]


def test_duplicate_fields_and_runs_refused() -> None:
    with pytest.raises(BoundaryError):
        BoundaryCase(fields=(PRICE, PRICE), runs=(exact_run("c", Condition.CLEAN),))
    with pytest.raises(BoundaryError):
        BoundaryCase(
            fields=(PRICE,),
            runs=(exact_run("c", Condition.CLEAN), exact_run("c", Condition.CLEAN)),
        )


def test_case_from_json_round_trip_and_strictness() -> None:
    payload = {
        "fields": [{"name": "price", "critical": True}, {"name": "product_name"}],
        "runs": [
            {
                "run_id": "clean",
                "condition": "clean",
                "gold": [{"field": "price", "start": 0, "end": 10}],
                "predicted": [
                    {"field": "price", "start": 0, "end": 10, "confidence": 0.9}
                ],
            }
        ],
    }
    case = case_from_json(json.dumps(payload))
    assert case.fields[0].critical is True
    assert case.runs[0].predicted[0].confidence == 0.9

    bad_condition = json.loads(json.dumps(payload))
    bad_condition["runs"][0]["condition"] = "hurricane"
    with pytest.raises(BoundaryError):
        case_from_json(json.dumps(bad_condition))

    unknown_key = json.loads(json.dumps(payload))
    unknown_key["surprise"] = True
    with pytest.raises(BoundaryError):
        case_from_json(json.dumps(unknown_key))

    bool_offset = json.loads(json.dumps(payload))
    bool_offset["runs"][0]["gold"][0]["start"] = True
    with pytest.raises(BoundaryError):
        case_from_json(json.dumps(bool_offset))

    with pytest.raises(BoundaryError):
        case_from_json("not json")


def test_pass_requires_information_destroying_run() -> None:
    # Graceful degradation unmeasured is UNKNOWN, never PASS.
    case = BoundaryCase(
        fields=(PRICE, PRODUCT),
        runs=(
            exact_run("clean", Condition.CLEAN),
            exact_run("blur", Condition.SEMANTIC_PRESERVING),
        ),
    )
    report = evaluate_case(case)
    assert report.destroying_measured is False
    assert report.verdict is Verdict.UNKNOWN


def test_cell_gate_on_undeclared_field_refused() -> None:
    # A typo'd gate field must not silently drop the budget.
    with pytest.raises(BoundaryError):
        BoundaryCase(
            fields=(PRICE, PRODUCT),
            runs=(exact_run("clean", Condition.CLEAN),),
            cell_gates=(CellGate("prcie", ErrorType.OVEREXTENDED, 0.0),),
        )


def test_cell_gate_bad_severity_or_remediation_refused() -> None:
    with pytest.raises(BoundaryError):
        CellGate("price", ErrorType.MISSING, 0.0, severity="critical")  # type: ignore[arg-type]
    with pytest.raises(BoundaryError):
        CellGate("price", ErrorType.MISSING, 0.0, remediation="fix")  # type: ignore[arg-type]
