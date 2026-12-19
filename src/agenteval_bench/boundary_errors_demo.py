"""Demo for boundary errors (arena#81): distribution, cell gates,
split robustness classes, and graceful degradation.

Scenarios, each asserted by name:
- clean extraction with one low-severity overextension passes;
- one truncated invoice number fails its critical cell gate even
  though aggregate F1 stays high;
- a semantic-preserving price collapse fails the critical drop
  budget while the same drop on a standard field passes;
- a confident invented price on information-destroying input is a
  hallucination failure, abstaining on the same input passes.
"""

from __future__ import annotations

from agenteval_bench.boundary_errors import (
    BoundaryCase,
    Condition,
    ErrorType,
    FieldSpec,
    PredictedSpan,
    Run,
    Span,
    Verdict,
    evaluate_case,
    render_summary,
)

FIELDS = (
    FieldSpec("invoice_number", critical=True),
    FieldSpec("price", critical=True),
    FieldSpec("product_name"),
)


def _spans(field_name: str, count: int, start: int = 0) -> tuple[Span, ...]:
    return tuple(
        Span(field_name, start + i * 20, start + i * 20 + 10) for i in range(count)
    )


def _preds(
    spans: tuple[Span, ...], confidence: float = 0.95
) -> tuple[PredictedSpan, ...]:
    return tuple(PredictedSpan(span, confidence) for span in spans)


def _exact_run(run_id: str, condition: Condition) -> Run:
    gold = _spans("invoice_number", 20) + _spans("price", 20, 1000) + _spans(
        "product_name", 20, 2000
    )
    return Run(run_id, condition, gold, _preds(gold))


def _check(name: str, condition: bool) -> None:
    print(f"  {'ok' if condition else 'FAIL'}: {name}")
    if not condition:
        raise SystemExit(f"boundary-errors demo failed: {name}")


def main() -> None:
    # Passing case: exact everywhere except one overextended product
    # name under semantic-preserving noise (low severity, in budget),
    # and abstention on information-destroying input.
    noisy = _exact_run("mild-blur", Condition.SEMANTIC_PRESERVING)
    noisy_preds = list(noisy.predicted)
    target = _spans("product_name", 20, 2000)[0]
    noisy_preds = [
        PredictedSpan(Span("product_name", target.start, target.end + 2), 0.9)
        if pred.span == target
        else pred
        for pred in noisy_preds
    ]
    destroyed_gold = _spans("invoice_number", 5) + _spans("price", 5, 1000)
    abstained = Run(
        "severe-crop",
        Condition.INFORMATION_DESTROYING,
        destroyed_gold,
        (),
    )
    passing = BoundaryCase(
        fields=FIELDS,
        runs=(
            _exact_run("clean", Condition.CLEAN),
            Run(noisy.run_id, noisy.condition, noisy.gold, tuple(noisy_preds)),
            abstained,
        ),
    )
    report = evaluate_case(passing)
    print(render_summary(report))
    _check("low-severity overextension passes", report.verdict is Verdict.PASS)
    _check(
        "distribution names the overextension",
        report.distribution["product_name"]["overextended"] == 1,
    )
    _check("abstention is graceful", not report.hallucinations)

    # Critical cell: one truncated invoice number in 20 gold spans
    # pooled over two runs is a 0.025 rate, over the 0.01 critical
    # budget, while F1 barely moves.
    truncated = _exact_run("truncated", Condition.CLEAN)
    first_invoice = _spans("invoice_number", 20)[0]
    truncated_preds = tuple(
        PredictedSpan(
            Span("invoice_number", first_invoice.start + 3, first_invoice.end), 0.9
        )
        if pred.span == first_invoice
        else pred
        for pred in truncated.predicted
    )
    critical = BoundaryCase(
        fields=FIELDS,
        runs=(
            Run(truncated.run_id, truncated.condition, truncated.gold, truncated_preds),
            _exact_run("mild-blur", Condition.SEMANTIC_PRESERVING),
        ),
    )
    report = evaluate_case(critical)
    print(render_summary(report))
    _check("truncated invoice number fails", report.verdict is Verdict.FAIL)
    _check(
        "failure is left truncation on invoice_number",
        any(
            failure.error_type is ErrorType.LEFT_TRUNCATION
            and failure.field == "invoice_number"
            for failure in report.failures
        ),
    )

    # Drop budget: price collapses under semantic-preserving noise.
    collapsed = _exact_run("skewed", Condition.SEMANTIC_PRESERVING)
    collapsed_preds = tuple(
        pred for pred in collapsed.predicted if pred.span.field != "price"
    )
    drop_case = BoundaryCase(
        fields=FIELDS,
        runs=(
            _exact_run("clean", Condition.CLEAN),
            Run(collapsed.run_id, collapsed.condition, collapsed.gold, collapsed_preds),
        ),
    )
    report = evaluate_case(drop_case)
    print(render_summary(report))
    _check("critical price drop fails", report.verdict is Verdict.FAIL)
    _check(
        "price drop is named",
        any(
            drop.field == "price" and drop.verdict is Verdict.FAIL
            for drop in report.drops
        ),
    )

    # Hallucination: confident invented price where input destroyed.
    invented = Run(
        "unreadable",
        Condition.INFORMATION_DESTROYING,
        _spans("price", 5, 1000),
        (PredictedSpan(Span("price", 5000, 5010), 0.99),),
    )
    hallucination_case = BoundaryCase(
        fields=FIELDS,
        runs=(
            _exact_run("clean", Condition.CLEAN),
            _exact_run("mild-blur", Condition.SEMANTIC_PRESERVING),
            invented,
        ),
    )
    report = evaluate_case(hallucination_case)
    print(render_summary(report))
    _check("confident hallucination fails", report.verdict is Verdict.FAIL)
    _check("hallucination is named", len(report.hallucinations) == 1)

    print("boundary-errors demo: all scenarios hold")


if __name__ == "__main__":
    main()
