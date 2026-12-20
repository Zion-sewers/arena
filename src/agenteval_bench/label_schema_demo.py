"""Demo for the label-schema pre-gate (arena#82).

Scenarios, each asserted by name:
- overlapping price labels with concentrated confusion are a schema
  fault, model-side remediation on that pair is blocked, and a
  measured rerun target is owed after redesign;
- complete, disjoint labels with the same confusion volume are a
  model fault and fine-tuning is allowed;
- an incomplete label fails the audit by name;
- a post-redesign rerun that halves confusion passes its target,
  and a rerun with no evidence for the pair is UNKNOWN.
"""

from __future__ import annotations

from agenteval_bench.label_schema import (
    ConfusionObservation,
    FaultKind,
    LabelSchemaCase,
    LabelSpec,
    RemediationKind,
    RemediationRequest,
    Verdict,
    audit_case,
    check_remediation,
    render_summary,
    verify_rerun,
)


def _label(name: str, definition: str, positive: str, negative: str) -> LabelSpec:
    return LabelSpec(
        name=name,
        definition=definition,
        exclusivity_note=f"{name} excludes every sibling label on the same span",
        positive_examples=(positive,),
        negative_examples=(negative,),
        ambiguous_rules="when two labels fit, prefer the more specific span",
    )


def _check(name: str, condition: bool) -> None:
    print(f"  {'ok' if condition else 'FAIL'}: {name}")
    if not condition:
        raise SystemExit(f"label-schema demo failed: {name}")


def main() -> None:
    overlapping = LabelSchemaCase(
        schema_version="invoice-v1",
        labels=(
            _label(
                "TOTAL_PRICE",
                "total amount payable for the whole order including tax",
                "Total: 120.00",
                "Unit price: 10.00",
            ),
            _label(
                "PAYABLE_AMOUNT",
                "amount payable for the order including tax and shipping",
                "Amount due: 120.00",
                "Subtotal: 100.00",
            ),
            _label(
                "ORDER_ID",
                "unique identifier assigned to the purchase order",
                "Order #A-1042",
                "Invoice #INV-77",
            ),
        ),
        confusions=(
            ConfusionObservation("TOTAL_PRICE", "TOTAL_PRICE", 90),
            ConfusionObservation("PAYABLE_AMOUNT", "PAYABLE_AMOUNT", 80),
            ConfusionObservation("TOTAL_PRICE", "PAYABLE_AMOUNT", 14),
            ConfusionObservation("PAYABLE_AMOUNT", "TOTAL_PRICE", 10),
            ConfusionObservation("ORDER_ID", "ORDER_ID", 50),
        ),
    )
    report = audit_case(overlapping)
    print(render_summary(report))
    _check("overlapping schema fails the pre-gate", report.verdict is Verdict.FAIL)
    _check(
        "price pair is a schema fault",
        report.open_schema_fault_pairs == (("PAYABLE_AMOUNT", "TOTAL_PRICE"),),
    )
    blocked = check_remediation(
        report,
        RemediationRequest(
            RemediationKind.FINE_TUNING, "TOTAL_PRICE", "PAYABLE_AMOUNT"
        ),
    )
    _check("fine-tuning blocked on schema fault", not blocked.allowed)
    _check("rerun target owed", blocked.rerun_requirement is not None)
    requirement = report.rerun_requirements[0]
    _check("baseline is pooled confusion", requirement.baseline_count == 24)
    rerun = verify_rerun(
        requirement,
        (
            ConfusionObservation("TOTAL_PRICE", "TOTAL_PRICE", 180),
            ConfusionObservation("PAYABLE_AMOUNT", "PAYABLE_AMOUNT", 20),
            ConfusionObservation("TOTAL_PRICE", "PAYABLE_AMOUNT", 6),
            ConfusionObservation("PAYABLE_AMOUNT", "TOTAL_PRICE", 4),
        ),
    )
    _check("halved confusion passes rerun target", rerun.verdict is Verdict.PASS)
    empty_rerun = verify_rerun(requirement, ())
    _check("evidence-free rerun is unknown", empty_rerun.verdict is Verdict.UNKNOWN)

    disjoint = LabelSchemaCase(
        schema_version="invoice-v2",
        labels=(
            _label(
                "TOTAL_PRICE",
                "final sum charged after tax discounts and shipping",
                "Total: 120.00",
                "Unit price: 10.00",
            ),
            _label(
                "ORDER_ID",
                "unique identifier assigned to the purchase order",
                "Order #A-1042",
                "Invoice #INV-77",
            ),
        ),
        confusions=(
            ConfusionObservation("TOTAL_PRICE", "TOTAL_PRICE", 90),
            ConfusionObservation("ORDER_ID", "ORDER_ID", 80),
            ConfusionObservation("TOTAL_PRICE", "ORDER_ID", 12),
            ConfusionObservation("ORDER_ID", "TOTAL_PRICE", 9),
        ),
    )
    report = audit_case(disjoint)
    print(render_summary(report))
    _check("disjoint schema passes the pre-gate", report.verdict is Verdict.PASS)
    _check(
        "confusion routed to the model",
        report.clusters[0].fault is FaultKind.MODEL_FAULT,
    )
    allowed = check_remediation(
        report,
        RemediationRequest(RemediationKind.FINE_TUNING, "TOTAL_PRICE", "ORDER_ID"),
    )
    _check("fine-tuning allowed on model fault", allowed.allowed)

    incomplete = LabelSchemaCase(
        labels=(
            LabelSpec(name="SELLER_NAME", definition="name of the selling party"),
            _label(
                "SHIPPING_PROVIDER",
                "carrier company delivering the parcel",
                "Carrier: DHL",
                "Seller: Acme Ltd",
            ),
        ),
        confusions=(
            ConfusionObservation("SELLER_NAME", "SELLER_NAME", 40),
            ConfusionObservation("SELLER_NAME", "SHIPPING_PROVIDER", 8),
        ),
    )
    report = audit_case(incomplete)
    print(render_summary(report))
    _check("incomplete label fails the audit", report.verdict is Verdict.FAIL)
    _check(
        "missing fields named",
        "exclusivity_note" in report.label_findings[0].missing_fields,
    )

    print("label-schema demo: all scenarios hold")


if __name__ == "__main__":
    main()
