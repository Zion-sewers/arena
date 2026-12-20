"""Adversarial tests for the label-schema pre-gate (arena#82).

The failure mode under test: systematic label confusion read as
model weakness when the schema is at fault, and the inverse error of
blocking model remediation on a clean schema. Every routing claim is
pinned against a case that would flip it if the evidence changed.
"""

from __future__ import annotations

import json

import pytest

from agenteval_bench.label_schema import (
    AuditPolicy,
    ConfusionObservation,
    FaultKind,
    LabelSchemaCase,
    LabelSchemaError,
    LabelSpec,
    RemediationKind,
    RemediationRequest,
    Routing,
    Verdict,
    audit_case,
    case_from_json,
    check_remediation,
    definition_overlap,
    render_summary,
    verify_rerun,
)


def label(name, definition, positive=None, negative=None):
    return LabelSpec(
        name=name,
        definition=definition,
        exclusivity_note=f"{name} excludes sibling labels on the same span",
        positive_examples=(positive or f"{name} example",),
        negative_examples=(negative or f"not {name}",),
        ambiguous_rules="prefer the more specific span",
    )


TOTAL = label(
    "TOTAL_PRICE",
    "total amount payable for the whole order including tax",
    "Total: 120.00",
    "Unit price: 10.00",
)
PAYABLE = label(
    "PAYABLE_AMOUNT",
    "amount payable for the order including tax and shipping",
    "Amount due: 120.00",
    "Subtotal: 100.00",
)
ORDER = label(
    "ORDER_ID",
    "unique identifier assigned to the purchase order",
    "Order #A-1042",
    "Invoice #INV-77",
)


def confusion(gold, predicted, count):
    return ConfusionObservation(gold, predicted, count)


# Completeness: each required part, missing alone, fails by name.


@pytest.mark.parametrize(
    "kwargs,missing",
    [
        ({"definition": ""}, "definition"),
        ({"definition": "   "}, "definition"),
        ({"exclusivity_note": ""}, "exclusivity_note"),
        ({"positive_examples": ()}, "positive_examples"),
        ({"positive_examples": ("  ",)}, "positive_examples"),
        ({"negative_examples": ()}, "negative_examples"),
        ({"ambiguous_rules": ""}, "ambiguous_rules"),
    ],
)
def test_each_missing_part_is_named(kwargs, missing):
    spec = LabelSpec(
        name="X",
        definition=kwargs.get("definition", "a defined thing"),
        exclusivity_note=kwargs.get("exclusivity_note", "not Y"),
        positive_examples=kwargs.get("positive_examples", ("x",)),
        negative_examples=kwargs.get("negative_examples", ("y",)),
        ambiguous_rules=kwargs.get("ambiguous_rules", "prefer specific"),
    )
    assert spec.missing_fields() == (missing,)
    assert not spec.is_complete


def test_incomplete_label_fails_audit_even_without_confusion_on_it():
    case = LabelSchemaCase(
        labels=(LabelSpec(name="SELLER_NAME", definition="selling party"), ORDER),
        confusions=(confusion("ORDER_ID", "ORDER_ID", 10),),
    )
    report = audit_case(case)
    assert report.verdict is Verdict.FAIL
    assert report.complete_label_rate == 0.5


def test_complete_labels_and_correct_predictions_pass():
    case = LabelSchemaCase(
        labels=(TOTAL, ORDER),
        confusions=(
            confusion("TOTAL_PRICE", "TOTAL_PRICE", 90),
            confusion("ORDER_ID", "ORDER_ID", 80),
        ),
    )
    report = audit_case(case)
    assert report.verdict is Verdict.PASS
    assert report.clusters == ()
    assert report.complete_label_rate == 1.0


def test_no_confusion_evidence_is_unknown_not_pass():
    report = audit_case(LabelSchemaCase(labels=(TOTAL, ORDER)))
    assert report.verdict is Verdict.UNKNOWN


def test_empty_registry_is_unknown():
    report = audit_case(LabelSchemaCase(labels=()))
    assert report.verdict is Verdict.UNKNOWN
    assert report.complete_label_rate == 0.0


# Classification: schema fault vs model fault on the same volume.


def test_overlapping_definitions_are_schema_fault():
    case = LabelSchemaCase(
        labels=(TOTAL, PAYABLE),
        confusions=(
            confusion("TOTAL_PRICE", "PAYABLE_AMOUNT", 14),
            confusion("PAYABLE_AMOUNT", "TOTAL_PRICE", 10),
            confusion("TOTAL_PRICE", "TOTAL_PRICE", 90),
        ),
    )
    report = audit_case(case)
    assert report.verdict is Verdict.FAIL
    (cluster,) = report.clusters
    assert cluster.fault is FaultKind.SCHEMA_FAULT
    assert cluster.routing is Routing.SCHEMA_REDESIGN
    assert cluster.pooled_count == 24
    assert cluster.definition_overlap is not None
    assert cluster.definition_overlap >= 0.4


def test_disjoint_definitions_same_volume_are_model_fault():
    case = LabelSchemaCase(
        labels=(TOTAL, ORDER),
        confusions=(
            confusion("TOTAL_PRICE", "ORDER_ID", 14),
            confusion("ORDER_ID", "TOTAL_PRICE", 10),
            confusion("TOTAL_PRICE", "TOTAL_PRICE", 90),
        ),
    )
    report = audit_case(case)
    assert report.verdict is Verdict.PASS
    (cluster,) = report.clusters
    assert cluster.fault is FaultKind.MODEL_FAULT
    assert cluster.routing is Routing.MODEL_REMEDIATION


def test_shared_positive_example_is_schema_fault_despite_disjoint_text():
    first = label("A", "alpha bravo charlie", positive="same span")
    second = label("B", "delta echo foxtrot", positive="Same   Span")
    case = LabelSchemaCase(
        labels=(first, second),
        confusions=(confusion("A", "B", 5), confusion("A", "A", 50)),
    )
    (cluster,) = audit_case(case).clusters
    assert cluster.fault is FaultKind.SCHEMA_FAULT
    assert cluster.shared_positive_examples == ("same span",)


def test_positive_of_one_as_negative_of_other_is_not_overlap():
    first = label("A", "alpha bravo", positive="shared text", negative="other")
    second = label("B", "delta echo", positive="b text", negative="shared text")
    case = LabelSchemaCase(
        labels=(first, second),
        confusions=(confusion("A", "B", 5), confusion("A", "A", 50)),
    )
    (cluster,) = audit_case(case).clusters
    assert cluster.fault is FaultKind.MODEL_FAULT


def test_incomplete_label_in_cluster_is_schema_fault():
    incomplete = LabelSpec(name="VENDOR_NAME", definition="selling party name")
    seller = label("SELLER_NAME", "legal name of the merchant entity")
    case = LabelSchemaCase(
        labels=(incomplete, seller),
        confusions=(
            confusion("VENDOR_NAME", "SELLER_NAME", 9),
            confusion("SELLER_NAME", "SELLER_NAME", 40),
        ),
    )
    (cluster,) = audit_case(case).clusters
    assert cluster.fault is FaultKind.SCHEMA_FAULT
    assert cluster.incomplete_labels == ("VENDOR_NAME",)


def test_unregistered_predicted_label_is_schema_fault():
    case = LabelSchemaCase(
        labels=(TOTAL, ORDER),
        confusions=(
            confusion("TOTAL_PRICE", "ORDER_VALUE", 12),
            confusion("TOTAL_PRICE", "TOTAL_PRICE", 90),
        ),
    )
    report = audit_case(case)
    (cluster,) = report.clusters
    assert cluster.fault is FaultKind.SCHEMA_FAULT
    assert cluster.unregistered_labels == ("ORDER_VALUE",)
    assert cluster.definition_overlap is None


def test_small_cluster_is_unknown_not_model_fault():
    case = LabelSchemaCase(
        labels=(TOTAL, ORDER),
        confusions=(
            confusion("TOTAL_PRICE", "ORDER_ID", 2),
            confusion("TOTAL_PRICE", "TOTAL_PRICE", 90),
        ),
    )
    report = audit_case(case)
    (cluster,) = report.clusters
    assert cluster.fault is FaultKind.UNKNOWN
    assert cluster.routing is Routing.COLLECT_MORE_EVIDENCE
    assert report.verdict is Verdict.UNKNOWN


def test_min_cluster_count_boundary_classifies():
    case = LabelSchemaCase(
        labels=(TOTAL, ORDER),
        confusions=(
            confusion("TOTAL_PRICE", "ORDER_ID", 3),
            confusion("TOTAL_PRICE", "TOTAL_PRICE", 90),
        ),
    )
    (cluster,) = audit_case(case).clusters
    assert cluster.fault is FaultKind.MODEL_FAULT


def test_overlap_threshold_is_policy_not_constant():
    case = LabelSchemaCase(
        labels=(TOTAL, PAYABLE),
        confusions=(
            confusion("TOTAL_PRICE", "PAYABLE_AMOUNT", 14),
            confusion("TOTAL_PRICE", "TOTAL_PRICE", 90),
        ),
        policy=AuditPolicy(overlap_threshold=0.99),
    )
    (cluster,) = audit_case(case).clusters
    assert cluster.fault is FaultKind.MODEL_FAULT


def test_definition_overlap_unmeasured_without_content_tokens():
    empty = LabelSpec(name="A", definition="the a of")
    assert definition_overlap(empty, TOTAL) is None
    assert definition_overlap(TOTAL, TOTAL) == 1.0


def test_zero_count_confusion_forms_no_cluster():
    case = LabelSchemaCase(
        labels=(TOTAL, ORDER),
        confusions=(
            confusion("TOTAL_PRICE", "ORDER_ID", 0),
            confusion("TOTAL_PRICE", "TOTAL_PRICE", 10),
        ),
    )
    report = audit_case(case)
    assert report.clusters == ()
    assert report.verdict is Verdict.PASS


# Remediation gate: model-side blocked only on open schema faults.


def _schema_fault_report():
    return audit_case(
        LabelSchemaCase(
            labels=(TOTAL, PAYABLE, ORDER),
            confusions=(
                confusion("TOTAL_PRICE", "PAYABLE_AMOUNT", 14),
                confusion("PAYABLE_AMOUNT", "TOTAL_PRICE", 10),
                confusion("TOTAL_PRICE", "TOTAL_PRICE", 90),
                confusion("ORDER_ID", "ORDER_ID", 50),
            ),
        )
    )


@pytest.mark.parametrize(
    "kind", [RemediationKind.FINE_TUNING, RemediationKind.PROMPT_TUNING]
)
def test_model_side_remediation_blocked_on_schema_fault(kind):
    decision = check_remediation(
        _schema_fault_report(),
        RemediationRequest(kind, "PAYABLE_AMOUNT", "TOTAL_PRICE"),
    )
    assert not decision.allowed
    assert decision.rerun_requirement is not None


def test_schema_redesign_allowed_with_rerun_requirement():
    decision = check_remediation(
        _schema_fault_report(),
        RemediationRequest(
            RemediationKind.SCHEMA_REDESIGN, "TOTAL_PRICE", "PAYABLE_AMOUNT"
        ),
    )
    assert decision.allowed
    assert decision.rerun_requirement is not None
    assert decision.rerun_requirement.baseline_count == 24
    assert decision.rerun_requirement.target_max_count == 12.0


def test_model_side_allowed_on_unrelated_pair():
    decision = check_remediation(
        _schema_fault_report(),
        RemediationRequest(RemediationKind.FINE_TUNING, "TOTAL_PRICE", "ORDER_ID"),
    )
    assert decision.allowed


def test_model_side_blocked_on_unclassified_pair():
    report = audit_case(
        LabelSchemaCase(
            labels=(TOTAL, ORDER),
            confusions=(
                confusion("TOTAL_PRICE", "ORDER_ID", 1),
                confusion("TOTAL_PRICE", "TOTAL_PRICE", 90),
            ),
        )
    )
    decision = check_remediation(
        report,
        RemediationRequest(RemediationKind.PROMPT_TUNING, "TOTAL_PRICE", "ORDER_ID"),
    )
    assert not decision.allowed


# Measured rerun after redesign.


def test_rerun_passes_at_target_and_fails_above_it():
    requirement = _schema_fault_report().rerun_requirements[0]
    at_target = verify_rerun(
        requirement,
        (
            confusion("TOTAL_PRICE", "TOTAL_PRICE", 102),
            confusion("TOTAL_PRICE", "PAYABLE_AMOUNT", 12),
        ),
    )
    assert at_target.verdict is Verdict.PASS
    above = verify_rerun(
        requirement,
        (
            confusion("TOTAL_PRICE", "TOTAL_PRICE", 101),
            confusion("TOTAL_PRICE", "PAYABLE_AMOUNT", 13),
        ),
    )
    assert above.verdict is Verdict.FAIL


def test_rerun_without_pair_evidence_is_unknown():
    requirement = _schema_fault_report().rerun_requirements[0]
    result = verify_rerun(requirement, (confusion("ORDER_ID", "ORDER_ID", 50),))
    assert result.verdict is Verdict.UNKNOWN


def test_rerun_target_fraction_is_policy():
    report = audit_case(
        LabelSchemaCase(
            labels=(TOTAL, PAYABLE),
            confusions=(
                confusion("TOTAL_PRICE", "PAYABLE_AMOUNT", 20),
                confusion("TOTAL_PRICE", "TOTAL_PRICE", 90),
            ),
            policy=AuditPolicy(rerun_target_fraction=0.25),
        )
    )
    assert report.rerun_requirements[0].target_max_count == 5.0


# Strict JSON boundary.


def _case_json(**overrides):
    payload = {
        "schema_version": "invoice-v1",
        "labels": [
            {
                "name": "TOTAL_PRICE",
                "definition": "total amount payable for the whole order including tax",
                "exclusivity_note": "not PAYABLE_AMOUNT",
                "positive_examples": ["Total: 120.00"],
                "negative_examples": ["Unit price: 10.00"],
                "ambiguous_rules": "prefer the final charged sum",
            },
            {
                "name": "ORDER_ID",
                "definition": "unique identifier assigned to the purchase order",
                "exclusivity_note": "not TOTAL_PRICE",
                "positive_examples": ["Order #A-1042"],
                "negative_examples": ["Invoice #INV-77"],
                "ambiguous_rules": "prefer the order header value",
            },
        ],
        "confusions": [
            {"gold_label": "TOTAL_PRICE", "predicted_label": "TOTAL_PRICE",
             "count": 90},
            {"gold_label": "TOTAL_PRICE", "predicted_label": "ORDER_ID",
             "count": 6},
        ],
    }
    payload.update(overrides)
    return json.dumps(payload)


def test_json_round_trip_classifies():
    report = audit_case(case_from_json(_case_json()))
    assert report.verdict is Verdict.PASS
    assert report.clusters[0].fault is FaultKind.MODEL_FAULT
    assert report.to_dict()["schema_version"] == "invoice-v1"


@pytest.mark.parametrize(
    "text",
    [
        "not json",
        json.dumps({"labels": [], "surprise": 1}),
        json.dumps({"labels": [{"name": "A", "surprise": 1}]}),
        json.dumps({"labels": [{"definition": "no name"}]}),
        json.dumps({"labels": [{"name": 7}]}),
        json.dumps({"labels": [{"name": "A", "positive_examples": "x"}]}),
        json.dumps({"labels": [{"name": "A"}, {"name": "A"}]}),
        _case_json(confusions=[
            {"gold_label": "TOTAL_PRICE", "predicted_label": "ORDER_ID",
             "count": True},
        ]),
        _case_json(confusions=[
            {"gold_label": "TOTAL_PRICE", "predicted_label": "ORDER_ID",
             "count": -1},
        ]),
        _case_json(confusions=[
            {"gold_label": "TOTAL_PRICE", "predicted_label": "ORDER_ID",
             "count": 1},
            {"gold_label": "TOTAL_PRICE", "predicted_label": "ORDER_ID",
             "count": 2},
        ]),
        _case_json(policy={"overlap_threshold": 1.5}),
        _case_json(policy={"min_cluster_count": 0}),
        _case_json(policy={"unknown_knob": 1}),
    ],
)
def test_malformed_cases_refused(text):
    with pytest.raises(LabelSchemaError):
        case_from_json(text)


def test_render_summary_names_verdict_clusters_and_rerun():
    summary = render_summary(_schema_fault_report())
    assert "label-schema verdict: fail" in summary
    assert "CLUSTER PAYABLE_AMOUNT/TOTAL_PRICE: schema_fault" in summary
    assert "RERUN PAYABLE_AMOUNT/TOTAL_PRICE:" in summary


def test_rerun_zero_count_rows_are_unknown_not_pass():
    requirement = _schema_fault_report().rerun_requirements[0]
    result = verify_rerun(
        requirement, (confusion("TOTAL_PRICE", "TOTAL_PRICE", 0),)
    )
    assert result.verdict is Verdict.UNKNOWN


def test_rerun_shrunk_eval_is_unknown_not_pass():
    requirement = _schema_fault_report().rerun_requirements[0]
    assert requirement.baseline_pair_total == 114
    result = verify_rerun(
        requirement,
        (
            confusion("TOTAL_PRICE", "TOTAL_PRICE", 10),
            confusion("TOTAL_PRICE", "PAYABLE_AMOUNT", 1),
        ),
    )
    assert result.verdict is Verdict.UNKNOWN


def test_cluster_records_confusion_rate():
    report = _schema_fault_report()
    (cluster,) = report.clusters
    assert cluster.confusion_rate == pytest.approx(24 / 164)


def test_float_count_refused_at_python_boundary():
    with pytest.raises(LabelSchemaError):
        ConfusionObservation("A", "B", 1.5)  # type: ignore[arg-type]
