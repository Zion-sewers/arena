"""Tests for the generalization guarantee gate (arena#54).

Every acceptance criterion has a named test: the bound is documented
per component (computed from sample size + capacity, never declared as
a number), judges are trained with margin, a learned component without
a stated bound is labelled UNVERIFIED, and test accuracy alone is not
a guarantee. The adversarial tests attack the gate the way a flattering
registry would: accuracy without capacity, capacity overwhelming n,
delta gaming, a bound measured on another distribution, and an audit
with nothing learned in it. Property tests pin monotonicity: more
sample never widens the bound, more capacity never narrows it, and the
required-sample-size inversion is exact.
"""

from __future__ import annotations

import json
import math
from pathlib import Path

import pytest
from hypothesis import given, settings
from hypothesis import strategies as st

from agenteval_bench.generalization import (
    AuditReport,
    BoundResult,
    CapacityDeclaration,
    LearnedComponent,
    UnverifiedComponentError,
    audit_components,
    bound_value,
    components_from_json,
    deviation,
    evaluate_component,
    load_components,
    require_verified,
    required_sample_size,
)
from agenteval_bench.generalization_demo import main as demo_main

DIST = "support-traces-2026-12"


def margin_judge(**overrides: object) -> LearnedComponent:
    fields: dict[str, object] = {
        "bound_kind": "margin",
        "sample_size": 4000,
        "delta": 0.05,
        "distribution": DIST,
        "evidence_ref": "train-run-fixture",
        "margin": 0.25,
        "empirical_margin_loss": 0.08,
        "rademacher": 0.012,
    }
    fields.update(overrides)
    return LearnedComponent(
        id="judge-1",
        kind="judge",
        learned=True,
        bound=CapacityDeclaration(**fields),  # type: ignore[arg-type]
    )


# --- acceptance: bound documented per component, computed not declared ---


def test_margin_judge_bound_is_computed_from_declaration() -> None:
    result = evaluate_component(margin_judge(), expected_distribution=DIST)
    assert result.status == "verified_bound"
    expected = 0.08 + 2 * 0.012 / 0.25 + 3 * math.sqrt(math.log(2 / 0.05) / (2 * 4000))
    assert result.bound_value == pytest.approx(expected)
    assert result.bound_kind == "margin"
    assert result.reasons == ()


def test_finite_class_router_bound_uses_sample_size_and_capacity() -> None:
    router = LearnedComponent(
        id="router-1",
        kind="router",
        learned=True,
        bound=CapacityDeclaration(
            bound_kind="finite_class",
            sample_size=20000,
            delta=0.05,
            distribution=DIST,
           evidence_ref="train-run-fixture",
            empirical_error=0.04,
            log_class_size=12.0,
        ),
    )
    result = evaluate_component(router, expected_distribution=DIST)
    assert result.status == "verified_bound"
    expected_dev = math.sqrt((12.0 + math.log(40.0)) / 40000.0)
    assert result.deviation == pytest.approx(expected_dev)
    assert result.bound_value == pytest.approx(0.04 + expected_dev)


def test_vc_scorer_bound() -> None:
    scorer = LearnedComponent(
        id="scorer-1",
        kind="scorer",
        learned=True,
        bound=CapacityDeclaration(
            bound_kind="vc",
            sample_size=50000,
            delta=0.01,
            distribution=DIST,
           evidence_ref="train-run-fixture",
            empirical_error=0.03,
            vc_dimension=40,
        ),
    )
    result = evaluate_component(scorer, expected_distribution=DIST)
    assert result.status == "verified_bound"
    assert result.bound_value is not None and result.bound_value < 0.2


# --- acceptance: judges trained with margin ---


def test_judge_without_margin_bound_is_unverified() -> None:
    judge = LearnedComponent(
        id="judge-1",
        kind="judge",
        learned=True,
        bound=CapacityDeclaration(
            bound_kind="finite_class",
            sample_size=10**7,
            delta=0.01,
            distribution=DIST,
           evidence_ref="train-run-fixture",
            empirical_error=0.0,
            log_class_size=1.0,
        ),
    )
    result = evaluate_component(judge, expected_distribution=DIST)
    assert result.status == "unverified"
    assert any("trained with margin" in r for r in result.reasons)
    # The flattering bound is still reported; it just does not gate.
    assert result.bound_value is not None and result.bound_value < 0.01


def test_zero_or_negative_margin_declaration_is_refused() -> None:
    with pytest.raises(ValueError, match="margin"):
        margin_judge(margin=0.0)
    with pytest.raises(ValueError, match="margin"):
        margin_judge(margin=-0.1)


def test_tiny_margin_makes_bound_vacuous() -> None:
    result = evaluate_component(margin_judge(margin=0.001), expected_distribution=DIST)
    assert result.status == "unverified"
    assert any("vacuous" in r for r in result.reasons)


# --- acceptance: no stated bound means UNVERIFIED; accuracy is not one ---


def test_learned_component_without_bound_is_unverified() -> None:
    result = evaluate_component(LearnedComponent("s", "scorer", learned=True))
    assert result.status == "unverified"
    assert result.bound_value is None
    assert any("UNVERIFIED" in r for r in result.reasons)


def test_test_accuracy_alone_is_not_a_guarantee() -> None:
    result = evaluate_component(
        LearnedComponent("s", "scorer", learned=True, test_accuracy=0.999)
    )
    assert result.status == "unverified"
    assert any("not a guarantee" in r for r in result.reasons)


def test_deterministic_component_is_not_learned_never_unverified() -> None:
    result = evaluate_component(LearnedComponent("exact", "scorer", learned=False))
    assert result.status == "not_learned"
    assert result.bound_value is None


# --- adversarial: vacuous, shifted, gamed, empty ---


def test_vacuous_bound_is_unverified_with_number_named() -> None:
    router = LearnedComponent(
        id="r",
        kind="router",
        learned=True,
        bound=CapacityDeclaration(
            bound_kind="finite_class",
            sample_size=10,
            delta=0.05,
            distribution=DIST,
           evidence_ref="train-run-fixture",
            empirical_error=0.0,
            log_class_size=100.0,
        ),
    )
    result = evaluate_component(router, expected_distribution=DIST)
    assert result.status == "unverified"
    assert result.bound_value is not None and result.bound_value >= 1.0
    assert any("vacuous bound" in r for r in result.reasons)


def test_vc_dimension_far_above_sample_size_is_unverified_not_a_crash() -> None:
    scorer = LearnedComponent(
        id="s",
        kind="scorer",
        learned=True,
        bound=CapacityDeclaration(
            bound_kind="vc",
            sample_size=5,
            delta=0.05,
            distribution=DIST,
           evidence_ref="train-run-fixture",
            empirical_error=0.0,
            vc_dimension=100000,
        ),
    )
    result = evaluate_component(scorer, expected_distribution=DIST)
    assert result.status == "unverified"
    json.dumps(result.to_dict())  # no Infinity leaks into the report


def test_bound_does_not_transfer_across_distributions() -> None:
    result = evaluate_component(margin_judge(), expected_distribution="other-2027")
    assert result.status == "unverified"
    assert any("does not transfer" in r for r in result.reasons)


def test_delta_gaming_is_refused() -> None:
    with pytest.raises(ValueError, match="delta"):
        margin_judge(delta=0.9)
    with pytest.raises(ValueError, match="delta"):
        margin_judge(delta=0.0)


def test_declaration_with_two_capacities_is_refused() -> None:
    with pytest.raises(ValueError, match="one bound, one capacity"):
        CapacityDeclaration(
            bound_kind="finite_class",
            sample_size=1000,
            delta=0.05,
            distribution=DIST,
           evidence_ref="train-run-fixture",
            empirical_error=0.1,
            log_class_size=3.0,
            vc_dimension=2,
        )


def test_missing_capacity_field_is_refused() -> None:
    with pytest.raises(ValueError, match="requires log_class_size"):
        CapacityDeclaration(
            bound_kind="finite_class",
            sample_size=1000,
            delta=0.05,
            distribution=DIST,
           evidence_ref="train-run-fixture",
            empirical_error=0.1,
        )


def test_empty_and_deterministic_only_audits_do_not_pass() -> None:
    assert not audit_components([], DIST).gate_passed
    only_det = audit_components([LearnedComponent("exact", "scorer", learned=False)], DIST)
    assert not only_det.gate_passed
    with pytest.raises(UnverifiedComponentError):
        require_verified(only_det)


def test_audit_gate_and_require_verified_name_the_holes() -> None:
    report = audit_components(
        [margin_judge(), LearnedComponent("bare", "scorer", learned=True)],
        expected_distribution=DIST,
    )
    assert not report.gate_passed
    assert [r.component_id for r in report.unverified] == ["bare"]
    with pytest.raises(UnverifiedComponentError, match="bare"):
        require_verified(report)
    passing = audit_components([margin_judge()], expected_distribution=DIST)
    assert passing.gate_passed
    require_verified(passing)


def test_audit_is_deterministic_and_accounts_once() -> None:
    components = [
        LearnedComponent("b", "scorer", learned=True),
        LearnedComponent("a", "scorer", learned=False),
    ]
    first = audit_components(components, DIST)
    assert first.to_dict() == audit_components(components, DIST).to_dict()
    assert [r.component_id for r in first.results] == ["a", "b"]
    with pytest.raises(ValueError, match="duplicate"):
        audit_components([components[0], components[0]], DIST)


def test_result_status_evidence_consistency() -> None:
    with pytest.raises(ValueError):
        BoundResult("x", "judge", "verified_bound", bound_value=1.5)
    with pytest.raises(ValueError):
        BoundResult("x", "judge", "unverified")
    with pytest.raises(ValueError):
        BoundResult("x", "scorer", "not_learned", bound_value=0.1)
    with pytest.raises(ValueError):
        AuditReport(
            results=(
                BoundResult("x", "scorer", "not_learned"),
                BoundResult("x", "scorer", "not_learned"),
            )
        )


# --- loader fails closed ---


def test_loader_round_trip_and_fail_closed() -> None:
    registry = {
        "components": [
            {
                "id": "judge-1",
                "kind": "judge",
                "learned": True,
                "bound": {
                    "bound_kind": "margin",
                    "sample_size": 4000,
                    "delta": 0.05,
                    "distribution": DIST,
        "evidence_ref": "train-run-fixture",
                    "margin": 0.25,
                    "empirical_margin_loss": 0.08,
                    "rademacher": 0.012,
                },
            },
            {"id": "exact", "kind": "scorer", "learned": False},
        ]
    }
    components = components_from_json(json.dumps(registry))
    assert audit_components(components, expected_distribution=DIST).gate_passed

    typo = json.loads(json.dumps(registry))
    typo["components"][0]["bound"]["sample_szie"] = 4000
    with pytest.raises(ValueError, match="unknown key"):
        load_components(typo)
    with pytest.raises(ValueError, match="duplicate"):
        load_components([registry["components"][1], registry["components"][1]])
    bool_n = json.loads(json.dumps(registry))
    bool_n["components"][0]["bound"]["sample_size"] = True
    with pytest.raises(TypeError):
        load_components(bool_n)


def test_example_registry_passes_on_its_distribution() -> None:
    path = (
        Path(__file__).resolve().parents[1]
        / "examples"
        / "generalization-registry.json"
    )
    components = components_from_json(path.read_text(encoding="utf-8"))
    assert audit_components(components, expected_distribution=DIST).gate_passed
    assert not audit_components(components, expected_distribution="shifted").gate_passed


def test_demo_main() -> None:
    assert demo_main() == 0


# --- required sample size ---


def test_required_sample_size_finite_class_exact() -> None:
    n = required_sample_size(
        "finite_class", 0.02, 0.05, log_class_size=12.0
    )
    decl = CapacityDeclaration(
        bound_kind="finite_class",
        sample_size=n,
        delta=0.05,
        distribution=DIST,
       evidence_ref="train-run-fixture",
        empirical_error=0.0,
        log_class_size=12.0,
    )
    assert deviation(decl) <= 0.02
    smaller = CapacityDeclaration(
        bound_kind="finite_class",
        sample_size=n - 1,
        delta=0.05,
        distribution=DIST,
       evidence_ref="train-run-fixture",
        empirical_error=0.0,
        log_class_size=12.0,
    )
    assert deviation(smaller) > 0.02


def test_required_sample_size_vc_and_margin_refusal() -> None:
    n = required_sample_size("vc", 0.05, 0.05, vc_dimension=40)
    decl = CapacityDeclaration(
        bound_kind="vc",
        sample_size=n,
        delta=0.05,
        distribution=DIST,
       evidence_ref="train-run-fixture",
        empirical_error=0.0,
        vc_dimension=40,
    )
    assert deviation(decl) <= 0.05
    with pytest.raises(ValueError, match="Rademacher"):
        required_sample_size("margin", 0.05, 0.05)


# --- properties ---


@given(
    n=st.integers(min_value=10, max_value=10**6),
    log_class=st.floats(min_value=0.0, max_value=50.0),
    delta=st.floats(min_value=0.001, max_value=0.4),
)
@settings(max_examples=60)
def test_property_more_sample_never_widens_more_capacity_never_narrows(
    n: int, log_class: float, delta: float
) -> None:
    base = CapacityDeclaration(
        bound_kind="finite_class",
        sample_size=n,
        delta=delta,
        distribution=DIST,
       evidence_ref="train-run-fixture",
        empirical_error=0.1,
        log_class_size=log_class,
    )
    more_sample = CapacityDeclaration(
        bound_kind="finite_class",
        sample_size=n * 4,
        delta=delta,
        distribution=DIST,
       evidence_ref="train-run-fixture",
        empirical_error=0.1,
        log_class_size=log_class,
    )
    more_capacity = CapacityDeclaration(
        bound_kind="finite_class",
        sample_size=n,
        delta=delta,
        distribution=DIST,
       evidence_ref="train-run-fixture",
        empirical_error=0.1,
        log_class_size=log_class + 10.0,
    )
    assert bound_value(more_sample) <= bound_value(base)
    assert bound_value(more_capacity) >= bound_value(base)


@given(
    target=st.floats(min_value=0.005, max_value=0.3),
    log_class=st.floats(min_value=0.0, max_value=30.0),
    delta=st.floats(min_value=0.001, max_value=0.4),
)
@settings(max_examples=60)
def test_property_required_sample_size_inversion_is_exact(
    target: float, log_class: float, delta: float
) -> None:
    n = required_sample_size(
        "finite_class", target, delta, log_class_size=log_class
    )
    decl = CapacityDeclaration(
        bound_kind="finite_class",
        sample_size=n,
        delta=delta,
        distribution=DIST,
       evidence_ref="train-run-fixture",
        empirical_error=0.0,
        log_class_size=log_class,
    )
    assert deviation(decl) <= target
    if n > 1:
        smaller = CapacityDeclaration(
            bound_kind="finite_class",
            sample_size=n - 1,
            delta=delta,
            distribution=DIST,
           evidence_ref="train-run-fixture",
            empirical_error=0.0,
            log_class_size=log_class,
        )
        assert deviation(smaller) > target


# --- critique regressions: VC regime, inventory, CLI, provenance ---


def test_vc_dimension_above_sample_size_never_verifies() -> None:
    # The deviation form is non-monotone in d once d > n: at n=1000,
    # d=5000 it would price deviation ~0.66 and flatter a class five
    # times the sample. n <= d must state no guarantee at any d.
    for d in (1000, 5000, 100000):
        scorer = LearnedComponent(
            id="s",
            kind="scorer",
            learned=True,
            bound=CapacityDeclaration(
                bound_kind="vc",
                sample_size=1000,
                delta=0.05,
                distribution=DIST,
                evidence_ref="train-run-fixture",
                empirical_error=0.0,
                vc_dimension=d,
            ),
        )
        result = evaluate_component(scorer, expected_distribution=DIST)
        assert result.status == "unverified", d


def test_declaration_without_evidence_ref_is_refused() -> None:
    with pytest.raises(ValueError, match="evidence_ref"):
        margin_judge(evidence_ref="")
    registry = {
        "components": [
            {
                "id": "judge-1",
                "kind": "judge",
                "learned": True,
                "bound": {
                    "bound_kind": "margin",
                    "sample_size": 4000,
                    "delta": 0.05,
                    "distribution": DIST,
                    "margin": 0.25,
                    "empirical_margin_loss": 0.08,
                    "rademacher": 0.012,
                },
            }
        ]
    }
    with pytest.raises(ValueError, match="evidence_ref"):
        load_components(registry)


def test_inventory_omission_relabel_and_drift_are_unverified() -> None:
    from agenteval_bench.generalization import audit_inventory

    inventory = {"judge-1": "judge", "exact": "scorer"}
    exact = LearnedComponent("exact", "scorer", learned=False)
    passing = audit_inventory([margin_judge(), exact], inventory, DIST)
    assert passing.gate_passed

    omitted = audit_inventory([exact], inventory, DIST)
    assert not omitted.gate_passed
    assert any(
        r.component_id == "judge-1" and "omission" in r.reasons[0]
        for r in omitted.unverified
    )

    relabelled = LearnedComponent(
        id="judge-1",
        kind="scorer",
        learned=True,
        bound=margin_judge().bound,
    )
    report = audit_inventory([relabelled, exact], inventory, DIST)
    assert not report.gate_passed
    assert any("relabelling" in reason for r in report.unverified for reason in r.reasons)

    fake_deterministic = LearnedComponent("judge-1", "judge", learned=False)
    report = audit_inventory([fake_deterministic, exact], inventory, DIST)
    assert not report.gate_passed

    drift = audit_inventory(
        [margin_judge(), exact, LearnedComponent("ghost", "scorer", learned=False)],
        inventory,
        DIST,
    )
    assert not drift.gate_passed
    assert any(r.component_id == "ghost" for r in drift.unverified)


def test_cli_exit_codes(tmp_path: Path) -> None:
    from agenteval_bench.generalization_cli import main as cli_main

    registry = tmp_path / "registry.json"
    registry.write_text(
        Path(__file__).resolve().parents[1]
        .joinpath("examples", "generalization-registry.json")
        .read_text(encoding="utf-8"),
        encoding="utf-8",
    )
    assert cli_main([str(registry), "--distribution", DIST]) == 0
    assert cli_main([str(registry), "--distribution", "shifted"]) == 2
    inventory = tmp_path / "inventory.json"
    inventory.write_text(
        json.dumps(
            {
                "margin-judge": "judge",
                "complexity-router": "router",
                "exact-match-scorer": "scorer",
                "unbound-judge": "judge",
            }
        ),
        encoding="utf-8",
    )
    assert (
        cli_main(
            [str(registry), "--distribution", DIST, "--inventory", str(inventory)]
        )
        == 2
    )
    broken = tmp_path / "broken.json"
    broken.write_text("{not json", encoding="utf-8")
    assert cli_main([str(broken), "--distribution", DIST]) == 1
