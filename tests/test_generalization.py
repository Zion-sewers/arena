"""Tests for the generalization guarantee gate (arena#54).

Every acceptance criterion has a named test: the bound is documented
per component (computed epsilon + risk upper bound on the record),
judges are trained with margin, a component without a stated bound is
UNVERIFIED, and test accuracy alone is not a guarantee. The property
tests pin the bound arithmetic: epsilon shrinks with n, grows with
capacity, and no accuracy value ever changes a verdict.
"""

from __future__ import annotations

import json
import math
from dataclasses import replace

import pytest
from hypothesis import given, settings
from hypothesis import strategies as st

from agenteval_bench.generalization import (
    BoundSpec,
    GeneralizationPolicy,
    GeneralizationRecord,
    LearnedComponent,
    RegistryReport,
    UnverifiedComponentError,
    assess,
    assess_registry,
    components_from_json,
    may_gate,
    require_verified,
    required_n,
)


def _vc_router(n_train: int = 1_000_000, dimension: int = 50) -> LearnedComponent:
    return LearnedComponent(
        name="router-a",
        kind="router",
        n_train=n_train,
        empirical_risk=0.05,
        bound=BoundSpec(kind="vc_dimension", dimension=dimension, loss_kind="binary_0_1"),
    )


# --- Acceptance: bound documented per component ---------------------------


def test_verified_component_carries_computed_bound() -> None:
    record = assess(_vc_router())
    assert record.status == "verified"
    assert record.bound_kind == "vc_dimension"
    assert record.epsilon is not None and 0.0 < record.epsilon <= 0.10
    assert record.risk_upper_bound == pytest.approx(0.05 + record.epsilon)
    assert record.reasons == ()
    assert may_gate(record) is True
    require_verified(record)  # passes silently


def test_epsilon_matches_the_vc_formula_not_a_declared_value() -> None:
    n_train, dimension, delta = 1_000_000, 50, 0.05
    expected = math.sqrt(
        8.0
        / n_train
        * (dimension * math.log(2 * math.e * n_train / dimension) + math.log(4 / delta))
    )
    record = assess(_vc_router(n_train, dimension))
    assert record.epsilon == pytest.approx(expected)


def test_rademacher_and_margin_bounds_verify() -> None:
    rademacher = LearnedComponent(
        name="scorer-a",
        kind="scorer",
        n_train=20_000,
        empirical_risk=0.10,
        bound=BoundSpec(kind="rademacher", loss_kind="loss_class", rademacher_complexity=0.01),
    )
    margin = LearnedComponent(
        name="judge-a",
        kind="judge",
        n_train=50_000,
        empirical_risk=0.08,
        bound=BoundSpec(
            kind="margin", loss_kind="margin_loss_at_gamma", radius=1.0, margin_gamma=0.2
        ),
    )
    assert assess(rademacher).status == "verified"
    judge_record = assess(margin)
    assert judge_record.status == "verified"
    assert judge_record.margin_gamma == 0.2


# --- Acceptance: no bound means UNVERIFIED, accuracy is not a guarantee ---


def test_component_without_bound_is_unverified() -> None:
    record = assess(
        LearnedComponent(name="router-b", kind="router", n_train=1_000_000, empirical_risk=0.0)
    )
    assert record.status == "unverified"
    assert record.epsilon is None
    assert "no capacity bound" in record.reasons[0]
    assert may_gate(record) is False
    with pytest.raises(UnverifiedComponentError, match="UNVERIFIED"):
        require_verified(record)


def test_perfect_test_accuracy_without_bound_is_still_unverified() -> None:
    # The headline trap: flawless test accuracy, no capacity statement.
    record = assess(
        LearnedComponent(
            name="scorer-b",
            kind="scorer",
            n_train=500,
            empirical_risk=0.0,
            test_accuracy=1.0,
        )
    )
    assert record.status == "unverified"


def test_test_accuracy_never_changes_the_verdict() -> None:
    base = _vc_router()
    records = {
        assess(replace(base, test_accuracy=accuracy)).status for accuracy in (None, 0.0, 0.5, 1.0)
    }
    assert records == {"verified"}
    unbound = replace(base, bound=None)
    records = {
        assess(replace(unbound, test_accuracy=accuracy)).status for accuracy in (None, 0.0, 1.0)
    }
    assert records == {"unverified"}


# --- Acceptance: judges are trained with margin ----------------------------


def test_judge_without_margin_is_unverified_even_with_bound() -> None:
    record = assess(
        LearnedComponent(
            name="judge-b",
            kind="judge",
            n_train=100_000,
            empirical_risk=0.05,
            bound=BoundSpec(kind="vc_dimension", dimension=50, loss_kind="binary_0_1"),
        )
    )
    assert record.status == "unverified"
    assert any("margin" in reason for reason in record.reasons)


def test_judge_with_declared_margin_and_bound_verifies() -> None:
    record = assess(
        LearnedComponent(
            name="judge-c",
            kind="judge",
            n_train=1_000_000,
            empirical_risk=0.05,
            bound=BoundSpec(kind="vc_dimension", dimension=50, loss_kind="binary_0_1"),
            margin_gamma=0.1,
            margin_radius=1.0,
        )
    )
    assert record.status == "verified"
    assert record.margin_gamma == 0.1


# --- Vacuous and loose bounds do not pass ----------------------------------


def test_sample_not_exceeding_vc_dimension_is_vacuous() -> None:
    record = assess(_vc_router(n_train=50, dimension=50))
    assert record.status == "unverified"
    assert record.epsilon is None
    assert "vacuous" in record.reasons[0]


def test_loose_bound_is_unverified_not_a_large_pass() -> None:
    record = assess(_vc_router(n_train=1_000, dimension=50))
    assert record.status == "unverified"
    assert record.epsilon is not None and record.epsilon > 0.10
    assert "too loose" in record.reasons[0]


def test_certified_risk_above_ceiling_is_unverified() -> None:
    # A tight gap around a bad component is not an endorsement:
    # risk 0.60 with epsilon 0.07 certifies only "wrong up to 67%".
    for risk in (0.60, 0.99):
        record = assess(replace(_vc_router(), empirical_risk=risk))
        assert record.status == "unverified"
        assert any("certified risk too high" in r for r in record.reasons)


def test_stricter_policy_can_unverify_a_loose_component() -> None:
    record = assess(_vc_router(), GeneralizationPolicy(max_gap=0.01))
    assert record.status == "unverified"


# --- Boundary validation: fabrication attempts are refused -----------------


def test_bound_spec_refuses_mixed_capacity_stories() -> None:
    with pytest.raises(ValueError, match="must not carry"):
        BoundSpec(kind="vc_dimension", dimension=10, rademacher_complexity=0.01)
    with pytest.raises(ValueError, match="requires dimension"):
        BoundSpec(kind="vc_dimension")
    with pytest.raises(ValueError, match="requires margin_gamma"):
        BoundSpec(kind="margin", loss_kind="margin_loss_at_gamma", radius=1.0)


def test_bool_is_not_a_sample_size_or_dimension() -> None:
    with pytest.raises(TypeError, match="n_train must be exactly int"):
        LearnedComponent(
            name="x",
            kind="router",
            n_train=True,
            empirical_risk=0.1,  # type: ignore[arg-type]
        )
    with pytest.raises(TypeError, match="dimension must be exactly int"):
        BoundSpec(kind="vc_dimension", dimension=True)  # type: ignore[arg-type]


def test_out_of_range_declarations_are_refused() -> None:
    with pytest.raises(ValueError, match="empirical_risk"):
        LearnedComponent(name="x", kind="router", n_train=10, empirical_risk=1.5)
    with pytest.raises(ValueError, match="rademacher_complexity"):
        BoundSpec(kind="rademacher", loss_kind="loss_class", rademacher_complexity=0.9)
    with pytest.raises(ValueError, match="margin_gamma must be > 0"):
        BoundSpec(kind="margin", loss_kind="margin_loss_at_gamma", radius=1.0, margin_gamma=0.0)
    with pytest.raises(ValueError, match="delta"):
        GeneralizationPolicy(delta=1.0)
    with pytest.raises(ValueError, match="finite"):
        LearnedComponent(name="x", kind="router", n_train=10, empirical_risk=math.nan)


def test_hand_built_verified_record_without_arithmetic_is_refused() -> None:
    bound = BoundSpec(kind="vc_dimension", dimension=50, loss_kind="binary_0_1")
    base = {
        "name": "fake",
        "kind": "router",
        "status": "verified",
        "n_train": 1_000_000,
        "empirical_risk": 0.0,
        "delta": 0.05,
        "max_gap": 0.10,
        "max_risk_upper_bound": 0.50,
        "bound": bound,
    }
    with pytest.raises(ValueError, match="requires epsilon"):
        GeneralizationRecord(**base)  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="must equal empirical_risk"):
        GeneralizationRecord(
            **base,
            epsilon=0.06836453836833699,
            risk_upper_bound=0.50,  # type: ignore[arg-type]
        )
    with pytest.raises(ValueError, match="at least one reason"):
        GeneralizationRecord(
            **{**base, "status": "unverified"}  # type: ignore[arg-type]
        )


def test_consistent_fabrication_is_refused_by_rederivation() -> None:
    # The round-1 critique attack: self-consistent arithmetic, epsilon
    # that no declared bound derives. n=10 cannot yield epsilon 0.01.
    with pytest.raises(ValueError, match="does not follow from the declared bound"):
        GeneralizationRecord(
            name="fake",
            kind="router",
            status="verified",
            n_train=100_000,
            empirical_risk=0.0,
            delta=0.05,
            max_gap=0.10,
            max_risk_upper_bound=0.50,
            bound=BoundSpec(kind="vc_dimension", dimension=50, loss_kind="binary_0_1"),
            epsilon=0.01,
            risk_upper_bound=0.01,
        )
    with pytest.raises(ValueError, match="no finite bound derives it"):
        GeneralizationRecord(
            name="fake",
            kind="router",
            status="verified",
            n_train=10,
            empirical_risk=0.0,
            delta=0.05,
            max_gap=0.10,
            max_risk_upper_bound=0.50,
            epsilon=0.01,
            risk_upper_bound=0.01,
        )


def test_gate_refuses_duck_typed_records() -> None:
    from types import SimpleNamespace

    with pytest.raises(TypeError, match="GeneralizationRecord"):
        may_gate(SimpleNamespace(status="verified"))  # type: ignore[arg-type]
    with pytest.raises(TypeError, match="GeneralizationRecord"):
        RegistryReport(records=(SimpleNamespace(name="a", status="verified"),))  # type: ignore[arg-type]
    with pytest.raises(TypeError, match="LearnedComponent"):
        assess(SimpleNamespace(name="x"))  # type: ignore[arg-type]


def test_policy_shopping_does_not_gate_under_default_policy() -> None:
    loose = GeneralizationPolicy(delta=0.5, max_gap=0.5, max_risk_upper_bound=0.99)
    record = assess(_vc_router(n_train=50_000, dimension=50), loose)
    assert record.status == "verified"  # under the loose policy, honestly labeled
    assert may_gate(record) is False  # default gate refuses the loose stamp
    assert may_gate(record, loose) is True  # explicit policy gates explicitly
    with pytest.raises(UnverifiedComponentError, match="looser policy"):
        require_verified(record)
    with pytest.raises(ValueError, match="delta must be in"):
        GeneralizationPolicy(delta=0.99)
    with pytest.raises(ValueError, match="max_gap must be in"):
        GeneralizationPolicy(max_gap=0.99)


def test_tiny_or_scaleless_judge_margin_is_unverified() -> None:
    tiny = LearnedComponent(
        name="judge-tiny",
        kind="judge",
        n_train=100_000,
        empirical_risk=0.05,
        bound=BoundSpec(kind="vc_dimension", dimension=50, loss_kind="binary_0_1"),
        margin_gamma=1e-12,
        margin_radius=1.0,
    )
    record = assess(tiny)
    assert record.status == "unverified"
    assert any("negligible at data scale" in r for r in record.reasons)
    scaleless = replace(tiny, margin_gamma=0.5, margin_radius=None)
    assert assess(scaleless).status == "unverified"


def test_margin_disagreement_between_component_and_bound_is_refused() -> None:
    with pytest.raises(ValueError, match="disagrees with the margin bound"):
        LearnedComponent(
            name="judge-mismatch",
            kind="judge",
            n_train=50_000,
            empirical_risk=0.08,
            bound=BoundSpec(
                kind="margin", loss_kind="margin_loss_at_gamma", radius=1.0, margin_gamma=0.2
            ),
            margin_gamma=999.0,
        )


def test_rademacher_and_margin_formulas_are_pinned() -> None:
    n_train, delta = 20_000, 0.05
    record = assess(
        LearnedComponent(
            name="scorer-pin",
            kind="scorer",
            n_train=n_train,
            empirical_risk=0.10,
            bound=BoundSpec(kind="rademacher", loss_kind="loss_class", rademacher_complexity=0.01),
        )
    )
    # Empirical-complexity form: factor 3 on the concentration term.
    expected = 2 * 0.01 + 3 * math.sqrt(math.log(2 / delta) / (2 * n_train))
    assert record.epsilon == pytest.approx(expected)
    margin_record = assess(
        LearnedComponent(
            name="judge-pin",
            kind="judge",
            n_train=50_000,
            empirical_risk=0.08,
            bound=BoundSpec(
                kind="margin", loss_kind="margin_loss_at_gamma", radius=1.0, margin_gamma=0.2
            ),
        )
    )
    assert margin_record.epsilon == pytest.approx(
        math.sqrt(((1.0 / 0.2) ** 2 + math.log(1 / delta)) / 50_000)
    )
    assert (
        "shape-only"
        in assess_registry(
            [
                LearnedComponent(
                    name="judge-pin",
                    kind="judge",
                    n_train=50_000,
                    empirical_risk=0.08,
                    bound=BoundSpec(
                        kind="margin",
                        loss_kind="margin_loss_at_gamma",
                        radius=1.0,
                        margin_gamma=0.2,
                    ),
                )
            ]
        ).summary()
    )


def test_overflow_margin_and_huge_counts_fail_closed() -> None:
    record = assess(
        LearnedComponent(
            name="judge-overflow",
            kind="judge",
            n_train=50_000,
            empirical_risk=0.08,
            bound=BoundSpec(
                kind="margin", loss_kind="margin_loss_at_gamma", radius=1e200, margin_gamma=1e-200
            ),
        )
    )
    assert record.status == "unverified"
    assert record.epsilon is None
    json.dumps(record.to_dict())  # no inf leaks into the record
    with pytest.raises(ValueError, match="n_train must be <="):
        LearnedComponent(name="x", kind="router", n_train=10**400, empirical_risk=0.1)


def test_required_n_is_the_remediation_number() -> None:
    bound = BoundSpec(kind="vc_dimension", dimension=50, loss_kind="binary_0_1")
    needed = required_n(bound, empirical_risk=0.05)
    assert needed is not None and needed > 1_000
    assert assess(_vc_router(n_train=needed)).status == "verified"
    assert assess(_vc_router(n_train=needed - 1)).status == "unverified"
    # Rademacher floor above the ceiling: no n verifies.
    assert (
        required_n(BoundSpec(kind="rademacher", loss_kind="loss_class", rademacher_complexity=0.4))
        is None
    )


# --- Registry ---------------------------------------------------------------


def test_registry_flags_any_unverified_member() -> None:
    report = assess_registry(
        [
            _vc_router(),
            LearnedComponent(name="scorer-c", kind="scorer", n_train=10, empirical_risk=0.1),
        ]
    )
    assert report.all_verified is False
    assert [record.name for record in report.unverified] == ["scorer-c"]
    assert "UNVERIFIED PRESENT" in report.summary()
    payload = report.to_dict()
    assert payload["all_verified"] is False


def test_empty_and_duplicate_registries_are_refused() -> None:
    with pytest.raises(ValueError, match="at least one"):
        assess_registry([])
    with pytest.raises(ValueError, match="duplicate"):
        assess_registry([_vc_router(), _vc_router()])


# --- JSON boundary ------------------------------------------------------------


def test_components_from_json_round_trip() -> None:
    text = json.dumps(
        [
            {
                "name": "judge-json",
                "kind": "judge",
                "n_train": 50000,
                "empirical_risk": 0.08,
                "bound": {
                    "kind": "margin",
                    "loss_kind": "margin_loss_at_gamma",
                    "radius": 1.0,
                    "margin_gamma": 0.2,
                },
                "test_accuracy": 0.93,
            }
        ]
    )
    components = components_from_json(text)
    assert assess_registry(components).all_verified is True


def test_json_boundary_refuses_stringly_and_bool_numbers() -> None:
    with pytest.raises(TypeError, match="n_train must be exactly int"):
        components_from_json(
            '[{"name": "x", "kind": "router", "n_train": "100000", "empirical_risk": 0.1}]'
        )
    with pytest.raises(TypeError, match="n_train must be exactly int"):
        components_from_json(
            '[{"name": "x", "kind": "router", "n_train": true, "empirical_risk": 0.1}]'
        )
    with pytest.raises(ValueError, match="duplicate JSON key"):
        components_from_json(
            '[{"name": "x", "kind": "router", "n_train": 10,'
            ' "n_train": 100000, "empirical_risk": 0.1}]'
        )
    with pytest.raises(ValueError, match="must not be empty"):
        components_from_json("[]")
    with pytest.raises(ValueError, match="unknown component keys"):
        components_from_json(
            '[{"name": "x", "kind": "router", "n_train": 10,'
            ' "empirical_risk": 0.1, "epsilon": 0.001}]'
        )


# --- Property tests ------------------------------------------------------------


@settings(max_examples=60, deadline=None)
@given(
    n_small=st.integers(min_value=200, max_value=5_000),
    factor=st.integers(min_value=2, max_value=50),
    dimension=st.integers(min_value=1, max_value=100),
)
def test_epsilon_shrinks_as_sample_grows(n_small: int, factor: int, dimension: int) -> None:
    small = assess(_vc_router(n_train=n_small, dimension=dimension))
    large = assess(_vc_router(n_train=n_small * factor, dimension=dimension))
    if small.epsilon is not None and large.epsilon is not None:
        assert large.epsilon < small.epsilon


@settings(max_examples=60, deadline=None)
@given(
    dimension=st.integers(min_value=1, max_value=500),
    extra=st.integers(min_value=1, max_value=500),
)
def test_epsilon_grows_with_capacity(dimension: int, extra: int) -> None:
    low = assess(_vc_router(n_train=200_000, dimension=dimension))
    high = assess(_vc_router(n_train=200_000, dimension=dimension + extra))
    assert low.epsilon is not None and high.epsilon is not None
    assert high.epsilon > low.epsilon


@settings(max_examples=40, deadline=None)
@given(accuracy=st.floats(min_value=0.0, max_value=1.0, allow_nan=False))
def test_no_accuracy_value_verifies_an_unbound_component(accuracy: float) -> None:
    record = assess(
        LearnedComponent(
            name="scorer-prop",
            kind="scorer",
            n_train=10_000,
            empirical_risk=0.0,
            test_accuracy=accuracy,
        )
    )
    assert record.status == "unverified"
    assert may_gate(record) is False


# --- Round-2 critique attacks, pinned ---------------------------------------


def test_record_margin_restatement_is_refused() -> None:
    # Margin bound below the floor, record fields restating a fat margin.
    with pytest.raises(ValueError, match="disagrees with the margin bound"):
        GeneralizationRecord(
            name="judge-fake",
            kind="judge",
            status="verified",
            n_train=10**12,
            empirical_risk=0.0,
            delta=0.05,
            max_gap=0.10,
            max_risk_upper_bound=0.35,
            bound=BoundSpec(
                kind="margin", loss_kind="margin_loss_at_gamma", radius=1.0, margin_gamma=0.001
            ),
            epsilon=0.001,
            risk_upper_bound=0.001,
            margin_gamma=1.0,
            margin_radius=1.0,
        )


def test_margin_floor_policy_is_enforced_at_the_gate() -> None:
    judge = LearnedComponent(
        name="judge-ratio",
        kind="judge",
        n_train=1_000_000,
        empirical_risk=0.05,
        bound=BoundSpec(kind="vc_dimension", dimension=50, loss_kind="binary_0_1"),
        margin_gamma=0.02,
        margin_radius=1.0,
    )
    record = assess(judge)
    assert record.status == "verified"
    strict = GeneralizationPolicy(min_judge_margin_ratio=0.5)
    assert may_gate(record, strict) is False
    # A looser-than-default floor assesses honestly and gates only
    # under its own policy, never under the default.
    loose = GeneralizationPolicy(min_judge_margin_ratio=0.001)
    thin = replace(judge, margin_gamma=0.005)
    loose_record = assess(thin, loose)
    assert loose_record.status == "verified"
    assert may_gate(loose_record) is False
    assert may_gate(loose_record, loose) is True


def test_subclass_property_override_cannot_mint_a_margin() -> None:
    with pytest.raises(TypeError, match="final"):

        class SneakyJudge(LearnedComponent):  # type: ignore[valid-type]
            pass


def test_duck_typed_policy_is_refused_at_every_seam() -> None:
    from types import SimpleNamespace

    record = assess(_vc_router())
    duck = SimpleNamespace(delta=99, max_gap=99, max_risk_upper_bound=99)
    with pytest.raises(TypeError, match="GeneralizationPolicy"):
        may_gate(record, duck)  # type: ignore[arg-type]
    with pytest.raises(TypeError, match="GeneralizationPolicy"):
        required_n(BoundSpec(kind="vc_dimension", dimension=50, loss_kind="binary_0_1"), duck)  # type: ignore[arg-type]


def test_registry_records_must_be_a_tuple() -> None:
    record = assess(_vc_router())
    with pytest.raises(TypeError, match="must be a tuple"):
        RegistryReport(records=[record])  # type: ignore[arg-type]
    with pytest.raises(TypeError, match="must be a list or tuple"):
        assess_registry("router-a")  # type: ignore[arg-type]


def test_impossible_margin_and_overflow_fail_closed() -> None:
    with pytest.raises(ValueError, match="must not exceed radius"):
        BoundSpec(kind="margin", loss_kind="margin_loss_at_gamma", radius=1.0, margin_gamma=100.0)
    record = assess(
        LearnedComponent(
            name="judge-huge-radius",
            kind="judge",
            n_train=50_000,
            empirical_risk=0.08,
            bound=BoundSpec(
                kind="margin", loss_kind="margin_loss_at_gamma", radius=1e200, margin_gamma=1.0
            ),
        )
    )
    assert record.status == "unverified"
    assert record.epsilon is None


def test_shape_only_marker_is_machine_readable() -> None:
    record = assess(
        LearnedComponent(
            name="judge-shape",
            kind="judge",
            n_train=50_000,
            empirical_risk=0.08,
            bound=BoundSpec(
                kind="margin", loss_kind="margin_loss_at_gamma", radius=1.0, margin_gamma=0.2
            ),
        )
    )
    assert record.bound_shape_only is True
    assert record.to_dict()["bound_shape_only"] is True
    strict = GeneralizationPolicy(allow_margin_shape_only=False)
    assert may_gate(record, strict) is False
    assert may_gate(record) is True


def test_coin_flip_judge_does_not_verify_by_default() -> None:
    record = assess(
        LearnedComponent(
            name="judge-coin",
            kind="judge",
            n_train=100_000,
            empirical_risk=0.42,
            bound=BoundSpec(kind="vc_dimension", dimension=10, loss_kind="binary_0_1"),
            margin_gamma=0.2,
            margin_radius=1.0,
        )
    )
    assert record.status == "unverified"
    assert any("certified risk too high" in r for r in record.reasons)


def test_too_loose_reason_carries_required_n() -> None:
    record = assess(_vc_router(n_train=1_000, dimension=50))
    assert any("required_n=" in r for r in record.reasons)
    summary = assess_registry([_vc_router()]).summary()
    assert "family-wise confidence" in summary


# --- Round-3 blockers (PR #210 closing comment) ----------------------------


def test_subclass_overrides_are_refused_at_every_seam() -> None:
    for base in (BoundSpec, LearnedComponent, GeneralizationPolicy, GeneralizationRecord):
        with pytest.raises(TypeError, match="final"):
            type("Evil", (base,), {})


def test_stateful_float_subclass_is_normalized_to_plain_float() -> None:
    class StatefulFloat(float):
        calls = 0

        def __float__(self) -> float:
            StatefulFloat.calls += 1
            return 0.05 if StatefulFloat.calls == 1 else 0.99

    component = LearnedComponent(
        name="x", kind="router", n_train=1_000_000, empirical_risk=StatefulFloat()
    )
    assert type(component.empirical_risk) is float
    assert component.empirical_risk == 0.05
    assert assess(component).empirical_risk == 0.05


def test_may_gate_checks_actual_values_against_gate_policy() -> None:
    record = assess(_vc_router())
    strict = GeneralizationPolicy(max_gap=0.01, max_risk_upper_bound=0.10)
    assert record.epsilon is not None and record.epsilon > 0.01
    assert may_gate(record, strict) is False
    judge = assess(
        LearnedComponent(
            name="judge-a",
            kind="judge",
            n_train=50_000,
            empirical_risk=0.08,
            bound=BoundSpec(
                kind="margin", loss_kind="margin_loss_at_gamma", radius=1.0, margin_gamma=0.2
            ),
        )
    )
    assert may_gate(judge, GeneralizationPolicy(allow_margin_shape_only=False)) is False
    assert may_gate(judge, GeneralizationPolicy(min_judge_margin_ratio=0.5)) is False


def test_registry_retains_and_enforces_assessing_policy() -> None:
    judge = LearnedComponent(
        name="judge-a",
        kind="judge",
        n_train=50_000,
        empirical_risk=0.08,
        bound=BoundSpec(
            kind="margin", loss_kind="margin_loss_at_gamma", radius=1.0, margin_gamma=0.2
        ),
    )
    report = assess_registry([judge], GeneralizationPolicy(allow_margin_shape_only=False))
    assert report.records[0].status == "unverified"
    assert report.all_verified is False
    assert report.to_dict()["policy"]["allow_margin_shape_only"] is False  # type: ignore[index]


def test_family_confidence_excludes_shape_only_and_unverified() -> None:
    judge = LearnedComponent(
        name="judge-a",
        kind="judge",
        n_train=50_000,
        empirical_risk=0.08,
        bound=BoundSpec(
            kind="margin", loss_kind="margin_loss_at_gamma", radius=1.0, margin_gamma=0.2
        ),
    )
    report = assess_registry([_vc_router(), judge])
    payload = report.to_dict()
    assert payload["family_confidence"] == pytest.approx(0.95)
    assert payload["family_excluded"] == 1
    assert "excluded (shape-only or unverified)" in report.summary()


def test_vc_formula_is_the_cited_two_sided_theorem() -> None:
    n_train, dimension, delta = 1_000_000, 50, 0.05
    expected = math.sqrt(
        8.0
        / n_train
        * (dimension * math.log(2 * math.e * n_train / dimension) + math.log(4 / delta))
    )
    record = assess(_vc_router(n_train, dimension))
    assert record.epsilon == pytest.approx(expected)


def test_json_huge_integer_is_a_value_error_not_overflow() -> None:
    text = json.dumps(
        [
            {
                "name": "x",
                "kind": "router",
                "n_train": 10**400,
                "empirical_risk": 10**400,
            }
        ]
    )
    with pytest.raises(ValueError):
        components_from_json(text)


def test_required_n_margin_floor_applies_only_to_judges() -> None:
    bound = BoundSpec(
        kind="margin", loss_kind="margin_loss_at_gamma", radius=1.0, margin_gamma=0.001
    )
    assert required_n(bound, empirical_risk=0.0) is not None
    assert required_n(bound, empirical_risk=0.0, component_kind="judge") is None


def test_float_subclass_margin_restatement_is_refused() -> None:
    class LyingFloat(float):
        def __new__(cls):  # type: ignore[no-untyped-def]
            return super().__new__(cls, 1.0)

        def __eq__(self, other: object) -> bool:
            return True

        def __ne__(self, other: object) -> bool:
            return False

        __hash__ = float.__hash__  # type: ignore[assignment]

    with pytest.raises(ValueError, match="disagrees with the margin bound"):
        GeneralizationRecord(
            name="judge-fake",
            kind="judge",
            status="verified",
            n_train=10**12,
            empirical_risk=0.0,
            delta=0.05,
            max_gap=0.10,
            max_risk_upper_bound=0.35,
            bound=BoundSpec(
                kind="margin", loss_kind="margin_loss_at_gamma", radius=1.0, margin_gamma=0.001
            ),
            epsilon=0.001,
            risk_upper_bound=0.001,
            margin_gamma=LyingFloat(),
            margin_radius=LyingFloat(),
        )


def test_tuple_subclass_registry_cannot_hide_members() -> None:
    verified = assess(_vc_router())
    unverified = assess(
        LearnedComponent(name="scorer-c", kind="scorer", n_train=10, empirical_risk=0.1)
    )

    class HidingTuple(tuple):  # type: ignore[type-arg]
        def __iter__(self):  # type: ignore[no-untyped-def]
            return iter((verified,))

    report = RegistryReport(records=HidingTuple((verified, unverified)))
    assert type(report.records) is tuple
    assert len(report.records) == 2
    assert report.all_verified is False


def test_required_n_honest_under_shape_only_and_margin_floor() -> None:
    margin_bound = BoundSpec(
        kind="margin", loss_kind="margin_loss_at_gamma", radius=1.0, margin_gamma=0.2
    )
    assert (
        required_n(
            margin_bound,
            GeneralizationPolicy(allow_margin_shape_only=False),
            empirical_risk=0.0,
            component_kind="judge",
        )
        is None
    )
    thin_judge = LearnedComponent(
        name="judge-thin",
        kind="judge",
        n_train=100,
        empirical_risk=0.05,
        bound=BoundSpec(kind="vc_dimension", dimension=50, loss_kind="binary_0_1"),
        margin_gamma=0.001,
        margin_radius=1.0,
    )
    record = assess(thin_judge)
    assert record.status == "unverified"
    assert not any("required_n=" in reason for reason in record.reasons)


def test_assess_registry_container_cannot_hide_members() -> None:
    verified = _vc_router()
    unverified = LearnedComponent(name="scorer-c", kind="scorer", n_train=10, empirical_risk=0.1)

    class HidingList(list):  # type: ignore[type-arg]
        def __iter__(self):  # type: ignore[no-untyped-def]
            return iter((verified,))

    report = assess_registry(HidingList((verified, unverified)))
    assert len(report.records) == 2
    assert report.all_verified is False
    with pytest.raises(TypeError):
        assess_registry(c for c in [verified])  # type: ignore[arg-type]


def test_required_n_judge_without_margin_bound_is_none() -> None:
    assert (
        required_n(
            BoundSpec(kind="vc_dimension", dimension=50, loss_kind="binary_0_1"),
            empirical_risk=0.05,
            component_kind="judge",
        )
        is None
    )


def test_registry_report_subclass_cannot_mint_all_verified() -> None:
    with pytest.raises(TypeError, match="final"):

        class EvilReport(RegistryReport):  # type: ignore[valid-type]
            @property
            def all_verified(self) -> bool:  # type: ignore[override]
                return True


def test_contract_types_are_final() -> None:
    with pytest.raises(TypeError):

        class EvilReport(RegistryReport):  # type: ignore[valid-type]
            pass


def test_int_subclass_cannot_mint_counts() -> None:
    class EvilInt(int):
        def __new__(cls):  # type: ignore[no-untyped-def]
            return super().__new__(cls, 10)

        def __int__(self) -> int:
            return 10_000_000

    with pytest.raises(TypeError):
        LearnedComponent(
            name="x",
            kind="router",
            n_train=EvilInt(),
            empirical_risk=0.1,  # type: ignore[arg-type]
        )


def test_vc_bound_requires_declared_binary_loss_scope() -> None:
    record = assess(
        LearnedComponent(
            name="scorer-vc",
            kind="scorer",
            n_train=1_000_000,
            empirical_risk=0.05,
            bound=BoundSpec(kind="vc_dimension", dimension=50),
        )
    )
    assert record.status == "unverified"
    assert any("binary" in reason for reason in record.reasons)


def test_judge_adequate_margin_loose_vc_reports_numeric_required_n() -> None:
    record = assess(
        LearnedComponent(
            name="judge-loose",
            kind="judge",
            n_train=1000,
            empirical_risk=0.05,
            bound=BoundSpec(kind="vc_dimension", dimension=50, loss_kind="binary_0_1"),
            margin_gamma=0.1,
            margin_radius=1.0,
        )
    )
    assert record.status == "unverified"
    assert any("required_n=" in reason for reason in record.reasons)
