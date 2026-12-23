"""Comparison ledger + multiplicity control (arena#94).

Acceptance: 20 pure-noise configs planned and sealed before results,
K=20, winner refused after Bonferroni control with the uncorrected
best and corrected verdict named; a real 0.3-sigma effect in a
same-size ledger passes; K immutable once the campaign starts.
Around that: two-phase enforcement (no results before the seal, no
planning after it), unrecorded planned comparisons still count in K,
digest pin catches shrunken-K rebuilds, unregistered claims fail by
name, ties crown nobody, duplicate JSON keys and clone identities
are refused.
"""

from __future__ import annotations

import dataclasses
import json
import math
import random

import pytest
from hypothesis import given, settings
from hypothesis import strategies as st

from agenteval_bench.comparison_ledger import (
    ClaimReport,
    ComparisonKind,
    ComparisonLedger,
    ComparisonLedgerError,
    Finding,
    FindingKind,
    PlannedComparison,
    RecordedResult,
    Verdict,
    adjusted_p,
    case_from_json,
    evaluate_claim,
    one_sided_p,
    render_summary,
    required_delta,
)

SE = 0.1


def _plan(count: int = 20, alpha: float = 0.05) -> ComparisonLedger:
    ledger = ComparisonLedger(campaign_id="campaign-test", alpha=alpha)
    for index in range(count):
        ledger = ledger.register(
            PlannedComparison(
                entry_id=f"cfg-{index:02d}",
                config_id=f"cfg-{index:02d}",
                kind=ComparisonKind.CONFIG,
                variant="primary",
            )
        )
    return ledger


def _recorded(
    deltas: list[float], alpha: float = 0.05, se: float = SE
) -> ComparisonLedger:
    ledger = _plan(len(deltas), alpha=alpha).seal()
    for index, delta in enumerate(deltas):
        ledger = ledger.record(f"cfg-{index:02d}", delta, se)
    return ledger


def _noise_deltas() -> list[float]:
    # Seeded pure noise: every delta is a draw from N(0, SE), so no
    # config has a real effect. Seed 0 gives best delta 0.2404, raw
    # one-sided p 0.0081: an illusory winner uncorrected.
    rng = random.Random(0)
    return [rng.gauss(0.0, SE) for _ in range(20)]


def _eval(ledger: ComparisonLedger, claim: str) -> object:
    # Pinned evaluation: the campaign-start digest passed back.
    return evaluate_claim(ledger, claim, expected_digest=ledger.digest)


def _kinds(report: object) -> set[FindingKind]:
    return {f.kind for f in report.findings}  # type: ignore[attr-defined]


# --- acceptance: best-of-20 pure noise ------------------------------------


def test_twenty_noise_configs_register_k20_and_crown_nobody() -> None:
    deltas = _noise_deltas()
    plan = _plan()
    pinned = plan.digest
    ledger = _recorded(deltas)
    assert ledger.comparison_count == 20
    best_index = max(range(20), key=lambda i: deltas[i])
    best_id = f"cfg-{best_index:02d}"
    # The trap is real: uncorrected, the best of 20 noise draws is
    # "significant" at 0.05.
    assert one_sided_p(deltas[best_index], SE) < 0.05
    report = evaluate_claim(ledger, best_id, expected_digest=pinned)
    assert report.verdict is Verdict.FAIL
    assert _kinds(report) == {FindingKind.MULTIPLICITY_REFUSED}
    assert report.comparison_count == 20
    assert report.uncorrected_best_entry_id == best_id
    assert report.claimed_adjusted_p is not None
    assert report.claimed_adjusted_p > 0.05
    assert "K=20" in report.headline
    assert "K=20" in render_summary(report)
    # The refusal states what would have passed and carries its
    # assumptions in the artifact.
    assert report.required_delta_to_pass is not None
    assert report.required_delta_to_pass > deltas[best_index]
    assert any("off-ledger" in a for a in report.assumptions)


def test_real_point_three_sigma_effect_passes_same_size_ledger() -> None:
    # 0.3-sigma effect: delta 0.3, standard error 0.1, z=3, raw
    # p 0.00135. Bonferroni over K=20: adjusted p 0.027, under 0.05.
    deltas = _noise_deltas()[:19] + [0.3]
    ledger = _recorded(deltas)
    assert ledger.comparison_count == 20
    report = _eval(ledger, "cfg-19")
    assert report.verdict is Verdict.PASS
    assert _kinds(report) == {FindingKind.WINNER_CROWNED}
    assert report.claimed_adjusted_p == pytest.approx(20 * one_sided_p(0.3, SE))
    assert "K=20" in report.headline


# --- two-phase enforcement -------------------------------------------------


def test_results_cannot_exist_before_the_seal() -> None:
    plan = _plan()
    with pytest.raises(ComparisonLedgerError, match="not sealed"):
        plan.record("cfg-00", 0.5, SE)
    with pytest.raises(ComparisonLedgerError, match="before the seal"):
        ComparisonLedger(
            campaign_id="x",
            planned=plan.planned,
            results=(RecordedResult("cfg-00", 0.5, SE),),
            sealed=False,
        )


def test_planning_closes_at_the_seal() -> None:
    ledger = _recorded(_noise_deltas())
    with pytest.raises(ComparisonLedgerError, match="sealed"):
        ledger.register(
            PlannedComparison(
                entry_id="cfg-late",
                config_id="cfg-late",
                kind=ComparisonKind.CONFIG,
                variant="primary",
            )
        )
    assert ledger.comparison_count == 20


def test_unsealed_ledger_cannot_crown() -> None:
    report = evaluate_claim(_plan(), "cfg-00")
    assert report.verdict is Verdict.FAIL
    assert _kinds(report) == {FindingKind.LEDGER_NOT_SEALED}


def test_result_for_unplanned_entry_refused() -> None:
    ledger = _plan().seal()
    with pytest.raises(ComparisonLedgerError, match="unplanned"):
        ledger.record("cfg-never-planned", 0.9, SE)


def test_duplicate_result_refused() -> None:
    ledger = _plan().seal().record("cfg-00", 0.1, SE)
    with pytest.raises(ComparisonLedgerError, match="duplicate result"):
        ledger.record("cfg-00", 0.2, SE)


def test_unrecorded_planned_comparisons_still_count_in_k() -> None:
    # Winner-only reporting: record just the noise winner against
    # the full sealed plan. K stays 20 and the claim is refused.
    deltas = _noise_deltas()
    best_index = max(range(20), key=lambda i: deltas[i])
    best_id = f"cfg-{best_index:02d}"
    ledger = _plan().seal().record(best_id, deltas[best_index], SE)
    report = _eval(ledger, best_id)
    assert report.comparison_count == 20
    assert report.unrecorded_count == 19
    assert report.verdict is Verdict.FAIL
    assert _kinds(report) == {FindingKind.INCOMPLETE_RESULTS}


def test_planned_claim_without_result_fails_by_name() -> None:
    ledger = _plan().seal().record("cfg-00", 0.1, SE)
    report = _eval(ledger, "cfg-01")
    assert report.verdict is Verdict.FAIL
    assert _kinds(report) == {FindingKind.MISSING_RESULT}


# --- digest commitment -----------------------------------------------------


def test_digest_pin_catches_shrunken_k_rebuild() -> None:
    deltas = _noise_deltas()
    pinned = _plan().digest
    best_index = max(range(20), key=lambda i: deltas[i])
    best_id = f"cfg-{best_index:02d}"
    shrunk = (
        ComparisonLedger(campaign_id="campaign-test")
        .register(
            PlannedComparison(
                entry_id=best_id,
                config_id=best_id,
                kind=ComparisonKind.CONFIG,
                variant="primary",
            )
        )
        .seal()
        .record(best_id, deltas[best_index], SE)
    )
    # Unpinned, the K=1 rebuild fails as unpinned; pinned to the
    # campaign-start digest, it fails as a digest mismatch.
    unpinned = evaluate_claim(shrunk, best_id)
    assert unpinned.verdict is Verdict.FAIL
    assert _kinds(unpinned) == {FindingKind.UNPINNED_PLAN}
    report = evaluate_claim(shrunk, best_id, expected_digest=pinned)
    assert report.verdict is Verdict.FAIL
    assert _kinds(report) == {FindingKind.DIGEST_MISMATCH}


def test_digest_is_order_insensitive_and_result_free() -> None:
    plan = _plan()
    reversed_plan = ComparisonLedger(campaign_id="campaign-test")
    for entry in reversed(plan.planned):
        reversed_plan = reversed_plan.register(entry)
    assert reversed_plan.digest == plan.digest
    assert _recorded(_noise_deltas()).digest == plan.digest


def test_digest_changes_with_alpha_and_identity() -> None:
    plan = _plan()
    assert _plan(alpha=0.01).digest != plan.digest
    other = ComparisonLedger(campaign_id="campaign-test")
    for entry in plan.planned[:-1]:
        other = other.register(entry)
    other = other.register(
        PlannedComparison(
            entry_id="cfg-19",
            config_id="cfg-19",
            kind=ComparisonKind.SEED_REROLL,
            variant="seed-2",
        )
    )
    assert other.digest != plan.digest


def test_clone_identity_refused_seed_reroll_is_own_entry() -> None:
    ledger = ComparisonLedger(campaign_id="dup")
    ledger = ledger.register(
        PlannedComparison("a", "cfg-a", ComparisonKind.CONFIG, "primary")
    )
    with pytest.raises(ComparisonLedgerError, match="duplicate planned identity"):
        ledger.register(
            PlannedComparison("b", "cfg-a", ComparisonKind.CONFIG, "primary")
        )
    ledger = ledger.register(
        PlannedComparison("c", "cfg-a", ComparisonKind.SEED_REROLL, "seed-2")
    )
    assert ledger.comparison_count == 2


# --- claim discipline ------------------------------------------------------


def test_unregistered_claim_is_gate_failure() -> None:
    ledger = _recorded(_noise_deltas())
    report = _eval(ledger, "cfg-never-planned")
    assert report.verdict is Verdict.FAIL
    assert _kinds(report) == {FindingKind.UNREGISTERED_CLAIM}
    assert report.comparison_count == 20


def test_claiming_non_best_fails_even_if_significant() -> None:
    report = _eval(_recorded([0.4, 0.35]), "cfg-01")
    assert report.verdict is Verdict.FAIL
    assert _kinds(report) == {FindingKind.NOT_BEST}


def test_tie_for_best_crowns_nobody() -> None:
    report = _eval(_recorded([0.4, 0.4]), "cfg-00")
    assert report.verdict is Verdict.FAIL
    assert _kinds(report) == {FindingKind.TIE_FOR_BEST}


def test_best_not_significant_even_uncorrected() -> None:
    report = _eval(_recorded([0.05, -0.02]), "cfg-00")
    assert report.verdict is Verdict.FAIL
    assert _kinds(report) == {FindingKind.NOT_SIGNIFICANT}


def test_empty_ledger_is_unknown_never_vacuous_pass() -> None:
    ledger = ComparisonLedger(campaign_id="empty").seal()
    report = _eval(ledger, "cfg-00")
    assert report.verdict is Verdict.UNKNOWN
    assert _kinds(report) == {FindingKind.EMPTY_LEDGER}


def test_single_comparison_needs_no_correction_beyond_alpha() -> None:
    report = _eval(_recorded([0.2]), "cfg-00")
    assert report.verdict is Verdict.PASS
    assert report.claimed_adjusted_p == pytest.approx(one_sided_p(0.2, SE))


def test_heterogeneous_se_best_is_by_delta_and_bonferroni_refuses() -> None:
    # Best-by-delta with a large SE: raw p 0.0228 passes uncorrected,
    # Bonferroni over K=20 refuses. No FDR path exists to shop for.
    ledger = _plan().seal()
    for index in range(19):
        ledger = ledger.record(f"cfg-{index:02d}", 0.29, SE)
    ledger = ledger.record("cfg-19", 0.30, 0.15)
    report = _eval(ledger, "cfg-19")
    assert report.verdict is Verdict.FAIL
    assert _kinds(report) == {FindingKind.MULTIPLICITY_REFUSED}


# --- p-value derivation ----------------------------------------------------


def test_one_sided_p_known_values() -> None:
    assert one_sided_p(0.0, SE) == pytest.approx(0.5)
    assert one_sided_p(0.3, SE) == pytest.approx(0.0013499, abs=1e-6)
    assert 0.0 < one_sided_p(2.0, SE) < 1e-80
    assert one_sided_p(-0.3, SE) > 0.99


def test_required_delta_inverts_the_gate() -> None:
    needed = required_delta(SE, 0.05, 20)
    assert adjusted_p(one_sided_p(needed, SE), 20) == pytest.approx(
        0.05, abs=1e-9
    )
    assert needed > 0.24  # the noise winner would not have passed


def test_large_delta_huge_standard_error_is_not_significant() -> None:
    ledger = _plan(2).seal()
    ledger = ledger.record("cfg-00", 10.0, 100.0)
    ledger = ledger.record("cfg-01", 0.0, SE)
    report = _eval(ledger, "cfg-00")
    assert report.verdict is Verdict.FAIL
    assert _kinds(report) == {FindingKind.NOT_SIGNIFICANT}


# --- boundary validation ---------------------------------------------------


@pytest.mark.parametrize(
    "kwargs",
    [
        {"entry_id": "", "delta": 0.1, "standard_error": SE},
        {"entry_id": "a\nforged PASS", "delta": 0.1, "standard_error": SE},
        {"entry_id": "a", "delta": math.nan, "standard_error": SE},
        {"entry_id": "a", "delta": math.inf, "standard_error": SE},
        {"entry_id": "a", "delta": True, "standard_error": SE},
        {"entry_id": "a", "delta": 10**400, "standard_error": SE},
        {"entry_id": "a", "delta": 0.1, "standard_error": 0.0},
        {"entry_id": "a", "delta": 0.1, "standard_error": -0.1},
        {"entry_id": "a", "delta": 0.1, "standard_error": math.nan},
    ],
)
def test_result_boundary_refusals(kwargs: dict[str, object]) -> None:
    with pytest.raises(ComparisonLedgerError):
        RecordedResult(**kwargs)  # type: ignore[arg-type]


@pytest.mark.parametrize("alpha", [0.0, 1.0, -0.05, 1.5, math.nan, True])
def test_alpha_boundary_refusals(alpha: float) -> None:
    with pytest.raises(ComparisonLedgerError):
        ComparisonLedger(campaign_id="x", alpha=alpha)


def test_stringly_typed_kind_refused() -> None:
    with pytest.raises(ComparisonLedgerError):
        PlannedComparison("a", "c", "config", "primary")  # type: ignore[arg-type]


# --- JSON case -------------------------------------------------------------


def _case_dict() -> dict[str, object]:
    deltas = _noise_deltas()[:19] + [0.3]
    return {
        "campaign_id": "recorded",
        "alpha": 0.05,
        "planned": [
            {
                "entry_id": f"cfg-{index:02d}",
                "config_id": f"cfg-{index:02d}",
                "kind": "config",
                "variant": "primary",
            }
            for index in range(20)
        ],
        "results": [
            {
                "entry_id": f"cfg-{index:02d}",
                "delta": delta,
                "standard_error": SE,
            }
            for index, delta in enumerate(deltas)
        ],
        "claimed_entry_id": "cfg-19",
    }


def test_case_from_json_round_trip_crowns_real_effect() -> None:
    case = case_from_json(json.dumps(_case_dict()))
    assert case.ledger.sealed
    assert case.ledger.comparison_count == 20
    report = evaluate_claim(
        case.ledger,
        case.claimed_entry_id,
        expected_digest=case.ledger.digest,
    )
    assert report.verdict is Verdict.PASS
    assert report.digest_pinned
    assert "K=20" in str(report.to_dict()["headline"])


def test_case_from_json_digest_pin_mismatch_refuses() -> None:
    case = case_from_json(json.dumps(_case_dict()))
    report = evaluate_claim(
        case.ledger, case.claimed_entry_id, expected_digest="0" * 64
    )
    assert report.verdict is Verdict.FAIL
    assert _kinds(report) == {FindingKind.DIGEST_MISMATCH}


def test_unpinned_claim_cannot_pass() -> None:
    ledger = _recorded(_noise_deltas()[:19] + [0.3])
    report = evaluate_claim(ledger, "cfg-19")
    assert report.verdict is Verdict.FAIL
    assert _kinds(report) == {FindingKind.UNPINNED_PLAN}
    assert not report.digest_pinned


def test_case_carried_digest_is_refused_as_unknown_key() -> None:
    # A pin stored beside the plan it pins is self-attestation.
    case_dict = _case_dict()
    case_dict["expected_digest"] = "0" * 64
    with pytest.raises(ComparisonLedgerError, match="unknown keys"):
        case_from_json(json.dumps(case_dict))


def test_incomplete_results_cannot_crown() -> None:
    ledger = _plan().seal().record("cfg-00", 0.5, SE)
    report = _eval(ledger, "cfg-00")
    assert report.verdict is Verdict.FAIL
    assert _kinds(report) == {FindingKind.INCOMPLETE_RESULTS}
    assert "1 recorded of K=20" in report.headline


def test_alpha_ceiling_and_headline_carries_alpha() -> None:
    with pytest.raises(ComparisonLedgerError, match="alpha"):
        ComparisonLedger(campaign_id="x", alpha=0.99)
    report = _eval(_recorded([0.3]), "cfg-00")
    assert "alpha=0.05" in report.headline


def test_tiny_alpha_required_delta_does_not_crash() -> None:
    ledger = _recorded([0.3], alpha=1e-17)
    report = _eval(ledger, "cfg-00")
    assert report.required_delta_to_pass is not None
    assert report.required_delta_to_pass > 0.3


def test_plan_from_json_phase_one() -> None:
    from agenteval_bench.comparison_ledger import plan_from_json

    plan = {
        "campaign_id": "phase-one",
        "alpha": 0.05,
        "planned": _case_dict()["planned"],
    }
    ledger = plan_from_json(json.dumps(plan))
    assert ledger.sealed
    assert ledger.comparison_count == 20
    same = plan_from_json(
        json.dumps({**plan, "campaign_id": "campaign-test"})
    )
    assert same.digest == _plan().digest
    assert ledger.digest != same.digest
    with pytest.raises(ComparisonLedgerError, match="K=0"):
        plan_from_json(json.dumps({**plan, "planned": []}))
    with pytest.raises(ComparisonLedgerError, match="unknown keys"):
        plan_from_json(json.dumps({**plan, "results": []}))


@pytest.mark.parametrize(
    "mutate",
    [
        lambda d: d.update({"surprise": 1}),
        lambda d: d["results"][0].update({"p_value": 0.001}),
        lambda d: d.pop("alpha"),
        lambda d: d["planned"][0].pop("kind"),
        lambda d: d["planned"][0].pop("variant"),
        lambda d: d["planned"][0].update({"kind": "vibes"}),
        lambda d: d["results"][0].update({"delta": True}),
        lambda d: d["results"][0].pop("standard_error"),
        lambda d: d.pop("claimed_entry_id"),
        lambda d: d.update({"planned": {"cfg": 1}}),
        lambda d: d["planned"].append(dict(d["planned"][0])),
        lambda d: d["results"].append(
            {"entry_id": "cfg-ghost", "delta": 0.9, "standard_error": SE}
        ),
    ],
)
def test_case_from_json_refusals(mutate: object) -> None:
    case = _case_dict()
    mutate(case)  # type: ignore[operator]
    with pytest.raises(ComparisonLedgerError):
        case_from_json(json.dumps(case))


def test_case_from_json_rejects_duplicate_keys() -> None:
    # A first planned block of K=20 and a second with only the winner
    # must not parse last-wins as K=1.
    text = (
        '{"campaign_id": "x", "alpha": 0.05, "planned": [], '
        '"planned": [{"entry_id": "a", "config_id": "a", '
        '"kind": "config", "variant": "primary"}], '
        '"results": [], "claimed_entry_id": "a"}'
    )
    with pytest.raises(ComparisonLedgerError, match="duplicate JSON key"):
        case_from_json(text)


def test_case_from_json_rejects_non_json_and_non_object() -> None:
    with pytest.raises(ComparisonLedgerError):
        case_from_json("not json")
    with pytest.raises(ComparisonLedgerError):
        case_from_json("[1, 2, 3]")


# --- properties ------------------------------------------------------------


@given(
    raw_p=st.floats(min_value=0.0, max_value=1.0, allow_nan=False),
    k=st.integers(min_value=1, max_value=500),
)
@settings(max_examples=60, deadline=None)
def test_adjusted_p_never_below_raw_and_never_above_one(
    raw_p: float, k: int
) -> None:
    assert raw_p <= adjusted_p(raw_p, k) <= 1.0


@given(extra=st.integers(min_value=0, max_value=25))
@settings(max_examples=40, deadline=None)
def test_more_planned_comparisons_never_help_the_same_claim(extra: int) -> None:
    # Planning more comparisons (all null) can only raise the
    # Bonferroni adjusted p of a fixed entry: K is a budget, and
    # spending more of it never makes a claim stronger.
    small = _eval(_recorded([0.3]), "cfg-00")
    large = _eval(_recorded([0.3] + [0.0] * extra), "cfg-00")
    assert small.claimed_adjusted_p is not None
    assert large.claimed_adjusted_p is not None
    assert large.claimed_adjusted_p >= small.claimed_adjusted_p


# --- report artifact invariants -------------------------------------------
#
# The report is the artifact downstream code trusts, so illegal
# reports must be unconstructible, not merely unproduced: direct
# construction is refused (minted by evaluate_claim only), and
# dataclasses.replace cannot flip a refusal into a contradictory PASS.


def test_claim_report_cannot_be_constructed_directly() -> None:
    with pytest.raises(ComparisonLedgerError, match="minted"):
        ClaimReport(
            campaign_id="x",
            verdict=Verdict.PASS,
            comparison_count=1,
            unrecorded_count=0,
            alpha=0.05,
            ledger_digest="0" * 64,
            claimed_entry_id="a",
            uncorrected_best_entry_id="a",
            uncorrected_best_delta=0.001,
            uncorrected_best_raw_p=0.49,
            claimed_raw_p=0.49,
            claimed_adjusted_p=0.49,
            required_delta_to_pass=99.0,
            digest_pinned=True,
            findings=(Finding(FindingKind.WINNER_CROWNED, "forged"),),
        )


def test_replace_cannot_flip_a_refusal_into_pass() -> None:
    deltas = _noise_deltas()
    best_id = f"cfg-{max(range(20), key=lambda i: deltas[i]):02d}"
    report = _eval(_recorded(deltas), best_id)
    assert report.verdict is Verdict.FAIL
    # Adjusted p above alpha: contradictory PASS refused by the type.
    with pytest.raises(ComparisonLedgerError):
        dataclasses.replace(
            report,
            verdict=Verdict.PASS,
            findings=(Finding(FindingKind.WINNER_CROWNED, "forged"),),
        )
    # Stripping the assumptions off a genuine report is refused too.
    with pytest.raises(ComparisonLedgerError, match="assumptions"):
        dataclasses.replace(report, assumptions=())
    # Stringly-typed verdict refused at construction, not at render.
    with pytest.raises(ComparisonLedgerError, match="Verdict"):
        dataclasses.replace(report, verdict="pass")  # type: ignore[arg-type]


def test_finding_rejects_stringly_kind_and_empty_detail() -> None:
    with pytest.raises(ComparisonLedgerError, match="FindingKind"):
        Finding("winner_crowned", "forged")  # type: ignore[arg-type]
    with pytest.raises(ComparisonLedgerError, match="detail"):
        Finding(FindingKind.WINNER_CROWNED, "  ")


def test_render_summary_carries_assumptions_and_one_sided_labels() -> None:
    deltas = _noise_deltas()[:19] + [0.3]
    report = _eval(_recorded(deltas), "cfg-19")
    assert report.verdict is Verdict.PASS
    summary = render_summary(report)
    # The default surface a stranger reads at PASS time carries the
    # caveats itself, not a pointer to a JSON file never created.
    for assumption in report.assumptions:
        assert assumption in summary
    assert "one-sided" in summary
    assert "biased upward" in summary
