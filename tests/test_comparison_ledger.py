"""Comparison ledger + multiplicity control (arena#94).

Acceptance: 20 pure-noise configs register K=20 and the harness
refuses to crown a winner after multiplicity control while naming the
uncorrected best and its corrected verdict; a config with a real
0.3-sigma effect in the same-size ledger passes; K is immutable once
the campaign starts. Around that: unregistered claims fail by name,
sealed ledgers refuse registration, a shrunken-K rebuild has a
different digest, ties crown nobody, and adjusted p-values never
drop below raw p-values under either correction.
"""

from __future__ import annotations

import json
import math
import random

import pytest
from hypothesis import given, settings
from hypothesis import strategies as st

from agenteval_bench.comparison_ledger import (
    ComparisonEntry,
    ComparisonKind,
    ComparisonLedger,
    ComparisonLedgerError,
    CorrectionMethod,
    FindingKind,
    Verdict,
    adjusted_p_values,
    case_from_json,
    evaluate_claim,
    one_sided_p,
    render_summary,
)

SE = 0.1


def _entry(entry_id: str, delta: float, se: float = SE) -> ComparisonEntry:
    return ComparisonEntry(
        entry_id=entry_id,
        config_id=entry_id,
        kind=ComparisonKind.CONFIG,
        delta=delta,
        standard_error=se,
    )


def _sealed(
    entries: tuple[ComparisonEntry, ...],
    method: CorrectionMethod = CorrectionMethod.BONFERRONI,
    alpha: float = 0.05,
) -> ComparisonLedger:
    ledger = ComparisonLedger(
        campaign_id="campaign-test", alpha=alpha, method=method
    )
    for entry in entries:
        ledger = ledger.register(entry)
    return ledger.seal()


def _noise_entries() -> tuple[ComparisonEntry, ...]:
    # Seeded pure noise: every delta is a draw from N(0, SE), so no
    # config has a real effect. Seed 0 gives best delta 0.2404, raw
    # one-sided p 0.0081: an illusory winner uncorrected.
    rng = random.Random(0)
    return tuple(
        _entry(f"cfg-{index:02d}", rng.gauss(0.0, SE)) for index in range(20)
    )


def _kinds(report: object) -> set[FindingKind]:
    return {f.kind for f in report.findings}  # type: ignore[attr-defined]


# --- acceptance: best-of-20 pure noise ------------------------------------


def test_twenty_noise_configs_register_k20_and_crown_nobody() -> None:
    entries = _noise_entries()
    ledger = _sealed(entries)
    assert ledger.comparison_count == 20
    best = max(entries, key=lambda e: e.delta)
    # The trap is real: uncorrected, the best of 20 noise draws is
    # "significant" at 0.05.
    assert best.raw_p < 0.05
    report = evaluate_claim(ledger, best.entry_id)
    assert report.verdict is Verdict.FAIL
    assert _kinds(report) == {FindingKind.MULTIPLICITY_REFUSED}
    assert report.comparison_count == 20
    # The refused report still names the uncorrected best, its raw p,
    # and the corrected verdict, with K beside the headline delta.
    assert report.uncorrected_best_entry_id == best.entry_id
    assert report.uncorrected_best_raw_p == pytest.approx(best.raw_p)
    assert report.claimed_adjusted_p is not None
    assert report.claimed_adjusted_p > 0.05
    assert "K=20" in report.headline
    assert "K=20" in render_summary(report)


def test_real_point_three_sigma_effect_passes_same_size_ledger() -> None:
    # 0.3-sigma effect: delta 0.3 on a unit-sigma scale, standard
    # error 0.1 (n=100 paired observations), z=3, raw p 0.00135.
    # Bonferroni over K=20: adjusted p 0.027, still under 0.05.
    entries = _noise_entries()[:19] + (_entry("cfg-real", 0.3),)
    ledger = _sealed(entries)
    assert ledger.comparison_count == 20
    report = evaluate_claim(ledger, "cfg-real")
    assert report.verdict is Verdict.PASS
    assert _kinds(report) == {FindingKind.WINNER_CROWNED}
    assert report.claimed_adjusted_p == pytest.approx(20 * one_sided_p(0.3, SE))
    assert report.claimed_adjusted_p <= 0.05
    assert "K=20" in report.headline


def test_benjamini_hochberg_also_refuses_noise_and_crowns_real() -> None:
    noise = _noise_entries()
    best = max(noise, key=lambda e: e.delta)
    report = evaluate_claim(
        _sealed(noise, CorrectionMethod.BENJAMINI_HOCHBERG), best.entry_id
    )
    assert report.verdict is Verdict.FAIL
    assert _kinds(report) == {FindingKind.MULTIPLICITY_REFUSED}
    real = noise[:19] + (_entry("cfg-real", 0.3),)
    report = evaluate_claim(
        _sealed(real, CorrectionMethod.BENJAMINI_HOCHBERG), "cfg-real"
    )
    assert report.verdict is Verdict.PASS


# --- K immutability --------------------------------------------------------


def test_sealed_ledger_refuses_registration() -> None:
    ledger = _sealed(_noise_entries())
    with pytest.raises(ComparisonLedgerError, match="sealed"):
        ledger.register(_entry("cfg-late", 0.5))
    assert ledger.comparison_count == 20


def test_unsealed_ledger_cannot_crown() -> None:
    ledger = ComparisonLedger(campaign_id="open")
    ledger = ledger.register(_entry("cfg-a", 0.9))
    report = evaluate_claim(ledger, "cfg-a")
    assert report.verdict is Verdict.FAIL
    assert _kinds(report) == {FindingKind.LEDGER_NOT_SEALED}


def test_shrunken_k_rebuild_has_different_digest() -> None:
    entries = _noise_entries()
    full = _sealed(entries)
    best = max(entries, key=lambda e: e.delta)
    # Retroactive shrinking: rebuild with only the winner registered.
    # It is a different ledger and the digest says so; the full
    # ledger's report cannot be passed off as this one's.
    shrunk = _sealed((best,))
    assert shrunk.comparison_count == 1
    assert shrunk.digest != full.digest
    assert evaluate_claim(full, best.entry_id).ledger_digest == full.digest


def test_digest_changes_with_alpha_and_method() -> None:
    entries = _noise_entries()
    base = _sealed(entries)
    assert _sealed(entries, alpha=0.01).digest != base.digest
    assert (
        _sealed(entries, CorrectionMethod.BENJAMINI_HOCHBERG).digest
        != base.digest
    )


def test_duplicate_entry_id_refused_seed_reroll_is_own_entry() -> None:
    ledger = ComparisonLedger(campaign_id="dup")
    ledger = ledger.register(_entry("cfg-a", 0.1))
    with pytest.raises(ComparisonLedgerError, match="duplicate"):
        ledger.register(_entry("cfg-a", 0.2))
    reroll = ComparisonEntry(
        entry_id="cfg-a-seed-2",
        config_id="cfg-a",
        kind=ComparisonKind.SEED_REROLL,
        delta=0.2,
        standard_error=SE,
    )
    ledger = ledger.register(reroll)
    assert ledger.comparison_count == 2


# --- claim discipline ------------------------------------------------------


def test_unregistered_claim_is_gate_failure() -> None:
    ledger = _sealed(_noise_entries())
    report = evaluate_claim(ledger, "cfg-never-ran")
    assert report.verdict is Verdict.FAIL
    assert _kinds(report) == {FindingKind.UNREGISTERED_CLAIM}
    assert report.claimed_raw_p is None
    assert report.comparison_count == 20


def test_claiming_non_best_fails_even_if_significant() -> None:
    entries = (_entry("cfg-best", 0.4), _entry("cfg-second", 0.35))
    report = evaluate_claim(_sealed(entries), "cfg-second")
    assert report.verdict is Verdict.FAIL
    assert _kinds(report) == {FindingKind.NOT_BEST}


def test_tie_for_best_crowns_nobody() -> None:
    entries = (_entry("cfg-a", 0.4), _entry("cfg-b", 0.4))
    report = evaluate_claim(_sealed(entries), "cfg-a")
    assert report.verdict is Verdict.FAIL
    assert _kinds(report) == {FindingKind.TIE_FOR_BEST}


def test_best_not_significant_even_uncorrected() -> None:
    entries = (_entry("cfg-a", 0.05), _entry("cfg-b", -0.02))
    report = evaluate_claim(_sealed(entries), "cfg-a")
    assert report.verdict is Verdict.FAIL
    assert _kinds(report) == {FindingKind.NOT_SIGNIFICANT}


def test_empty_ledger_is_unknown_never_vacuous_pass() -> None:
    ledger = ComparisonLedger(campaign_id="empty").seal()
    report = evaluate_claim(ledger, "cfg-a")
    assert report.verdict is Verdict.UNKNOWN
    assert _kinds(report) == {FindingKind.EMPTY_LEDGER}
    assert report.comparison_count == 0


def test_single_comparison_needs_no_correction_beyond_alpha() -> None:
    # K=1: adjusted p equals raw p; a z=2 effect passes at 0.05.
    report = evaluate_claim(_sealed((_entry("cfg-a", 0.2),)), "cfg-a")
    assert report.verdict is Verdict.PASS
    assert report.claimed_adjusted_p == pytest.approx(one_sided_p(0.2, SE))


# --- p-value derivation ----------------------------------------------------


def test_one_sided_p_known_values() -> None:
    assert one_sided_p(0.0, SE) == pytest.approx(0.5)
    assert one_sided_p(0.3, SE) == pytest.approx(0.0013499, abs=1e-6)
    # Large z keeps an accurate nonzero tail (erfc, no cancellation).
    assert 0.0 < one_sided_p(2.0, SE) < 1e-80
    # Negative delta: p above 0.5, never a winner.
    assert one_sided_p(-0.3, SE) > 0.99


def test_large_delta_huge_standard_error_is_not_significant() -> None:
    # The caller cannot supply a p-value; delta 10 with SE 100 is z=0.1.
    entries = (_entry("cfg-loud", 10.0, se=100.0), _entry("cfg-b", 0.0))
    report = evaluate_claim(_sealed(entries), "cfg-loud")
    assert report.verdict is Verdict.FAIL
    assert _kinds(report) == {FindingKind.NOT_SIGNIFICANT}


# --- boundary validation ---------------------------------------------------


@pytest.mark.parametrize(
    "kwargs",
    [
        {"entry_id": "", "config_id": "c", "delta": 0.1, "standard_error": SE},
        {"entry_id": " a", "config_id": "c", "delta": 0.1, "standard_error": SE},
        {"entry_id": "a", "config_id": "c", "delta": math.nan, "standard_error": SE},
        {"entry_id": "a", "config_id": "c", "delta": math.inf, "standard_error": SE},
        {"entry_id": "a", "config_id": "c", "delta": True, "standard_error": SE},
        {"entry_id": "a", "config_id": "c", "delta": 0.1, "standard_error": 0.0},
        {"entry_id": "a", "config_id": "c", "delta": 0.1, "standard_error": -0.1},
        {"entry_id": "a", "config_id": "c", "delta": 0.1, "standard_error": math.nan},
    ],
)
def test_entry_boundary_refusals(kwargs: dict[str, object]) -> None:
    with pytest.raises(ComparisonLedgerError):
        ComparisonEntry(kind=ComparisonKind.CONFIG, **kwargs)  # type: ignore[arg-type]


@pytest.mark.parametrize("alpha", [0.0, 1.0, -0.05, 1.5, math.nan, True])
def test_alpha_boundary_refusals(alpha: float) -> None:
    with pytest.raises(ComparisonLedgerError):
        ComparisonLedger(campaign_id="x", alpha=alpha)


def test_stringly_typed_kind_and_method_refused() -> None:
    with pytest.raises(ComparisonLedgerError):
        ComparisonEntry(
            entry_id="a",
            config_id="c",
            kind="config",  # type: ignore[arg-type]
            delta=0.1,
            standard_error=SE,
        )
    with pytest.raises(ComparisonLedgerError):
        ComparisonLedger(campaign_id="x", method="bonferroni")  # type: ignore[arg-type]


# --- JSON case -------------------------------------------------------------


def _case_dict() -> dict[str, object]:
    return {
        "campaign_id": "recorded",
        "alpha": 0.05,
        "method": "bonferroni",
        "entries": [
            {
                "entry_id": f"cfg-{index:02d}",
                "config_id": f"cfg-{index:02d}",
                "kind": "config",
                "delta": 0.01 * index,
                "standard_error": SE,
            }
            for index in range(19)
        ]
        + [
            {
                "entry_id": "cfg-real",
                "config_id": "cfg-real",
                "kind": "config",
                "delta": 0.3,
                "standard_error": SE,
            }
        ],
        "claimed_entry_id": "cfg-real",
    }


def test_case_from_json_round_trip_crowns_real_effect() -> None:
    case = case_from_json(json.dumps(_case_dict()))
    assert case.ledger.sealed
    assert case.ledger.comparison_count == 20
    report = evaluate_claim(case.ledger, case.claimed_entry_id)
    assert report.verdict is Verdict.PASS
    payload = report.to_dict()
    assert payload["comparison_count"] == 20
    assert "K=20" in str(payload["headline"])


@pytest.mark.parametrize(
    "mutate",
    [
        lambda d: d.update({"surprise": 1}),
        lambda d: d["entries"][0].update({"p_value": 0.001}),
        lambda d: d.update({"method": "holm"}),
        lambda d: d["entries"][0].update({"kind": "vibes"}),
        lambda d: d["entries"][0].update({"delta": True}),
        lambda d: d["entries"][0].pop("standard_error"),
        lambda d: d.pop("claimed_entry_id"),
        lambda d: d.update({"entries": {"cfg": 1}}),
        lambda d: d["entries"].append(dict(d["entries"][0])),
    ],
)
def test_case_from_json_refusals(mutate: object) -> None:
    case = _case_dict()
    mutate(case)  # type: ignore[operator]
    with pytest.raises(ComparisonLedgerError):
        case_from_json(json.dumps(case))


def test_case_from_json_rejects_non_json_and_non_object() -> None:
    with pytest.raises(ComparisonLedgerError):
        case_from_json("not json")
    with pytest.raises(ComparisonLedgerError):
        case_from_json("[1, 2, 3]")


# --- properties ------------------------------------------------------------


@given(
    deltas=st.lists(
        st.floats(min_value=-1.0, max_value=1.0, allow_nan=False),
        min_size=1,
        max_size=30,
    ),
    method=st.sampled_from(list(CorrectionMethod)),
)
@settings(max_examples=60, deadline=None)
def test_adjusted_p_never_below_raw_and_never_above_one(
    deltas: list[float], method: CorrectionMethod
) -> None:
    entries = tuple(
        _entry(f"cfg-{index}", delta) for index, delta in enumerate(deltas)
    )
    ledger = _sealed(entries, method)
    adjusted = dict(adjusted_p_values(ledger))
    for entry in entries:
        assert entry.raw_p <= adjusted[entry.entry_id] <= 1.0


@given(
    extra=st.integers(min_value=0, max_value=25),
)
@settings(max_examples=40, deadline=None)
def test_more_comparisons_never_help_the_same_claim(extra: int) -> None:
    # Registering more comparisons (all null) can only raise the
    # Bonferroni adjusted p of a fixed entry: K is a budget, and
    # spending more of it never makes a claim stronger.
    base = (_entry("cfg-real", 0.3),)
    filler = tuple(_entry(f"cfg-null-{index}", 0.0) for index in range(extra))
    small = dict(adjusted_p_values(_sealed(base)))["cfg-real"]
    large = dict(adjusted_p_values(_sealed(base + filler)))["cfg-real"]
    assert large >= small
