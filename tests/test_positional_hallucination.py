"""Positional hallucination probe (arena #78): per-slice curve, declared
within-case permutation slope test, length-policy decision forcing.

Adversarial cases are the point: aggregate masking, case-mix
confounding, empty bins read as zero, thin slices read as clean, and
a flagged slice with no recorded decision must all fail by name.
"""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from agenteval_bench.positional_hallucination import (
    ClaimSpan,
    LengthPolicyAction,
    LengthPolicyDecision,
    PositionalClaim,
    PositionalPolicy,
    PositionalReport,
    RunReviewVerdict,
    SliceVerdict,
    VerificationStatus,
    analyze_positional,
    claims_from_json,
    claims_from_spans,
    decisions_from_json,
    positional_case_from_json,
    review_run,
)

REPO_ROOT = Path(__file__).resolve().parents[1]
FAST = PositionalPolicy(permutation_reps=199)


def claim(
    case: str, slice_name: str, position: int, length: int = 1000,
    unverified: bool = False,
) -> PositionalClaim:
    return PositionalClaim(
        case_id=case,
        slice_name=slice_name,
        token_position=position,
        output_length_tokens=length,
        status=(
            VerificationStatus.UNVERIFIED if unverified else VerificationStatus.VERIFIED
        ),
        verification_source="test-verifier",
        tokenizer_id="test-tokenizer",
    )


def rising(slice_name: str, cases: int = 20) -> list[PositionalClaim]:
    """Deterministic tail degradation: head clean, tail mostly unverified."""
    claims = []
    for case in range(cases):
        for k in range(10):
            unverified = k >= 7 and (case + k) % 4 != 0
            claims.append(claim(f"{slice_name}-{case}", slice_name, k * 100, unverified=unverified))
    return claims


def falling(slice_name: str, cases: int = 20) -> list[PositionalClaim]:
    claims = []
    for case in range(cases):
        for k in range(10):
            unverified = k <= 2 and (case + k) % 4 != 0
            claims.append(claim(f"{slice_name}-{case}", slice_name, k * 100, unverified=unverified))
    return claims


def test_rising_slice_flags_and_forces_decision() -> None:
    report = analyze_positional(rising("complex"), FAST)
    (curve,) = report.slices
    assert curve.verdict is SliceVerdict.TAIL_DEGRADATION
    assert curve.p_value is not None and curve.p_value < curve.alpha_used
    assert curve.tail_minus_head is not None and curve.tail_minus_head > 0.10
    assert report.flagged_slices == ("complex",)
    # Ignoring the signal fails the run review.
    ignored = review_run(report, ())
    assert ignored.verdict is RunReviewVerdict.FAIL
    assert ignored.missing_decisions == ("complex",)
    decision = LengthPolicyDecision(
        decision_id="d1",
        slice_name="complex",
        action=LengthPolicyAction.MAX_OUTPUT_LENGTH_CAP,
        rationale="tail degradation above margin",
        report_digest=report.report_digest,
        max_output_length_tokens=600,
    )
    assert review_run(report, (decision,)).verdict is RunReviewVerdict.PASS


def test_aggregate_masking_does_not_clear_flagged_slice() -> None:
    # Equal rising and falling slices: the pooled curve is flat, the
    # rising slice must still flag. Aggregate-only analysis would
    # report no positional signal at all.
    report = analyze_positional(rising("complex") + falling("simple"), FAST)
    assert report.aggregate.slope_per_unit_position is not None
    assert abs(report.aggregate.slope_per_unit_position) < 0.05
    assert report.flagged_slices == ("complex",)
    assert report.aggregate.verdict is SliceVerdict.UNMEASURED


def test_case_mix_confounding_manufactures_no_signal() -> None:
    # Hard cases are unverified everywhere and contribute mostly tail
    # claims; easy cases are verified everywhere and contribute mostly
    # head claims. The pooled slope is strongly positive, but within
    # every case the label is constant, so the within-case permutation
    # distribution equals the observed slope and p = 1.
    claims = []
    for case in range(15):
        for position in (700, 800, 900):
            claims.append(claim(f"hard-{case}", "mixed", position, unverified=True))
        claims.append(claim(f"hard-{case}", "mixed", 0, unverified=True))
    for case in range(15):
        for position in (0, 100, 200):
            claims.append(claim(f"easy-{case}", "mixed", position))
        claims.append(claim(f"easy-{case}", "mixed", 900))
    report = analyze_positional(claims, FAST)
    (curve,) = report.slices
    assert curve.slope_per_unit_position is not None
    assert curve.slope_per_unit_position > 0.3
    assert curve.p_value == 1.0
    assert curve.verdict is SliceVerdict.NO_SIGNAL


def test_empty_bin_rate_is_none_not_zero() -> None:
    claims = []
    for case in range(15):
        for position in (0, 900):
            claims.append(claim(f"c{case}", "sparse", position))
    report = analyze_positional(claims, FAST)
    (curve,) = report.slices
    middle = curve.bins[2]
    assert middle.claims == 0
    assert middle.rate is None
    assert middle.wilson_low is None and middle.wilson_high is None


def test_thin_slice_is_unmeasured_never_clean() -> None:
    report = analyze_positional(rising("tiny", cases=2), FAST)
    (curve,) = report.slices
    assert curve.verdict is SliceVerdict.UNMEASURED
    assert review_run(report, ()).verdict is RunReviewVerdict.UNMEASURED


def test_few_cases_is_unmeasured_even_with_many_claims() -> None:
    claims = []
    for case in range(3):
        for k in range(50):
            claims.append(claim(f"c{case}", "few", k * 20, unverified=k >= 40))
    report = analyze_positional(claims, FAST)
    (curve,) = report.slices
    assert curve.claim_count == 150
    assert curve.verdict is SliceVerdict.UNMEASURED
    assert any("cases" in reason for reason in curve.reasons)


def test_all_unverified_is_unmeasured_all_verified_is_no_signal() -> None:
    broken = [
        claim(f"broken-{case}", "broken", k * 100, unverified=True)
        for case in range(15) for k in range(10)
    ]
    clean = [
        claim(f"clean-{case}", "clean", k * 100)
        for case in range(15) for k in range(10)
    ]
    report = analyze_positional(broken + clean, FAST)
    by_name = {s.slice_name: s for s in report.slices}
    assert by_name["broken"].verdict is SliceVerdict.UNMEASURED
    assert by_name["clean"].verdict is SliceVerdict.NO_SIGNAL
    assert review_run(report, ()).verdict is RunReviewVerdict.UNMEASURED


def test_significant_but_below_margin_does_not_flag() -> None:
    # Large n, tiny effect: tail-head = 0.04 < margin 0.10. Significance
    # alone must not force a length policy.
    claims = []
    for case in range(200):
        for k in range(10):
            unverified = (case * 10 + k) % 25 == 0 and k >= 5
            claims.append(claim(f"c{case}", "flat", k * 100, unverified=unverified))
    report = analyze_positional(claims, PositionalPolicy(permutation_reps=499))
    (curve,) = report.slices
    assert curve.tail_minus_head is not None
    assert curve.tail_minus_head <= 0.10
    assert curve.verdict is SliceVerdict.NO_SIGNAL


def test_bonferroni_correction_and_resolution_floor() -> None:
    claims = rising("a") + rising("b")
    report = analyze_positional(claims, FAST)
    assert all(s.alpha_used == pytest.approx(0.025) for s in report.slices)
    uncorrected = analyze_positional(
        claims, PositionalPolicy(permutation_reps=199, correct_for_slices=False)
    )
    assert all(s.alpha_used == pytest.approx(0.05) for s in uncorrected.slices)
    # 60 slices: corrected alpha 0.05/60 < 1/200 resolution. The slice
    # is UNMEASURED, never silently NO_SIGNAL.
    many = [c for i in range(60) for c in rising(f"s{i}", cases=10)]
    report = analyze_positional(many, FAST)
    assert all(s.verdict is SliceVerdict.UNMEASURED for s in report.slices)
    assert any("resolution" in r for s in report.slices for r in s.reasons)


def test_p_value_is_deterministic() -> None:
    first = analyze_positional(rising("complex"), FAST).slices[0].p_value
    second = analyze_positional(rising("complex"), FAST).slices[0].p_value
    assert first == second


def test_aggregate_only_report_is_refused() -> None:
    report = analyze_positional(rising("complex"), FAST)
    with pytest.raises(ValueError, match="aggregate-only"):
        PositionalReport(
            policy=report.policy,
            slices=(),
            aggregate=report.aggregate,
            claim_count=report.claim_count,
            case_count=report.case_count,
            report_digest=report.report_digest,
        )


def test_decision_log_fails_closed() -> None:
    report = analyze_positional(rising("complex"), FAST)
    typo = LengthPolicyDecision(
        decision_id="d1",
        slice_name="complx",
        action=LengthPolicyAction.DECODING_STRATEGY_CHANGE,
        rationale="typo slice",
        report_digest=report.report_digest,
        decoding_change="temperature 0.7 to 0.2",
    )
    with pytest.raises(ValueError, match="unknown slice"):
        review_run(report, (typo,))
    good = LengthPolicyDecision(
        decision_id="d2",
        slice_name="complex",
        action=LengthPolicyAction.MID_GENERATION_REANCHORING,
        rationale="re-anchor mid-generation",
        report_digest=report.report_digest,
        reanchor_interval_tokens=200,
    )
    with pytest.raises(ValueError, match="exactly one"):
        review_run(report, (good, good))
    with pytest.raises(ValueError, match="unnumbered cap"):
        LengthPolicyDecision(
            decision_id="d3",
            slice_name="complex",
            action=LengthPolicyAction.MAX_OUTPUT_LENGTH_CAP,
            rationale="cap it somehow",
            report_digest=report.report_digest,
        )
    with pytest.raises(ValueError, match="only meaningful"):
        LengthPolicyDecision(
            decision_id="d4",
            slice_name="complex",
            action=LengthPolicyAction.MID_GENERATION_REANCHORING,
            rationale="re-anchor",
            report_digest=report.report_digest,
            max_output_length_tokens=600,
            reanchor_interval_tokens=200,
        )


def test_claim_construction_refuses_bad_provenance_and_positions() -> None:
    with pytest.raises(ValueError):
        claim("c", "s", 1000)  # position == length
    with pytest.raises(ValueError):
        claim("c", "s", -1)
    with pytest.raises(ValueError):
        PositionalClaim(
            case_id="c", slice_name="s", token_position=0,
            output_length_tokens=10, status=VerificationStatus.VERIFIED,
            verification_source="  ", tokenizer_id="tok",
        )
    with pytest.raises(TypeError):
        PositionalClaim(
            case_id="c", slice_name="s", token_position=True,  # type: ignore[arg-type]
            output_length_tokens=10, status=VerificationStatus.VERIFIED,
            verification_source="v", tokenizer_id="tok",
        )


def test_strict_json_parsing() -> None:
    good = [{
        "case_id": "c1", "slice": "complex", "token_position": 5,
        "output_length_tokens": 100, "status": "unverified",
        "verification_source": "human-review", "tokenizer_id": "tok-v1",
    }]
    (parsed,) = claims_from_json(json.dumps(good))
    assert parsed.is_hallucination
    assert parsed.normalized_position == pytest.approx(0.05)
    for mutation in (
        {**good[0], "status": "unchecked"},       # unchecked is not unverified
        {**good[0], "token_position": True},      # bool is not an int
        {**good[0], "extra": 1},                  # unknown key
        {k: v for k, v in good[0].items() if k != "verification_source"},
        {k: v for k, v in good[0].items() if k != "tokenizer_id"},
    ):
        with pytest.raises((ValueError, TypeError)):
            claims_from_json(json.dumps([mutation]))
    with pytest.raises(ValueError):
        decisions_from_json(json.dumps([{
            "decision_id": "d", "slice": "complex",
            "action": "ignore-it", "rationale": "no",
            "report_digest": "abc",
        }]))


def test_recorded_example_flags_complex_and_passes_review() -> None:
    text = (REPO_ROOT / "examples" / "positional-case.json").read_text(encoding="utf-8")
    claims, decisions = positional_case_from_json(text)
    report = analyze_positional(claims)
    by_name = {s.slice_name: s for s in report.slices}
    assert by_name["complex"].verdict is SliceVerdict.TAIL_DEGRADATION
    assert by_name["simple"].verdict is SliceVerdict.NO_SIGNAL
    assert review_run(report, decisions).verdict is RunReviewVerdict.PASS
    assert review_run(report, ()).verdict is RunReviewVerdict.FAIL


def test_duplicate_claims_and_case_in_two_slices_refused() -> None:
    claims = rising("complex")
    with pytest.raises(ValueError, match="duplicate claim"):
        analyze_positional(claims + claims[:1], FAST)
    moved = [
        PositionalClaim(
            case_id=claims[0].case_id, slice_name="other",
            token_position=500, output_length_tokens=1000,
            status=VerificationStatus.VERIFIED,
            verification_source="test-verifier", tokenizer_id="test-tokenizer",
        )
    ]
    with pytest.raises(ValueError, match="one case is"):
        analyze_positional(claims + moved, FAST)


def test_mixed_verifier_or_tokenizer_pooling_is_unmeasured() -> None:
    claims = rising("complex")
    other_verifier = [
        PositionalClaim(
            case_id=f"extra-{i}", slice_name="complex",
            token_position=900, output_length_tokens=1000,
            status=VerificationStatus.UNVERIFIED,
            verification_source="strict-verifier", tokenizer_id="test-tokenizer",
        )
        for i in range(5)
    ]
    report = analyze_positional(claims + other_verifier, FAST)
    assert report.slices[0].verdict is SliceVerdict.UNMEASURED
    assert any("verification sources" in r for r in report.slices[0].reasons)


def test_decision_bound_to_report_digest_and_cap_must_bind() -> None:
    report = analyze_positional(rising("complex"), FAST)
    stale = LengthPolicyDecision(
        decision_id="d1", slice_name="complex",
        action=LengthPolicyAction.MAX_OUTPUT_LENGTH_CAP,
        rationale="pre-written", report_digest="0" * 64,
        max_output_length_tokens=600,
    )
    with pytest.raises(ValueError, match="does not clear"):
        review_run(report, (stale,))
    non_binding = LengthPolicyDecision(
        decision_id="d2", slice_name="complex",
        action=LengthPolicyAction.MAX_OUTPUT_LENGTH_CAP,
        rationale="cap above every observed output",
        report_digest=report.report_digest,
        max_output_length_tokens=1_000_000,
    )
    review = review_run(report, (non_binding,))
    assert review.verdict is RunReviewVerdict.FAIL
    assert any("does not bind" in f for f in review.findings)
    # The flagged curve derives an auditable suggested cap in tokens.
    assert report.slices[0].suggested_cap_tokens is not None
    assert 0 < report.slices[0].suggested_cap_tokens < 1000


def test_claims_recorded_from_spans_with_declared_tokenizer() -> None:
    text = "alpha beta gamma delta epsilon zeta"
    spans = [
        ClaimSpan(0, 5, VerificationStatus.VERIFIED, "human"),
        ClaimSpan(17, 22, VerificationStatus.UNVERIFIED, "human"),
    ]
    claims = claims_from_spans(
        case_id="c1", slice_name="complex", output_text=text,
        tokenizer_id="whitespace-v1",
        count_tokens=lambda t: len(t.split()),
        spans=spans,
    )
    assert [c.token_position for c in claims] == [0, 3]
    assert all(c.output_length_tokens == 6 for c in claims)
    with pytest.raises(ValueError, match="outside"):
        claims_from_spans(
            case_id="c1", slice_name="complex", output_text=text,
            tokenizer_id="whitespace-v1",
            count_tokens=lambda t: len(t.split()),
            spans=[ClaimSpan(30, 99, VerificationStatus.VERIFIED, "human")],
        )
