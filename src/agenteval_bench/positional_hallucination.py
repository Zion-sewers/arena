"""Positional hallucination probe (arena issue #78).

Source: eval_4 ch.4, "hallucination rate by output position is a
diagnostic signal that most teams do not track but should" (book
identity unverified, chapter text only; adaptation). In longer outputs,
unverified claims may cluster toward the tail. Weakening visual
conditioning is one plausible explanation, alongside task structure,
decoding behavior, and list-completion effects. This module measures
the curve; it does not identify the cause. No output of this module
licenses a causal claim about why a tail degrades.

What this module is
-------------------
1. Every evaluated claim is a typed :class:`PositionalClaim`: case id,
   slice name, the token position of the claim's first token, the
   output length in tokens, a closed verification status, and the
   verification source (provenance). A claim without provenance cannot
   be constructed. ``UNVERIFIED`` means the claim was checked and
   failed verification. A claim nobody checked is not ``UNVERIFIED``;
   recording it as such inflates the rate with unchecked claims, and
   the declared ``verification_source`` is what makes that auditable.
2. :func:`analyze_positional` computes the hallucination-rate curve
   over normalized position (``token_position / output_length_tokens``)
   PER SLICE, always. The aggregate curve is reported as context only
   and can never flag or clear a slice: an aggregate-only analysis is
   rejected by construction (a report with no slice curves cannot be
   built), because pooling masks slice-concentrated degradation.
3. The declared slope test is a within-case permutation test on the
   linear-probability slope of unverified status against normalized
   position. Labels are permuted inside each case, so a slice where
   hard cases simply produce more tail claims does not manufacture a
   positional signal out of case mix. The test is one-sided (positive
   slope), seeded, and its repetition count is declared in the policy,
   so the p-value is reproducible and its resolution is known. Alpha
   is Bonferroni-corrected across slices by default; if the corrected
   alpha is below the permutation resolution, the slice is UNMEASURED,
   never silently NO_SIGNAL.
4. A slice flags TAIL_DEGRADATION only when all three hold: the
   declared test rejects at the corrected alpha, the slope is
   positive, and the tail-third minus head-third rate exceeds the
   configured margin. Significance without effect size, and effect
   size without significance, both stay NO_SIGNAL with the reason
   recorded. Thin slices (too few claims, cases, or head/tail claims)
   are UNMEASURED, never PASS-shaped.
5. A flagged slice forces a length-policy decision.
   :func:`review_run` fails the run review when a flagged slice has
   no recorded :class:`LengthPolicyDecision` (maximum output length
   cap, mid-generation re-anchoring, or decoding-strategy change).
   Ignoring the signal is a failed review, not a footnote. The
   decision is recorded, not applied: this module has no deployment
   surface to cap, and pretending otherwise would be theater. The
   decision is bound to the report digest of the exact claims and
   policy, carries its parameters (cap tokens, re-anchor interval,
   or the named decoding change), and a cap that does not bind on
   observed outputs fails the review.

Measurement limits (declared, not discovered later)
---------------------------------------------------
- Normalized position mixes absolute lengths: position 0.9 of a
  100-token output and of a 4000-token output are the same x. The
  curve answers "where in the output", not "after how many tokens".
  A cap decision needs the absolute lengths, which the report carries
  per slice as mean output length.
- Claims are the unit, cases are the permutation block. Dependence
  between claims of one case beyond its base rate (one early error
  cascading into later claims) is not modeled.
- Verification labels are only as good as ``verification_source``.
  The metric is filed SOFT in the metric ledger for exactly this
  reason.
- A slice where every claim is unverified is UNMEASURED, not
  NO_SIGNAL: the head is already broken, a length policy is not the
  fix, and a positional PASS must not bless it. A slice where every
  claim is verified is NO_SIGNAL: the tail rate is zero and cannot
  exceed any margin.

Complements trace coherence (issue #62, coherence within a reasoning
chain) and the groundedness work (aggregate axes): neither has a
positional dimension.
"""

from __future__ import annotations

import hashlib
import json
import math
import random
import statistics
from collections.abc import Callable, Iterable, Mapping
from dataclasses import dataclass
from enum import Enum

__all__ = [
    "ClaimSpan",
    "LengthPolicyAction",
    "LengthPolicyDecision",
    "PositionBin",
    "PositionalClaim",
    "PositionalPolicy",
    "PositionalReport",
    "RunReview",
    "RunReviewVerdict",
    "SliceCurve",
    "SliceVerdict",
    "VerificationStatus",
    "analyze_positional",
    "claims_from_json",
    "claims_from_spans",
    "decisions_from_json",
    "positional_case_from_json",
    "render_positional_summary",
    "review_run",
]

_WILSON_Z = 1.959963984540054
_HEAD_UPPER = 1.0 / 3.0
_TAIL_LOWER = 2.0 / 3.0


class VerificationStatus(Enum):
    """Closed verification outcome for one claim.

    UNVERIFIED means checked and failed verification, never unchecked.
    """

    VERIFIED = "verified"
    UNVERIFIED = "unverified"


class SliceVerdict(Enum):
    TAIL_DEGRADATION = "tail-degradation"
    NO_SIGNAL = "no-signal"
    UNMEASURED = "unmeasured"


class LengthPolicyAction(Enum):
    """Closed set of length-conditional responses to a flagged slice."""

    MAX_OUTPUT_LENGTH_CAP = "max-output-length-cap"
    MID_GENERATION_REANCHORING = "mid-generation-reanchoring"
    DECODING_STRATEGY_CHANGE = "decoding-strategy-change"


class RunReviewVerdict(Enum):
    PASS = "pass"
    FAIL = "fail"
    UNMEASURED = "unmeasured"


def _require_text(value: object, field: str) -> str:
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"{field} must be a non-empty string")
    return value


def _require_int(value: object, field: str) -> int:
    if isinstance(value, bool) or not isinstance(value, int):
        raise TypeError(f"{field} must be an integer, got {type(value).__name__}")
    return value


@dataclass(frozen=True)
class PositionalClaim:
    """One evaluated claim with its position in the output.

    ``token_position`` is the 0-based index of the claim's first token;
    normalized position is ``token_position / output_length_tokens``
    and therefore lies in [0, 1).
    """

    case_id: str
    slice_name: str
    token_position: int
    output_length_tokens: int
    status: VerificationStatus
    verification_source: str
    tokenizer_id: str

    def __post_init__(self) -> None:
        _require_text(self.case_id, "case_id")
        _require_text(self.slice_name, "slice_name")
        _require_text(self.verification_source, "verification_source")
        _require_text(self.tokenizer_id, "tokenizer_id")
        _require_int(self.token_position, "token_position")
        _require_int(self.output_length_tokens, "output_length_tokens")
        if not isinstance(self.status, VerificationStatus):
            raise TypeError("status must be a VerificationStatus")
        if self.output_length_tokens <= 0:
            raise ValueError("output_length_tokens must be > 0")
        if not 0 <= self.token_position < self.output_length_tokens:
            raise ValueError(
                "token_position must satisfy 0 <= token_position < "
                f"output_length_tokens, got {self.token_position} of "
                f"{self.output_length_tokens}"
            )

    @property
    def normalized_position(self) -> float:
        return self.token_position / self.output_length_tokens

    @property
    def is_hallucination(self) -> bool:
        return self.status is VerificationStatus.UNVERIFIED


@dataclass(frozen=True)
class PositionalPolicy:
    """Declared measurement policy. Every knob that can change a
    verdict is named here, so a run's decision log can cite it."""

    bin_count: int = 5
    alpha: float = 0.05
    tail_margin: float = 0.10
    min_claims_per_slice: int = 30
    min_cases_per_slice: int = 10
    min_claims_per_region: int = 5
    permutation_reps: int = 999
    seed: int = 78
    correct_for_slices: bool = True

    def __post_init__(self) -> None:
        _require_int(self.bin_count, "bin_count")
        _require_int(self.min_claims_per_slice, "min_claims_per_slice")
        _require_int(self.min_cases_per_slice, "min_cases_per_slice")
        _require_int(self.min_claims_per_region, "min_claims_per_region")
        _require_int(self.permutation_reps, "permutation_reps")
        _require_int(self.seed, "seed")
        if self.bin_count < 2:
            raise ValueError("bin_count must be >= 2 for a curve")
        if not 0.0 < self.alpha < 1.0:
            raise ValueError("alpha must lie in (0, 1)")
        if not 0.0 <= self.tail_margin < 1.0:
            raise ValueError("tail_margin must lie in [0, 1)")
        if self.min_claims_per_slice < 2:
            raise ValueError("min_claims_per_slice must be >= 2")
        if self.min_cases_per_slice < 1:
            raise ValueError("min_cases_per_slice must be >= 1")
        if self.min_claims_per_region < 1:
            raise ValueError("min_claims_per_region must be >= 1")
        if self.permutation_reps < 99:
            raise ValueError(
                "permutation_reps must be >= 99; fewer reps cannot "
                "resolve the declared alpha"
            )
        if not isinstance(self.correct_for_slices, bool):
            raise TypeError("correct_for_slices must be a bool")


@dataclass(frozen=True)
class PositionBin:
    """One equal-width normalized-position bin of a slice curve.

    An empty bin has rate None, never 0.0: no claims is not evidence
    of no hallucinations.
    """

    index: int
    lower: float
    upper: float
    claims: int
    hallucinations: int
    rate: float | None
    wilson_low: float | None
    wilson_high: float | None


@dataclass(frozen=True)
class SliceCurve:
    slice_name: str
    claim_count: int
    case_count: int
    hallucination_count: int
    overall_rate: float
    mean_output_length_tokens: float
    median_output_length_tokens: float
    max_output_length_tokens: int
    suggested_cap_tokens: int | None
    tail_minus_head_low: float | None
    tail_minus_head_high: float | None
    bins: tuple[PositionBin, ...]
    slope_per_unit_position: float | None
    head_rate: float | None
    tail_rate: float | None
    tail_minus_head: float | None
    p_value: float | None
    alpha_used: float
    verdict: SliceVerdict
    reasons: tuple[str, ...]


@dataclass(frozen=True)
class PositionalReport:
    """Per-slice curves plus the aggregate as context only.

    A report with no slice curves is refused: aggregate-only positional
    analysis masks slice-concentrated degradation (issue #78).
    """

    policy: PositionalPolicy
    slices: tuple[SliceCurve, ...]
    aggregate: SliceCurve
    claim_count: int
    case_count: int
    report_digest: str

    def __post_init__(self) -> None:
        if not self.slices:
            raise ValueError(
                "positional report needs per-slice curves; aggregate-only "
                "analysis is rejected"
            )
        names = [s.slice_name for s in self.slices]
        if len(set(names)) != len(names):
            raise ValueError(f"duplicate slice curves: {names}")

    @property
    def flagged_slices(self) -> tuple[str, ...]:
        return tuple(
            s.slice_name
            for s in self.slices
            if s.verdict is SliceVerdict.TAIL_DEGRADATION
        )

    @property
    def unmeasured_slices(self) -> tuple[str, ...]:
        return tuple(
            s.slice_name for s in self.slices if s.verdict is SliceVerdict.UNMEASURED
        )


@dataclass(frozen=True)
class LengthPolicyDecision:
    """A recorded length-policy decision for one flagged slice."""

    decision_id: str
    slice_name: str
    action: LengthPolicyAction
    rationale: str
    report_digest: str
    max_output_length_tokens: int | None = None
    reanchor_interval_tokens: int | None = None
    decoding_change: str | None = None

    def __post_init__(self) -> None:
        _require_text(self.decision_id, "decision_id")
        _require_text(self.slice_name, "slice_name")
        _require_text(self.rationale, "rationale")
        _require_text(self.report_digest, "report_digest")
        if not isinstance(self.action, LengthPolicyAction):
            raise TypeError("action must be a LengthPolicyAction")
        if self.action is LengthPolicyAction.MAX_OUTPUT_LENGTH_CAP:
            if self.max_output_length_tokens is None:
                raise ValueError(
                    "a max-output-length-cap decision must declare "
                    "max_output_length_tokens; an unnumbered cap is not "
                    "a deployment constraint"
                )
            _require_int(self.max_output_length_tokens, "max_output_length_tokens")
            if self.max_output_length_tokens <= 0:
                raise ValueError("max_output_length_tokens must be > 0")
        elif self.max_output_length_tokens is not None:
            raise ValueError(
                "max_output_length_tokens is only meaningful for a "
                "max-output-length-cap decision"
            )
        if self.action is LengthPolicyAction.MID_GENERATION_REANCHORING:
            if self.reanchor_interval_tokens is None:
                raise ValueError(
                    "a mid-generation-reanchoring decision must declare "
                    "reanchor_interval_tokens; re-anchoring at no stated "
                    "interval is not a deployment constraint"
                )
            _require_int(self.reanchor_interval_tokens, "reanchor_interval_tokens")
            if self.reanchor_interval_tokens <= 0:
                raise ValueError("reanchor_interval_tokens must be > 0")
        elif self.reanchor_interval_tokens is not None:
            raise ValueError(
                "reanchor_interval_tokens is only meaningful for a "
                "mid-generation-reanchoring decision"
            )
        if self.action is LengthPolicyAction.DECODING_STRATEGY_CHANGE:
            if self.decoding_change is None:
                raise ValueError(
                    "a decoding-strategy-change decision must declare "
                    "decoding_change; an unnamed change is not a "
                    "deployment constraint"
                )
            _require_text(self.decoding_change, "decoding_change")
        elif self.decoding_change is not None:
            raise ValueError(
                "decoding_change is only meaningful for a "
                "decoding-strategy-change decision"
            )


@dataclass(frozen=True)
class RunReview:
    verdict: RunReviewVerdict
    flagged_slices: tuple[str, ...]
    missing_decisions: tuple[str, ...]
    unmeasured_slices: tuple[str, ...]
    findings: tuple[str, ...]


def _wilson(hits: int, total: int) -> tuple[float, float]:
    rate = hits / total
    denom = 1.0 + _WILSON_Z * _WILSON_Z / total
    center = (rate + _WILSON_Z * _WILSON_Z / (2 * total)) / denom
    half = (
        _WILSON_Z
        * math.sqrt(rate * (1.0 - rate) / total + _WILSON_Z**2 / (4 * total * total))
        / denom
    )
    return max(0.0, center - half), min(1.0, center + half)


def _newcombe_diff(
    hits_a: int, total_a: int, hits_b: int, total_b: int
) -> tuple[float, float]:
    """Newcombe interval for rate_a - rate_b from Wilson intervals."""
    rate_a, rate_b = hits_a / total_a, hits_b / total_b
    low_a, high_a = _wilson(hits_a, total_a)
    low_b, high_b = _wilson(hits_b, total_b)
    diff = rate_a - rate_b
    low = diff - math.sqrt((rate_a - low_a) ** 2 + (high_b - rate_b) ** 2)
    high = diff + math.sqrt((high_a - rate_a) ** 2 + (rate_b - low_b) ** 2)
    return max(-1.0, low), min(1.0, high)


def _bins(claims: list[PositionalClaim], bin_count: int) -> tuple[PositionBin, ...]:
    counts = [0] * bin_count
    hits = [0] * bin_count
    for claim in claims:
        index = min(int(claim.normalized_position * bin_count), bin_count - 1)
        counts[index] += 1
        hits[index] += 1 if claim.is_hallucination else 0
    bins: list[PositionBin] = []
    for index in range(bin_count):
        total, hit = counts[index], hits[index]
        if total == 0:
            bins.append(
                PositionBin(index, index / bin_count, (index + 1) / bin_count,
                            0, 0, None, None, None)
            )
        else:
            low, high = _wilson(hit, total)
            bins.append(
                PositionBin(index, index / bin_count, (index + 1) / bin_count,
                            total, hit, hit / total, low, high)
            )
    return tuple(bins)


def _slope(xs: list[float], ys: list[float]) -> float | None:
    n = len(xs)
    mean_x = sum(xs) / n
    mean_y = sum(ys) / n
    sxx = sum((x - mean_x) ** 2 for x in xs)
    if sxx == 0.0:
        return None
    return sum((x - mean_x) * (y - mean_y) for x, y in zip(xs, ys, strict=True)) / sxx


def _permutation_p(
    claims: list[PositionalClaim], observed_slope: float, policy: PositionalPolicy,
    seed_offset: int,
) -> float:
    """One-sided within-case permutation p-value for a positive slope.

    Labels shuffle inside each case only, preserving every case's base
    rate. The +1 correction keeps p off zero: with R reps the smallest
    reportable p is 1/(R+1), and the report says so.
    """
    by_case: dict[str, list[int]] = {}
    for i, claim in enumerate(claims):
        by_case.setdefault(claim.case_id, []).append(i)
    xs = [c.normalized_position for c in claims]
    ys = [1.0 if c.is_hallucination else 0.0 for c in claims]
    rng = random.Random(policy.seed + seed_offset)
    exceed = 0
    for _ in range(policy.permutation_reps):
        permuted = list(ys)
        for indices in by_case.values():
            labels = [ys[i] for i in indices]
            rng.shuffle(labels)
            for i, label in zip(indices, labels, strict=True):
                permuted[i] = label
        perm_slope = _slope(xs, permuted)
        if perm_slope is not None and perm_slope >= observed_slope:
            exceed += 1
    return (1 + exceed) / (1 + policy.permutation_reps)


def _curve(
    name: str, claims: list[PositionalClaim], policy: PositionalPolicy,
    alpha_used: float, seed_offset: int, *, gate: bool,
) -> SliceCurve:
    claim_count = len(claims)
    case_count = len({c.case_id for c in claims})
    hits = sum(1 for c in claims if c.is_hallucination)
    overall = hits / claim_count
    mean_length = sum(c.output_length_tokens for c in claims) / claim_count
    median_length = float(
        statistics.median(c.output_length_tokens for c in claims)
    )
    max_length = max(c.output_length_tokens for c in claims)
    sources = {c.verification_source for c in claims}
    tokenizers = {c.tokenizer_id for c in claims}
    head = [c for c in claims if c.normalized_position < _HEAD_UPPER]
    tail = [c for c in claims if c.normalized_position >= _TAIL_LOWER]
    head_rate = (
        sum(1 for c in head if c.is_hallucination) / len(head) if head else None
    )
    tail_rate = (
        sum(1 for c in tail if c.is_hallucination) / len(tail) if tail else None
    )
    tail_minus_head = (
        tail_rate - head_rate
        if tail_rate is not None and head_rate is not None
        else None
    )
    xs = [c.normalized_position for c in claims]
    ys = [1.0 if c.is_hallucination else 0.0 for c in claims]
    slope = _slope(xs, ys)
    reasons: list[str] = []
    p_value: float | None = None

    if gate and len(sources) > 1:
        verdict = SliceVerdict.UNMEASURED
        reasons.append(
            f"slice pools {len(sources)} verification sources "
            f"{sorted(sources)}; verifiers of different strictness can "
            "manufacture a positional signal, so split the slice by "
            "verification source"
        )
    elif gate and len(tokenizers) > 1:
        verdict = SliceVerdict.UNMEASURED
        reasons.append(
            f"slice pools {len(tokenizers)} tokenizers "
            f"{sorted(tokenizers)}; token positions are not comparable "
            "across tokenizers, so split the slice by tokenizer"
        )
    elif not gate:
        # UNMEASURED, not NO_SIGNAL: the aggregate is never gated, so it
        # must not read as a clean positional verdict.
        verdict = SliceVerdict.UNMEASURED
        reasons.append("aggregate curve is context only; it never flags or clears")
    elif claim_count < policy.min_claims_per_slice:
        verdict = SliceVerdict.UNMEASURED
        reasons.append(
            f"{claim_count} claims < min_claims_per_slice "
            f"{policy.min_claims_per_slice}"
        )
    elif case_count < policy.min_cases_per_slice:
        verdict = SliceVerdict.UNMEASURED
        reasons.append(
            f"{case_count} cases < min_cases_per_slice "
            f"{policy.min_cases_per_slice}; claims from few cases do not "
            "support a positional claim"
        )
    elif len(head) < policy.min_claims_per_region or len(tail) < policy.min_claims_per_region:
        verdict = SliceVerdict.UNMEASURED
        reasons.append(
            f"head claims {len(head)}, tail claims {len(tail)}; each region "
            f"needs >= {policy.min_claims_per_region}"
        )
    elif hits == claim_count:
        verdict = SliceVerdict.UNMEASURED
        reasons.append(
            "every claim unverified; the head is already broken and a "
            "length policy is not the fix"
        )
    elif hits == 0:
        verdict = SliceVerdict.NO_SIGNAL
        reasons.append("no unverified claims; tail rate is zero")
    elif slope is None:
        verdict = SliceVerdict.UNMEASURED
        reasons.append("all claims share one normalized position; no slope exists")
    elif alpha_used < 1.0 / (policy.permutation_reps + 1):
        verdict = SliceVerdict.UNMEASURED
        reasons.append(
            f"corrected alpha {alpha_used:.6f} is below permutation "
            f"resolution 1/{policy.permutation_reps + 1}; raise "
            "permutation_reps to measure this slice"
        )
    else:
        p_value = _permutation_p(claims, slope, policy, seed_offset)
        significant = p_value < alpha_used
        above_margin = (
            tail_minus_head is not None and tail_minus_head > policy.tail_margin
        )
        if significant and slope > 0.0 and above_margin:
            verdict = SliceVerdict.TAIL_DEGRADATION
            reasons.append(
                f"within-case permutation p={p_value:.4f} < alpha "
                f"{alpha_used:.4f}, slope {slope:.3f} per unit position, "
                f"tail-head {tail_minus_head:.3f} > margin "
                f"{policy.tail_margin:.3f}; a length-policy decision is "
                "required for this slice"
            )
        else:
            verdict = SliceVerdict.NO_SIGNAL
            if not significant:
                reasons.append(
                    f"within-case permutation p={p_value:.4f} >= alpha "
                    f"{alpha_used:.4f}"
                )
            if slope <= 0.0:
                reasons.append(f"slope {slope:.3f} is not positive")
            if not above_margin:
                reasons.append(
                    f"tail-head {tail_minus_head:.3f} does not exceed margin "
                    f"{policy.tail_margin:.3f}"
                )
            reasons.append(
                f"resolution: with {claim_count} claims in {case_count} "
                f"cases, tail-head effects at or below the margin "
                f"{policy.tail_margin:.3f} are not ruled out by this run"
            )
    bins = _bins(claims, policy.bin_count)
    suggested_cap: int | None = None
    if verdict is SliceVerdict.TAIL_DEGRADATION and head_rate is not None:
        for position_bin in bins:
            if (
                position_bin.rate is not None
                and position_bin.rate > head_rate + policy.tail_margin
            ):
                # First degraded bin edge, in absolute tokens at the
                # slice median length. A derivation the owner can
                # audit, not a prescription: coverage truncated by
                # the cap is not measured here.
                suggested_cap = max(1, round(position_bin.lower * median_length))
                break
    diff_low: float | None = None
    diff_high: float | None = None
    if head and tail:
        diff_low, diff_high = _newcombe_diff(
            sum(1 for c in tail if c.is_hallucination), len(tail),
            sum(1 for c in head if c.is_hallucination), len(head),
        )
    return SliceCurve(
        slice_name=name,
        claim_count=claim_count,
        case_count=case_count,
        hallucination_count=hits,
        overall_rate=overall,
        mean_output_length_tokens=mean_length,
        median_output_length_tokens=median_length,
        max_output_length_tokens=max_length,
        suggested_cap_tokens=suggested_cap,
        tail_minus_head_low=diff_low,
        tail_minus_head_high=diff_high,
        bins=bins,
        slope_per_unit_position=slope,
        head_rate=head_rate,
        tail_rate=tail_rate,
        tail_minus_head=tail_minus_head,
        p_value=p_value,
        alpha_used=alpha_used,
        verdict=verdict,
        reasons=tuple(reasons),
    )


def analyze_positional(
    claims: Iterable[PositionalClaim],
    policy: PositionalPolicy | None = None,
) -> PositionalReport:
    """Compute per-slice positional curves; aggregate is context only."""
    policy = policy if policy is not None else PositionalPolicy()
    materialized = list(claims)
    if not materialized:
        raise ValueError("no claims; a positional curve needs recorded claims")
    for claim in materialized:
        if not isinstance(claim, PositionalClaim):
            raise TypeError(
                f"claims must be PositionalClaim values, got "
                f"{type(claim).__name__}"
            )
    seen_claims: set[tuple[str, str, int, int, str, str, str]] = set()
    case_slice: dict[str, str] = {}
    case_output: dict[str, tuple[int, str]] = {}
    for claim in materialized:
        key = (
            claim.case_id, claim.slice_name, claim.token_position,
            claim.output_length_tokens, claim.status.value,
            claim.verification_source, claim.tokenizer_id,
        )
        if key in seen_claims:
            raise ValueError(
                f"duplicate claim record for case {claim.case_id!r} at "
                f"token {claim.token_position}; duplicated records "
                "inflate n and manufacture significance"
            )
        seen_claims.add(key)
        prior_slice = case_slice.setdefault(claim.case_id, claim.slice_name)
        if prior_slice != claim.slice_name:
            raise ValueError(
                f"case {claim.case_id!r} appears in slices "
                f"{prior_slice!r} and {claim.slice_name!r}; one case is "
                "one output in one slice"
            )
        output = (claim.output_length_tokens, claim.tokenizer_id)
        prior_output = case_output.setdefault(claim.case_id, output)
        if prior_output != output:
            raise ValueError(
                f"case {claim.case_id!r} carries inconsistent output "
                f"length/tokenizer {prior_output} vs {output}"
            )
    by_slice: dict[str, list[PositionalClaim]] = {}
    for claim in materialized:
        by_slice.setdefault(claim.slice_name, []).append(claim)
    alpha_used = (
        policy.alpha / len(by_slice) if policy.correct_for_slices else policy.alpha
    )
    slices = tuple(
        _curve(name, by_slice[name], policy, alpha_used, offset, gate=True)
        for offset, name in enumerate(sorted(by_slice))
    )
    aggregate = _curve(
        "aggregate (context only)", materialized, policy, alpha_used, 0, gate=False
    )
    return PositionalReport(
        policy=policy,
        slices=slices,
        aggregate=aggregate,
        claim_count=len(materialized),
        case_count=len({c.case_id for c in materialized}),
        report_digest=_report_digest(materialized, policy),
    )


def _report_digest(claims: list[PositionalClaim], policy: PositionalPolicy) -> str:
    """Digest binding a decision to this exact data and policy.

    A decision recorded against another run's digest does not satisfy
    this run's review, so a pre-written or reused decision cannot
    clear a flag it never saw.
    """
    canonical = {
        "policy": {
            "bin_count": policy.bin_count,
            "alpha": policy.alpha,
            "tail_margin": policy.tail_margin,
            "min_claims_per_slice": policy.min_claims_per_slice,
            "min_cases_per_slice": policy.min_cases_per_slice,
            "min_claims_per_region": policy.min_claims_per_region,
            "permutation_reps": policy.permutation_reps,
            "seed": policy.seed,
            "correct_for_slices": policy.correct_for_slices,
        },
        "claims": sorted(
            [
                c.case_id, c.slice_name, c.token_position,
                c.output_length_tokens, c.status.value,
                c.verification_source, c.tokenizer_id,
            ]
            for c in claims
        ),
    }
    payload = json.dumps(canonical, sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


def review_run(
    report: PositionalReport, decisions: Iterable[LengthPolicyDecision]
) -> RunReview:
    """Fail the run review when a flagged slice has no recorded decision.

    A decision naming an unknown slice, or two decisions for one slice,
    is refused: a typo must not silently leave a flagged slice
    uncovered, and a duplicated decision is an ambiguous log.
    """
    decision_list = list(decisions)
    known = {s.slice_name for s in report.slices}
    seen: set[str] = set()
    for decision in decision_list:
        if not isinstance(decision, LengthPolicyDecision):
            raise TypeError(
                f"decisions must be LengthPolicyDecision values, got "
                f"{type(decision).__name__}"
            )
        if decision.slice_name not in known:
            raise ValueError(
                f"decision {decision.decision_id!r} names unknown slice "
                f"{decision.slice_name!r}; known slices: {sorted(known)}"
            )
        if decision.slice_name in seen:
            raise ValueError(
                f"two length-policy decisions for slice "
                f"{decision.slice_name!r}; the log must carry exactly one"
            )
        if decision.report_digest != report.report_digest:
            raise ValueError(
                f"decision {decision.decision_id!r} is bound to report "
                f"digest {decision.report_digest[:12]}..., not this "
                f"run's {report.report_digest[:12]}...; a decision "
                "recorded against other data or policy does not clear "
                "this flag"
            )
        seen.add(decision.slice_name)
    flagged = report.flagged_slices
    missing = tuple(name for name in flagged if name not in seen)
    curves = {curve.slice_name: curve for curve in report.slices}
    non_binding: list[str] = []
    for decision in decision_list:
        if (
            decision.action is LengthPolicyAction.MAX_OUTPUT_LENGTH_CAP
            and decision.max_output_length_tokens is not None
            and decision.max_output_length_tokens
            >= curves[decision.slice_name].max_output_length_tokens
        ):
            non_binding.append(decision.slice_name)
    unmeasured = report.unmeasured_slices
    findings: list[str] = []
    for name in missing:
        findings.append(
            f"slice {name!r} flagged tail-degradation with no recorded "
            "length-policy decision; ignoring the signal fails the run review"
        )
    for name in non_binding:
        findings.append(
            f"slice {name!r} cap does not bind: it is at or above the "
            "longest observed output in the slice, so it constrains "
            "nothing that was measured"
        )
    for name in flagged:
        if name in seen and name not in non_binding:
            findings.append(f"slice {name!r} flagged; decision recorded")
    for name in unmeasured:
        findings.append(
            f"slice {name!r} is unmeasured; no positional claim either way"
        )
    if missing or non_binding:
        verdict = RunReviewVerdict.FAIL
    elif unmeasured:
        verdict = RunReviewVerdict.UNMEASURED
    else:
        verdict = RunReviewVerdict.PASS
    return RunReview(
        verdict=verdict,
        flagged_slices=flagged,
        missing_decisions=missing,
        unmeasured_slices=unmeasured,
        findings=tuple(findings),
    )


@dataclass(frozen=True)
class ClaimSpan:
    """A verified claim located by character span in one output.

    The recording seam from a generative eval: the harness that
    extracted and verified claims supplies spans; this module turns
    them into positional records with a declared token counter, so
    position is measured, not hand-supplied.
    """

    char_start: int
    char_end: int
    status: VerificationStatus
    verification_source: str

    def __post_init__(self) -> None:
        _require_int(self.char_start, "char_start")
        _require_int(self.char_end, "char_end")
        _require_text(self.verification_source, "verification_source")
        if not isinstance(self.status, VerificationStatus):
            raise TypeError("status must be a VerificationStatus")
        if not 0 <= self.char_start < self.char_end:
            raise ValueError("claim span must satisfy 0 <= char_start < char_end")


def claims_from_spans(
    *,
    case_id: str,
    slice_name: str,
    output_text: str,
    tokenizer_id: str,
    count_tokens: Callable[[str], int],
    spans: Iterable[ClaimSpan],
) -> tuple[PositionalClaim, ...]:
    """Record positional claims from verified spans in one output.

    ``count_tokens`` is the declared tokenizer seam: token position of
    a claim is the token count of the output prefix before its span,
    and output length is the token count of the whole output. A span
    outside the output, or a counter that disagrees with itself
    (prefix longer than the whole), is refused.
    """
    _require_text(case_id, "case_id")
    _require_text(slice_name, "slice_name")
    _require_text(tokenizer_id, "tokenizer_id")
    if not isinstance(output_text, str) or not output_text:
        raise ValueError("output_text must be a non-empty string")
    output_length = count_tokens(output_text)
    _require_int(output_length, "count_tokens(output_text)")
    if output_length <= 0:
        raise ValueError("token counter returned a non-positive output length")
    claims: list[PositionalClaim] = []
    for span in spans:
        if not isinstance(span, ClaimSpan):
            raise TypeError(
                f"spans must be ClaimSpan values, got {type(span).__name__}"
            )
        if span.char_end > len(output_text):
            raise ValueError(
                f"claim span [{span.char_start}, {span.char_end}) lies "
                f"outside the {len(output_text)}-character output"
            )
        position = count_tokens(output_text[: span.char_start])
        _require_int(position, "count_tokens(prefix)")
        if not 0 <= position < output_length:
            raise ValueError(
                f"token counter places a claim at token {position} of "
                f"{output_length}; the counter disagrees with itself"
            )
        claims.append(
            PositionalClaim(
                case_id=case_id,
                slice_name=slice_name,
                token_position=position,
                output_length_tokens=output_length,
                status=span.status,
                verification_source=span.verification_source,
                tokenizer_id=tokenizer_id,
            )
        )
    if not claims:
        raise ValueError("no claim spans; nothing was recorded")
    return tuple(claims)


_CLAIM_KEYS = frozenset(
    {
        "case_id",
        "slice",
        "token_position",
        "output_length_tokens",
        "status",
        "verification_source",
        "tokenizer_id",
    }
)
_DECISION_KEYS = frozenset(
    {
        "decision_id", "slice", "action", "rationale", "report_digest",
        "max_output_length_tokens", "reanchor_interval_tokens",
        "decoding_change",
    }
)


def _strict_object(value: object, keys: frozenset[str], what: str) -> Mapping[str, object]:
    if not isinstance(value, Mapping):
        raise TypeError(f"{what} must be a JSON object")
    unknown = set(value) - keys
    if unknown:
        raise ValueError(f"{what} has unknown keys: {sorted(unknown)}")
    return value


def _claim_from_object(value: object, what: str) -> PositionalClaim:
    obj = _strict_object(value, _CLAIM_KEYS, what)
    missing = _CLAIM_KEYS - set(obj)
    if missing:
        raise ValueError(f"{what} is missing keys: {sorted(missing)}")
    raw_status = obj["status"]
    try:
        status = VerificationStatus(raw_status)
    except ValueError:
        raise ValueError(
            f"{what} status must be 'verified' or 'unverified' "
            f"(checked and failed), got {raw_status!r}"
        ) from None
    return PositionalClaim(
        case_id=_require_text(obj["case_id"], f"{what} case_id"),
        slice_name=_require_text(obj["slice"], f"{what} slice"),
        token_position=_require_int(obj["token_position"], f"{what} token_position"),
        output_length_tokens=_require_int(
            obj["output_length_tokens"], f"{what} output_length_tokens"
        ),
        status=status,
        verification_source=_require_text(
            obj["verification_source"], f"{what} verification_source"
        ),
        tokenizer_id=_require_text(obj["tokenizer_id"], f"{what} tokenizer_id"),
    )


def _decision_from_object(value: object, what: str) -> LengthPolicyDecision:
    obj = _strict_object(value, _DECISION_KEYS, what)
    missing = {
        "decision_id", "slice", "action", "rationale", "report_digest"
    } - set(obj)
    if missing:
        raise ValueError(f"{what} is missing keys: {sorted(missing)}")
    try:
        action = LengthPolicyAction(obj["action"])
    except ValueError:
        raise ValueError(
            f"{what} action must be one of "
            f"{sorted(a.value for a in LengthPolicyAction)}, got "
            f"{obj['action']!r}"
        ) from None
    cap = obj.get("max_output_length_tokens")
    interval = obj.get("reanchor_interval_tokens")
    change = obj.get("decoding_change")
    return LengthPolicyDecision(
        decision_id=_require_text(obj["decision_id"], f"{what} decision_id"),
        slice_name=_require_text(obj["slice"], f"{what} slice"),
        action=action,
        rationale=_require_text(obj["rationale"], f"{what} rationale"),
        report_digest=_require_text(obj["report_digest"], f"{what} report_digest"),
        max_output_length_tokens=(
            None if cap is None else _require_int(cap, f"{what} max_output_length_tokens")
        ),
        reanchor_interval_tokens=(
            None
            if interval is None
            else _require_int(interval, f"{what} reanchor_interval_tokens")
        ),
        decoding_change=(
            None if change is None else _require_text(change, f"{what} decoding_change")
        ),
    )


def _parse_json(text: str, what: str) -> object:
    try:
        return json.loads(text)
    except json.JSONDecodeError as e:
        raise ValueError(f"{what} is not valid JSON: {e}") from None


def claims_from_json(text: str) -> tuple[PositionalClaim, ...]:
    """Parse a JSON list of claim objects, strictly."""
    data = _parse_json(text, "claims file")
    if not isinstance(data, list):
        raise TypeError("claims file must be a JSON list of claim objects")
    return tuple(
        _claim_from_object(item, f"claims[{i}]") for i, item in enumerate(data)
    )


def decisions_from_json(text: str) -> tuple[LengthPolicyDecision, ...]:
    """Parse a JSON list of length-policy decision objects, strictly."""
    data = _parse_json(text, "decisions file")
    if not isinstance(data, list):
        raise TypeError("decisions file must be a JSON list of decision objects")
    return tuple(
        _decision_from_object(item, f"decisions[{i}]") for i, item in enumerate(data)
    )


def positional_case_from_json(
    text: str,
) -> tuple[tuple[PositionalClaim, ...], tuple[LengthPolicyDecision, ...]]:
    """Parse a run case: {"claims": [...], "decisions": [...]}.

    ``decisions`` may be omitted, which is exactly the ignoring-the-
    signal case the run review exists to fail.
    """
    data = _parse_json(text, "case file")
    obj = _strict_object(data, frozenset({"claims", "decisions"}), "case file")
    if "claims" not in obj:
        raise ValueError("case file is missing 'claims'")
    raw_claims = obj["claims"]
    if not isinstance(raw_claims, list):
        raise TypeError("case 'claims' must be a list")
    raw_decisions = obj.get("decisions", [])
    if not isinstance(raw_decisions, list):
        raise TypeError("case 'decisions' must be a list")
    claims = tuple(
        _claim_from_object(item, f"claims[{i}]") for i, item in enumerate(raw_claims)
    )
    decisions = tuple(
        _decision_from_object(item, f"decisions[{i}]")
        for i, item in enumerate(raw_decisions)
    )
    return claims, decisions


def _curve_line(curve: SliceCurve) -> str:
    bins = " ".join(
        f"[{b.lower:.2f},{b.upper:.2f})="
        + (
            "n/a"
            if b.rate is None
            else f"{b.rate:.3f}[{b.wilson_low:.3f},{b.wilson_high:.3f}]"
            f"(n={b.claims})"
        )
        for b in curve.bins
    )
    p = "n/a" if curve.p_value is None else f"{curve.p_value:.4f}"
    slope = (
        "n/a"
        if curve.slope_per_unit_position is None
        else f"{curve.slope_per_unit_position:.3f}"
    )
    diff = (
        "n/a"
        if curve.tail_minus_head is None
        else f"{curve.tail_minus_head:.3f}"
        f"[{curve.tail_minus_head_low:.3f},{curve.tail_minus_head_high:.3f}]"
    )
    cap = (
        ""
        if curve.suggested_cap_tokens is None
        else f" suggested_cap={curve.suggested_cap_tokens}tok"
    )
    return (
        f"{curve.slice_name}: verdict={curve.verdict.value} "
        f"claims={curve.claim_count} cases={curve.case_count} "
        f"overall={curve.overall_rate:.3f} slope={slope} p={p} "
        f"alpha={curve.alpha_used:.4f} tail-head={diff} "
        f"length mean={curve.mean_output_length_tokens:.0f} "
        f"median={curve.median_output_length_tokens:.0f} "
        f"max={curve.max_output_length_tokens}tok{cap} curve {bins}"
    )


def render_positional_summary(
    report: PositionalReport, review: RunReview | None = None
) -> str:
    """Human summary. Per-slice curves first; aggregate last, labeled."""
    lines = [
        (
            f"positional hallucination probe: {report.claim_count} claims, "
            f"{report.case_count} cases, {len(report.slices)} slices "
            f"(declared test: within-case permutation, "
            f"{report.policy.permutation_reps} reps, seed {report.policy.seed}; "
            f"margin {report.policy.tail_margin:.3f}; "
            f"report_digest {report.report_digest[:12]}...)"
        )
    ]
    lines.extend(_curve_line(s) for s in report.slices)
    for slice_curve in report.slices:
        lines.extend(f"  {slice_curve.slice_name}: {r}" for r in slice_curve.reasons)
    lines.append(_curve_line(report.aggregate))
    if review is not None:
        lines.append(f"run review: {review.verdict.value}")
        lines.extend(f"  {finding}" for finding in review.findings)
    return "\n".join(lines)
