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
   surface to cap, and pretending otherwise would be theater.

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

import json
import math
import random
from collections.abc import Iterable, Mapping
from dataclasses import dataclass
from enum import Enum

__all__ = [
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
    "positional_case_from_json",
    "claims_from_json",
    "decisions_from_json",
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
        raise ValueError(f"{field} must be an integer, got {type(value).__name__}")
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

    def __post_init__(self) -> None:
        _require_text(self.case_id, "case_id")
        _require_text(self.slice_name, "slice_name")
        _require_text(self.verification_source, "verification_source")
        _require_int(self.token_position, "token_position")
        _require_int(self.output_length_tokens, "output_length_tokens")
        if not isinstance(self.status, VerificationStatus):
            raise ValueError("status must be a VerificationStatus")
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
            raise ValueError("correct_for_slices must be a bool")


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
    max_output_length_tokens: int | None = None

    def __post_init__(self) -> None:
        _require_text(self.decision_id, "decision_id")
        _require_text(self.slice_name, "slice_name")
        _require_text(self.rationale, "rationale")
        if not isinstance(self.action, LengthPolicyAction):
            raise ValueError("action must be a LengthPolicyAction")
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

    if not gate:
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
    return SliceCurve(
        slice_name=name,
        claim_count=claim_count,
        case_count=case_count,
        hallucination_count=hits,
        overall_rate=overall,
        mean_output_length_tokens=mean_length,
        bins=_bins(claims, policy.bin_count),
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
            raise ValueError(
                f"claims must be PositionalClaim values, got "
                f"{type(claim).__name__}"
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
    )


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
            raise ValueError(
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
        seen.add(decision.slice_name)
    flagged = report.flagged_slices
    missing = tuple(name for name in flagged if name not in seen)
    unmeasured = report.unmeasured_slices
    findings: list[str] = []
    for name in missing:
        findings.append(
            f"slice {name!r} flagged tail-degradation with no recorded "
            "length-policy decision; ignoring the signal fails the run review"
        )
    for name in flagged:
        if name in seen:
            findings.append(f"slice {name!r} flagged; decision recorded")
    for name in unmeasured:
        findings.append(
            f"slice {name!r} is unmeasured; no positional claim either way"
        )
    if missing:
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


_CLAIM_KEYS = frozenset(
    {
        "case_id",
        "slice",
        "token_position",
        "output_length_tokens",
        "status",
        "verification_source",
    }
)
_DECISION_KEYS = frozenset(
    {"decision_id", "slice", "action", "rationale", "max_output_length_tokens"}
)


def _strict_object(value: object, keys: frozenset[str], what: str) -> Mapping[str, object]:
    if not isinstance(value, Mapping):
        raise ValueError(f"{what} must be a JSON object")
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
    )


def _decision_from_object(value: object, what: str) -> LengthPolicyDecision:
    obj = _strict_object(value, _DECISION_KEYS, what)
    missing = {"decision_id", "slice", "action", "rationale"} - set(obj)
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
    return LengthPolicyDecision(
        decision_id=_require_text(obj["decision_id"], f"{what} decision_id"),
        slice_name=_require_text(obj["slice"], f"{what} slice"),
        action=action,
        rationale=_require_text(obj["rationale"], f"{what} rationale"),
        max_output_length_tokens=(
            None if cap is None else _require_int(cap, f"{what} max_output_length_tokens")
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
        raise ValueError("claims file must be a JSON list of claim objects")
    return tuple(
        _claim_from_object(item, f"claims[{i}]") for i, item in enumerate(data)
    )


def decisions_from_json(text: str) -> tuple[LengthPolicyDecision, ...]:
    """Parse a JSON list of length-policy decision objects, strictly."""
    data = _parse_json(text, "decisions file")
    if not isinstance(data, list):
        raise ValueError("decisions file must be a JSON list of decision objects")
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
        raise ValueError("case 'claims' must be a list")
    raw_decisions = obj.get("decisions", [])
    if not isinstance(raw_decisions, list):
        raise ValueError("case 'decisions' must be a list")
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
        + ("n/a" if b.rate is None else f"{b.rate:.3f}(n={b.claims})")
        for b in curve.bins
    )
    p = "n/a" if curve.p_value is None else f"{curve.p_value:.4f}"
    slope = (
        "n/a"
        if curve.slope_per_unit_position is None
        else f"{curve.slope_per_unit_position:.3f}"
    )
    return (
        f"{curve.slice_name}: verdict={curve.verdict.value} "
        f"claims={curve.claim_count} cases={curve.case_count} "
        f"overall={curve.overall_rate:.3f} slope={slope} p={p} "
        f"alpha={curve.alpha_used:.4f} curve {bins}"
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
            f"margin {report.policy.tail_margin:.3f})"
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
