"""Comparison ledger + multiplicity control for best-of-K claims (arena#94).

A benchmark campaign tries K configurations (subsets, metrics, seed
re-rolls) and reports the best as the new baseline. With K draws from
pure noise the best crosses P<0.05 by chance alone: a winner declared
from nothing. Spiegelhalter, *The Art of Statistics* ch.10: 8,064
fMRI tests at P<0.001 produced 16 "significant" voxels in a dead
salmon, and ASA principle 4 says the number of tests done is part of
the result. This module records the search budget before results
exist and refuses to crown a winner that multiplicity control cannot
support.

Two phases, enforced by type
-----------------------------
Planning and results are separate types with a seal between them.
``PlannedComparison`` carries identity only (entry, config, kind,
variant): it can be registered before anything is evaluated because
it has no delta to record. ``ComparisonLedger.seal`` freezes the
planned set, K, and alpha; the sealed plan digest is the commitment
a campaign pins at start (in a commit, an issue, a run manifest).
Only then does ``record`` accept results, by planned entry_id.
Registering after the seal, recording before it, recording an
unplanned entry, and recording twice are all refused. A planned
comparison with no recorded result still counts in K: quietly not
reporting losers does not shrink the budget.

Why Bonferroni and not FDR
--------------------------
The claim gated here is a single crowned winner, so the error rate
that matters is family-wise: the chance that any of the K noise
draws looks like a winner. Benjamini-Hochberg controls the expected
false-discovery proportion among rejections, a different estimand,
and for a best-by-delta claim under heterogeneous standard errors
its adjusted value can pass where Bonferroni refuses; it is also
inflated by padding the ledger with near-duplicate comparisons and
needs independence or PRDS dependence structure that configs sharing
a baseline and dataset do not promise. Bonferroni needs no
dependence assumption and padding only makes it stricter. The issue
allows Bonferroni or FDR; this gate chooses Bonferroni and says why.

Rules enforced here:

1. Every comparison is planned before any claim: configuration,
   subset, metric, and seed re-roll entries are distinct planned
   identities, unique by entry_id and by (config_id, kind, variant).
2. K is immutable once the campaign starts. The ledger is a frozen
   value; ``register`` returns a new ledger and only before
   ``seal``; there is no removal operation. The plan digest is
   order-insensitive SHA-256 over campaign, alpha, and planned
   identities. ``evaluate_claim`` requires the ``expected_digest``
   pin: without an out-of-band campaign-start commitment the claim
   fails as ``unpinned_plan``, and a rebuilt ledger with shrunken
   K, different alpha, or swapped identities fails as
   ``digest_mismatch``. The pin is never read from the case file
   itself; a pin stored beside the plan it pins is self-attestation.
3. The one-sided p-value is derived from delta / standard_error
   inside this module, never supplied by the caller, so a large
   delta with a huge standard error cannot arrive wearing a small
   hand-written p-value. Direction is one-sided by design: the
   claim is "better than baseline", declared before results.
4. An unregistered claim is a gate failure, not a softer violation.
   So are claiming a planned entry with no recorded result, claiming
   an entry that is not the best recorded delta, and a tie for best.
5. The report prints K next to the headline delta, always, crowned
   or refused, names the uncorrected best with raw and adjusted
   p-values, states the delta that would have been required to
   pass, and carries its assumptions in the artifact itself.

Honesty limits: the ledger records the comparisons it is told about.
A campaign that evaluates configurations off-ledger defeats any
ledger; the sealed digest pin makes the declared budget checkable
against a campaign-start commitment, it cannot observe undeclared
runs. The p-value derivation assumes the delta estimator is
approximately normal with the recorded standard error, and the
standard error itself is caller-recorded: a shrunken standard error
manufactures significance, which is why results attach to planned
identities a reviewer can audit. The crowned delta is the selected
maximum and is biased upward as an effect estimate; the gate
controls the crowning decision, not the estimate.
"""

from __future__ import annotations

import hashlib
import json
import math
import unicodedata
from dataclasses import dataclass, field
from enum import Enum

__all__ = [
    "CampaignCase",
    "ClaimReport",
    "ComparisonKind",
    "ComparisonLedger",
    "ComparisonLedgerError",
    "Finding",
    "FindingKind",
    "PlannedComparison",
    "RecordedResult",
    "Verdict",
    "adjusted_p",
    "case_from_json",
    "evaluate_claim",
    "one_sided_p",
    "plan_from_json",
    "render_summary",
    "required_delta",
]

ASSUMPTIONS: tuple[str, ...] = (
    "one-sided claim declared before results: better than baseline",
    (
        "delta estimator approximately normal with the recorded "
        "standard error; the standard error is caller-recorded"
    ),
    (
        "Bonferroni control over the planned K; valid under arbitrary "
        "dependence between comparisons"
    ),
    (
        "off-ledger evaluations are invisible; the sealed plan digest "
        "pin is the check against retroactive K shrinking"
    ),
    (
        "the crowned delta is the selected maximum, biased upward as "
        "an effect estimate"
    ),
)


class ComparisonLedgerError(ValueError):
    """Raised when a ledger, plan, result, or case is malformed."""


class Verdict(Enum):
    PASS = "pass"
    FAIL = "fail"
    UNKNOWN = "unknown"


class ComparisonKind(Enum):
    CONFIG = "config"
    SUBSET = "subset"
    METRIC = "metric"
    SEED_REROLL = "seed_reroll"


class FindingKind(Enum):
    WINNER_CROWNED = "winner_crowned"
    MULTIPLICITY_REFUSED = "multiplicity_refused"
    NOT_SIGNIFICANT = "not_significant"
    UNREGISTERED_CLAIM = "unregistered_claim"
    MISSING_RESULT = "missing_result"
    NOT_BEST = "not_best"
    TIE_FOR_BEST = "tie_for_best"
    LEDGER_NOT_SEALED = "ledger_not_sealed"
    DIGEST_MISMATCH = "digest_mismatch"
    UNPINNED_PLAN = "unpinned_plan"
    INCOMPLETE_RESULTS = "incomplete_results"
    EMPTY_LEDGER = "empty_ledger"


def _check_id(name: str, value: object) -> str:
    if not isinstance(value, str) or not value or value != value.strip():
        raise ComparisonLedgerError(
            f"{name} must be a non-empty string without surrounding "
            f"whitespace, got {value!r}"
        )
    if any(
        ord(char) < 0x20
        or ord(char) == 0x7F
        or char.isspace()
        or unicodedata.category(char) == "Cf"
        for char in value
    ):
        raise ComparisonLedgerError(
            f"{name} must not contain control characters, got {value!r}"
        )
    return value


def _check_finite(name: str, value: object) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ComparisonLedgerError(f"{name} must be a number, got {value!r}")
    try:
        number = float(value)
    except OverflowError:
        raise ComparisonLedgerError(
            f"{name} must be finite, got an integer too large to represent"
        ) from None
    if not math.isfinite(number):
        raise ComparisonLedgerError(f"{name} must be finite, got {value!r}")
    return number


def _check_alpha(value: object) -> float:
    alpha = _check_finite("alpha", value)
    if not 0.0 < alpha <= 0.5:
        raise ComparisonLedgerError(
            f"alpha must be in (0, 0.5], got {alpha!r}: a gate that "
            "accepts a coin flip or worse is not a gate"
        )
    return alpha


def _check_standard_error(value: object) -> float:
    standard_error = _check_finite("standard_error", value)
    if standard_error <= 0.0:
        raise ComparisonLedgerError(
            f"standard_error must be positive, got {standard_error!r}"
        )
    return standard_error


def one_sided_p(delta: float, standard_error: float) -> float:
    """One-sided p for H1: delta > 0 under a normal approximation.

    Uses erfc so large z values keep a nonzero, accurate tail instead
    of collapsing to exactly 0.0 through 1 - Phi(z) cancellation.
    """
    delta = _check_finite("delta", delta)
    standard_error = _check_standard_error(standard_error)
    z = delta / standard_error
    return 0.5 * math.erfc(z / math.sqrt(2.0))


def adjusted_p(raw_p: float, comparison_count: int) -> float:
    """Bonferroni adjusted p over the planned K."""
    if isinstance(comparison_count, bool) or comparison_count < 1:
        raise ComparisonLedgerError(
            f"comparison_count must be at least 1, got {comparison_count!r}"
        )
    raw_p = _check_finite("raw_p", raw_p)
    if not 0.0 <= raw_p <= 1.0:
        raise ComparisonLedgerError(f"raw_p must be in [0, 1], got {raw_p!r}")
    return min(1.0, comparison_count * raw_p)


def required_delta(
    standard_error: float, alpha: float, comparison_count: int
) -> float:
    """Smallest delta that would pass Bonferroni at this SE and K."""
    standard_error = _check_standard_error(standard_error)
    alpha = _check_alpha(alpha)
    if isinstance(comparison_count, bool) or comparison_count < 1:
        raise ComparisonLedgerError(
            f"comparison_count must be at least 1, got {comparison_count!r}"
        )
    # Solve one_sided_p(z, 1) == alpha / K by bisection on the tail
    # directly: inv_cdf(1 - alpha/K) rounds to inv_cdf(1.0) for tiny
    # alpha and crashes on valid input.
    target = alpha / comparison_count
    low, high = 0.0, 40.0
    for _ in range(200):
        mid = (low + high) / 2.0
        if one_sided_p(mid, 1.0) > target:
            low = mid
        else:
            high = mid
    return high * standard_error


@dataclass(frozen=True)
class PlannedComparison:
    """One comparison declared before evaluation: identity only.

    No delta, no standard error: a plan that cannot carry results
    can be sealed before results exist, which is the whole point.
    ``variant`` names what distinguishes repeats of one config: the
    seed for a seed re-roll, the subset, the metric name.
    """

    entry_id: str
    config_id: str
    kind: ComparisonKind
    variant: str

    def __post_init__(self) -> None:
        object.__setattr__(self, "entry_id", _check_id("entry_id", self.entry_id))
        object.__setattr__(self, "config_id", _check_id("config_id", self.config_id))
        if not isinstance(self.kind, ComparisonKind):
            raise ComparisonLedgerError(
                f"kind must be a ComparisonKind, got {self.kind!r}"
            )
        object.__setattr__(self, "variant", _check_id("variant", self.variant))

    @property
    def identity(self) -> tuple[str, ComparisonKind, str]:
        return (self.config_id, self.kind, self.variant)

    def to_dict(self) -> dict[str, object]:
        return {
            "entry_id": self.entry_id,
            "config_id": self.config_id,
            "kind": self.kind.value,
            "variant": self.variant,
        }


@dataclass(frozen=True)
class RecordedResult:
    """A result attached to a planned entry after the seal."""

    entry_id: str
    delta: float
    standard_error: float

    def __post_init__(self) -> None:
        object.__setattr__(self, "entry_id", _check_id("entry_id", self.entry_id))
        object.__setattr__(self, "delta", _check_finite("delta", self.delta))
        object.__setattr__(
            self, "standard_error", _check_standard_error(self.standard_error)
        )

    @property
    def z(self) -> float:
        return self.delta / self.standard_error

    @property
    def raw_p(self) -> float:
        return one_sided_p(self.delta, self.standard_error)

    def to_dict(self) -> dict[str, object]:
        return {
            "entry_id": self.entry_id,
            "delta": self.delta,
            "standard_error": self.standard_error,
            "z": self.z,
            "raw_p": self.raw_p,
        }


@dataclass(frozen=True)
class ComparisonLedger:
    """The campaign search budget: plan, seal, then record results.

    Frozen value object. ``register``, ``seal``, and ``record`` each
    return a new ledger. Registration closes at the seal; recording
    opens at the seal and accepts only planned entry_ids, once each.
    There is deliberately no removal or replacement operation, and
    planned entries without results still count in K.
    """

    campaign_id: str
    alpha: float = 0.05
    planned: tuple[PlannedComparison, ...] = ()
    results: tuple[RecordedResult, ...] = ()
    sealed: bool = False

    def __post_init__(self) -> None:
        object.__setattr__(
            self, "campaign_id", _check_id("campaign_id", self.campaign_id)
        )
        alpha = _check_alpha(self.alpha)
        object.__setattr__(self, "alpha", alpha)
        if not isinstance(self.sealed, bool):
            raise ComparisonLedgerError(
                f"sealed must be a bool, got {self.sealed!r}"
            )
        planned = tuple(self.planned)
        seen_ids: set[str] = set()
        seen_identities: set[tuple[str, ComparisonKind, str]] = set()
        for entry in planned:
            if not isinstance(entry, PlannedComparison):
                raise ComparisonLedgerError(
                    f"planned must hold PlannedComparison values, got {entry!r}"
                )
            if entry.entry_id in seen_ids:
                raise ComparisonLedgerError(
                    f"duplicate entry_id {entry.entry_id!r}: each planned "
                    "comparison registers once"
                )
            if entry.identity in seen_identities:
                raise ComparisonLedgerError(
                    f"duplicate planned identity {entry.identity!r}: the "
                    "same config, kind, and variant planned twice is one "
                    "comparison wearing two ids"
                )
            seen_ids.add(entry.entry_id)
            seen_identities.add(entry.identity)
        object.__setattr__(self, "planned", planned)
        results = tuple(self.results)
        if results and not self.sealed:
            raise ComparisonLedgerError(
                "results cannot exist before the seal: plan first, seal, "
                "then record"
            )
        seen_results: set[str] = set()
        for result in results:
            if not isinstance(result, RecordedResult):
                raise ComparisonLedgerError(
                    f"results must hold RecordedResult values, got {result!r}"
                )
            if result.entry_id not in seen_ids:
                raise ComparisonLedgerError(
                    f"result for unplanned entry {result.entry_id!r}: "
                    "unregistered comparisons cannot enter the ledger"
                )
            if result.entry_id in seen_results:
                raise ComparisonLedgerError(
                    f"duplicate result for entry {result.entry_id!r}"
                )
            seen_results.add(result.entry_id)
        object.__setattr__(self, "results", results)

    @property
    def comparison_count(self) -> int:
        """K: planned comparisons, recorded or not. Part of the result."""
        return len(self.planned)

    @property
    def unrecorded_count(self) -> int:
        return len(self.planned) - len(self.results)

    def register(self, entry: PlannedComparison) -> ComparisonLedger:
        if self.sealed:
            raise ComparisonLedgerError(
                "ledger is sealed: K is immutable once the campaign "
                "starts; a new comparison starts a new campaign ledger"
            )
        return ComparisonLedger(
            campaign_id=self.campaign_id,
            alpha=self.alpha,
            planned=self.planned + (entry,),
            results=self.results,
            sealed=False,
        )

    def seal(self) -> ComparisonLedger:
        return ComparisonLedger(
            campaign_id=self.campaign_id,
            alpha=self.alpha,
            planned=self.planned,
            results=self.results,
            sealed=True,
        )

    def record(
        self, entry_id: str, delta: float, standard_error: float
    ) -> ComparisonLedger:
        if not self.sealed:
            raise ComparisonLedgerError(
                "ledger is not sealed: seal the plan before recording "
                "results, so K and alpha are committed first"
            )
        result = RecordedResult(
            entry_id=entry_id, delta=delta, standard_error=standard_error
        )
        return ComparisonLedger(
            campaign_id=self.campaign_id,
            alpha=self.alpha,
            planned=self.planned,
            results=self.results + (result,),
            sealed=True,
        )

    @property
    def digest(self) -> str:
        """SHA-256 commitment to the plan: campaign, alpha, identities.

        Order-insensitive (planned entries sorted by entry_id) and
        result-free, so the digest computed at campaign start equals
        the digest at claim time for the same plan, and any shrunken
        K, changed alpha, or swapped identity digests differently.
        Pin it at campaign start; pass it back as ``expected_digest``.
        """
        canonical = json.dumps(
            {
                "campaign_id": self.campaign_id,
                "alpha": self.alpha,
                "planned": [
                    entry.to_dict()
                    for entry in sorted(self.planned, key=lambda e: e.entry_id)
                ],
            },
            sort_keys=True,
            separators=(",", ":"),
        )
        return hashlib.sha256(canonical.encode("utf-8")).hexdigest()

    def planned_entry(self, entry_id: str) -> PlannedComparison | None:
        for entry in self.planned:
            if entry.entry_id == entry_id:
                return entry
        return None

    def result(self, entry_id: str) -> RecordedResult | None:
        for result in self.results:
            if result.entry_id == entry_id:
                return result
        return None


# Mint token: only evaluate_claim holds it, so a ClaimReport cannot
# be constructed directly by a caller who wants a crowned winner
# without the gate. Consistency invariants in ClaimReport.__post_init__
# additionally refuse contradictory reports built by any other path
# (for example dataclasses.replace on a genuine refusal).
_REPORT_MINT: object = object()


@dataclass(frozen=True)
class Finding:
    kind: FindingKind
    detail: str

    def __post_init__(self) -> None:
        if not isinstance(self.kind, FindingKind):
            raise ComparisonLedgerError(
                f"finding kind must be a FindingKind, got {self.kind!r}"
            )
        if not isinstance(self.detail, str) or not self.detail.strip():
            raise ComparisonLedgerError(
                f"finding detail must be non-empty text, "
                f"got {self.detail!r}"
            )

    def to_dict(self) -> dict[str, object]:
        return {"kind": self.kind.value, "detail": self.detail}


@dataclass(frozen=True)
class ClaimReport:
    """The gate artifact. Minted only by evaluate_claim.

    Invariants live in the type, like every sibling type in this
    module: a PASS report with an adjusted p above alpha, no digest
    pin, unrecorded planned comparisons, a claimed entry that is not
    the uncorrected best, or findings other than WINNER_CROWNED is
    not a legal value and cannot be constructed.
    """

    campaign_id: str
    verdict: Verdict
    comparison_count: int
    unrecorded_count: int
    alpha: float
    ledger_digest: str
    claimed_entry_id: str
    uncorrected_best_entry_id: str | None
    uncorrected_best_delta: float | None
    uncorrected_best_raw_p: float | None
    claimed_raw_p: float | None
    claimed_adjusted_p: float | None
    required_delta_to_pass: float | None
    digest_pinned: bool
    findings: tuple[Finding, ...]
    assumptions: tuple[str, ...] = ASSUMPTIONS
    _mint: object = field(default=None, repr=False, compare=False)

    def __post_init__(self) -> None:
        if self._mint is not _REPORT_MINT:
            raise ComparisonLedgerError(
                "ClaimReport is minted by evaluate_claim only; a "
                "report constructed directly crowns nobody"
            )
        object.__setattr__(
            self, "campaign_id", _check_id("campaign_id", self.campaign_id)
        )
        object.__setattr__(
            self,
            "claimed_entry_id",
            _check_id("claimed_entry_id", self.claimed_entry_id),
        )
        if self.uncorrected_best_entry_id is not None:
            object.__setattr__(
                self,
                "uncorrected_best_entry_id",
                _check_id(
                    "uncorrected_best_entry_id",
                    self.uncorrected_best_entry_id,
                ),
            )
        if not isinstance(self.verdict, Verdict):
            raise ComparisonLedgerError(
                f"verdict must be a Verdict, got {self.verdict!r}"
            )
        object.__setattr__(self, "alpha", _check_alpha(self.alpha))
        for name in ("comparison_count", "unrecorded_count"):
            value = getattr(self, name)
            if isinstance(value, bool) or not isinstance(value, int):
                raise ComparisonLedgerError(
                    f"{name} must be an integer, got {value!r}"
                )
        if self.comparison_count < 0:
            raise ComparisonLedgerError(
                f"comparison_count must be >= 0, "
                f"got {self.comparison_count!r}"
            )
        if not 0 <= self.unrecorded_count <= self.comparison_count:
            raise ComparisonLedgerError(
                f"unrecorded_count {self.unrecorded_count!r} is outside "
                f"[0, K={self.comparison_count}]"
            )
        if not isinstance(self.digest_pinned, bool):
            raise ComparisonLedgerError(
                f"digest_pinned must be a bool, got {self.digest_pinned!r}"
            )
        if (
            not isinstance(self.ledger_digest, str)
            or len(self.ledger_digest) != 64
            or any(c not in "0123456789abcdef" for c in self.ledger_digest)
        ):
            raise ComparisonLedgerError(
                f"ledger_digest must be a sha256 hex digest, "
                f"got {self.ledger_digest!r}"
            )
        if self.assumptions != ASSUMPTIONS:
            raise ComparisonLedgerError(
                "assumptions are part of the artifact and cannot be "
                "stripped or rewritten"
            )
        if (
            not isinstance(self.findings, tuple)
            or not self.findings
            or not all(isinstance(f, Finding) for f in self.findings)
        ):
            raise ComparisonLedgerError(
                f"findings must be a non-empty tuple of Finding, "
                f"got {self.findings!r}"
            )
        for name in (
            "uncorrected_best_raw_p",
            "claimed_raw_p",
            "claimed_adjusted_p",
        ):
            value = getattr(self, name)
            if value is not None:
                checked = _check_finite(name, value)
                if not 0.0 <= checked <= 1.0:
                    raise ComparisonLedgerError(
                        f"{name} must be in [0, 1], got {checked!r}"
                    )
                object.__setattr__(self, name, checked)
        if self.uncorrected_best_delta is not None:
            object.__setattr__(
                self,
                "uncorrected_best_delta",
                _check_finite(
                    "uncorrected_best_delta", self.uncorrected_best_delta
                ),
            )
        if self.required_delta_to_pass is not None and not (
            isinstance(self.required_delta_to_pass, (int, float))
            and not isinstance(self.required_delta_to_pass, bool)
            and self.required_delta_to_pass > 0
        ):
            raise ComparisonLedgerError(
                f"required_delta_to_pass must be positive, "
                f"got {self.required_delta_to_pass!r}"
            )
        if (
            self.claimed_raw_p is not None
            and self.claimed_adjusted_p is not None
            and self.comparison_count >= 1
            and not math.isclose(
                self.claimed_adjusted_p,
                min(1.0, self.comparison_count * self.claimed_raw_p),
                rel_tol=1e-12,
                abs_tol=1e-15,
            )
        ):
            raise ComparisonLedgerError(
                "claimed_adjusted_p is not the Bonferroni adjustment "
                "of claimed_raw_p over K"
            )
        kinds = tuple(f.kind for f in self.findings)
        if self.verdict is Verdict.PASS:
            if kinds != (FindingKind.WINNER_CROWNED,):
                raise ComparisonLedgerError(
                    "a PASS report carries exactly the WINNER_CROWNED "
                    "finding"
                )
            if not self.digest_pinned:
                raise ComparisonLedgerError(
                    "a PASS report requires the digest pin"
                )
            if self.comparison_count < 1 or self.unrecorded_count != 0:
                raise ComparisonLedgerError(
                    "a PASS report requires K >= 1 with every planned "
                    "comparison recorded"
                )
            if self.claimed_entry_id != self.uncorrected_best_entry_id:
                raise ComparisonLedgerError(
                    "a PASS report crowns the uncorrected best entry"
                )
            if (
                self.claimed_adjusted_p is None
                or self.claimed_adjusted_p > self.alpha
            ):
                raise ComparisonLedgerError(
                    "a PASS report requires adjusted p <= alpha"
                )
        elif FindingKind.WINNER_CROWNED in kinds:
            raise ComparisonLedgerError(
                "WINNER_CROWNED belongs to a PASS report only"
            )
        if self.verdict is Verdict.UNKNOWN and (
            self.comparison_count != 0
            or kinds != (FindingKind.EMPTY_LEDGER,)
        ):
            raise ComparisonLedgerError(
                "UNKNOWN is the empty-ledger verdict only"
            )
        if self.verdict is Verdict.FAIL and self.comparison_count < 1:
            raise ComparisonLedgerError(
                "a FAIL report requires K >= 1; K=0 is UNKNOWN"
            )

    @property
    def headline(self) -> str:
        """Headline delta with K beside it, crowned or refused."""
        if self.uncorrected_best_entry_id is None:
            return (
                f"no recorded results over K={self.comparison_count} "
                "planned comparisons; no headline delta exists"
            )
        recorded = self.comparison_count - self.unrecorded_count
        return (
            f"best recorded delta {self.uncorrected_best_delta:+.4g} "
            f"({self.uncorrected_best_entry_id}) among {recorded} "
            f"recorded of K={self.comparison_count} planned "
            f"comparisons at alpha={self.alpha:g}"
        )

    def to_dict(self) -> dict[str, object]:
        return {
            "campaign_id": self.campaign_id,
            "verdict": self.verdict.value,
            "comparison_count": self.comparison_count,
            "unrecorded_count": self.unrecorded_count,
            "alpha": self.alpha,
            "method": "bonferroni",
            "ledger_digest": self.ledger_digest,
            "claimed_entry_id": self.claimed_entry_id,
            "uncorrected_best_entry_id": self.uncorrected_best_entry_id,
            "uncorrected_best_delta": self.uncorrected_best_delta,
            "uncorrected_best_raw_p": self.uncorrected_best_raw_p,
            "claimed_raw_p": self.claimed_raw_p,
            "claimed_adjusted_p": self.claimed_adjusted_p,
            "required_delta_to_pass": self.required_delta_to_pass,
            "digest_pinned": self.digest_pinned,
            "headline": self.headline,
            "findings": [f.to_dict() for f in self.findings],
            "assumptions": list(self.assumptions),
        }


def evaluate_claim(
    ledger: ComparisonLedger,
    claimed_entry_id: str,
    expected_digest: str | None = None,
) -> ClaimReport:
    """Gate one best-config claim against the sealed ledger.

    PASS only when the ledger is sealed, the required out-of-band
    digest pin matches the plan, the claim names a planned entry with a recorded
    result, that entry is the unique best recorded delta, and its
    Bonferroni adjusted p-value over the planned K survives alpha.
    Every refusal still reports the uncorrected best and K.
    """
    if not isinstance(ledger, ComparisonLedger):
        raise ComparisonLedgerError(
            f"ledger must be a ComparisonLedger, got {ledger!r}"
        )
    claimed_entry_id = _check_id("claimed_entry_id", claimed_entry_id)
    if expected_digest is not None:
        expected_digest = _check_id("expected_digest", expected_digest)
    best: RecordedResult | None = None
    if ledger.results:
        best = max(ledger.results, key=lambda r: r.delta)
    claimed_plan = ledger.planned_entry(claimed_entry_id)
    claimed = ledger.result(claimed_entry_id)
    k = ledger.comparison_count

    def report(verdict: Verdict, findings: tuple[Finding, ...]) -> ClaimReport:
        return ClaimReport(
            campaign_id=ledger.campaign_id,
            verdict=verdict,
            comparison_count=k,
            unrecorded_count=ledger.unrecorded_count,
            alpha=ledger.alpha,
            ledger_digest=ledger.digest,
            claimed_entry_id=claimed_entry_id,
            uncorrected_best_entry_id=best.entry_id if best else None,
            uncorrected_best_delta=best.delta if best else None,
            uncorrected_best_raw_p=best.raw_p if best else None,
            claimed_raw_p=claimed.raw_p if claimed else None,
            claimed_adjusted_p=(
                adjusted_p(claimed.raw_p, k) if claimed and k else None
            ),
            required_delta_to_pass=(
                required_delta(claimed.standard_error, ledger.alpha, k)
                if claimed and k
                else None
            ),
            digest_pinned=expected_digest is not None,
            findings=findings,
            _mint=_REPORT_MINT,
        )

    if k == 0:
        return report(
            Verdict.UNKNOWN,
            (
                Finding(
                    FindingKind.EMPTY_LEDGER,
                    "no comparisons planned; a best-config claim over "
                    "K=0 is unmeasured, never a vacuous pass",
                ),
            ),
        )
    if not ledger.sealed:
        return report(
            Verdict.FAIL,
            (
                Finding(
                    FindingKind.LEDGER_NOT_SEALED,
                    f"K={k} is not sealed; seal the plan before "
                    "recording results or claiming, so K and alpha "
                    "are committed before outcomes exist",
                ),
            ),
        )
    if expected_digest is not None and expected_digest != ledger.digest:
        return report(
            Verdict.FAIL,
            (
                Finding(
                    FindingKind.DIGEST_MISMATCH,
                    f"plan digest {ledger.digest} does not match the "
                    f"pinned campaign-start digest {expected_digest}; "
                    f"the planned set (K={k}), alpha, or identities "
                    "changed after the commitment, so no winner is "
                    "crowned from this ledger",
                ),
            ),
        )
    if expected_digest is None:
        return report(
            Verdict.FAIL,
            (
                Finding(
                    FindingKind.UNPINNED_PLAN,
                    f"no campaign-start digest pin supplied for K={k} "
                    f"(plan digest {ledger.digest}); without an "
                    "out-of-band pin, retroactive K shrinking is a "
                    "file edit, so no winner is crowned. Pin the "
                    "digest when the plan is sealed and pass it back "
                    "as expected_digest",
                ),
            ),
        )
    if claimed_plan is None:
        return report(
            Verdict.FAIL,
            (
                Finding(
                    FindingKind.UNREGISTERED_CLAIM,
                    f"claimed entry {claimed_entry_id!r} was not planned "
                    f"in the sealed ledger (K={k}); unregistered "
                    "comparisons are a gate failure",
                ),
            ),
        )
    if claimed is None or best is None:
        return report(
            Verdict.FAIL,
            (
                Finding(
                    FindingKind.MISSING_RESULT,
                    f"claimed entry {claimed_entry_id!r} is planned "
                    f"(K={k}) but has no recorded result; a claim "
                    "without a result crowns nothing",
                ),
            ),
        )
    if ledger.unrecorded_count > 0:
        return report(
            Verdict.FAIL,
            (
                Finding(
                    FindingKind.INCOMPLETE_RESULTS,
                    f"{ledger.unrecorded_count} of K={k} planned "
                    "comparisons have no recorded result; best among "
                    "the recorded subset is not best of the planned "
                    "campaign, so no winner is crowned until every "
                    "planned comparison reports",
                ),
            ),
        )
    tied = [r for r in ledger.results if r.delta == best.delta]
    if len(tied) > 1:
        names = ", ".join(sorted(r.entry_id for r in tied))
        return report(
            Verdict.FAIL,
            (
                Finding(
                    FindingKind.TIE_FOR_BEST,
                    f"tie for best delta {best.delta:+.4g} among {names} "
                    f"over K={k} planned comparisons; a tie crowns nobody",
                ),
            ),
        )
    if claimed.entry_id != best.entry_id:
        return report(
            Verdict.FAIL,
            (
                Finding(
                    FindingKind.NOT_BEST,
                    f"claimed {claimed.entry_id!r} delta "
                    f"{claimed.delta:+.4g} is not the best recorded "
                    f"delta {best.delta:+.4g} ({best.entry_id}) over "
                    f"K={k} planned comparisons",
                ),
            ),
        )
    claimed_adjusted = adjusted_p(claimed.raw_p, k)
    needed = required_delta(claimed.standard_error, ledger.alpha, k)
    if claimed_adjusted <= ledger.alpha:
        return report(
            Verdict.PASS,
            (
                Finding(
                    FindingKind.WINNER_CROWNED,
                    f"{claimed.entry_id} delta {claimed.delta:+.4g} over "
                    f"K={k} planned comparisons: raw "
                    f"p={claimed.raw_p:.4g}, Bonferroni adjusted "
                    f"p={claimed_adjusted:.4g} <= alpha={ledger.alpha:g}",
                ),
            ),
        )
    if claimed.raw_p <= ledger.alpha:
        return report(
            Verdict.FAIL,
            (
                Finding(
                    FindingKind.MULTIPLICITY_REFUSED,
                    f"uncorrected best {claimed.entry_id} delta "
                    f"{claimed.delta:+.4g} over K={k} planned "
                    f"comparisons looks significant raw "
                    f"(p={claimed.raw_p:.4g} <= alpha={ledger.alpha:g}) "
                    f"but Bonferroni adjusted p={claimed_adjusted:.4g} "
                    f"> alpha; at this standard error a delta of at "
                    f"least {needed:+.4g} was required to crown a "
                    "winner from a best-of-K search. Legitimate next "
                    "moves: a fresh pre-registered confirmation run, "
                    "more data per config, or a smaller planned K "
                    "next campaign. Re-rolling seeds, splitting the "
                    "campaign, or raising alpha after seeing results "
                    "manufactures the winner this gate exists to refuse",
                ),
            ),
        )
    return report(
        Verdict.FAIL,
        (
            Finding(
                FindingKind.NOT_SIGNIFICANT,
                f"best {claimed.entry_id} delta {claimed.delta:+.4g} "
                f"over K={k} planned comparisons is not significant "
                f"even uncorrected (raw p={claimed.raw_p:.4g} > "
                f"alpha={ledger.alpha:g}); adjusted "
                f"p={claimed_adjusted:.4g}; a delta of at least "
                f"{needed:+.4g} was required at this standard error",
            ),
        ),
    )


def render_summary(report: ClaimReport) -> str:
    lines = [
        (
            f"comparison-ledger {report.campaign_id}: "
            f"{report.verdict.value.upper()}"
        ),
        f"  {report.headline}",
        (
            f"  method=bonferroni alpha={report.alpha:g} "
            f"unrecorded={report.unrecorded_count} "
            f"digest_pinned={'yes' if report.digest_pinned else 'no'} "
            f"plan_digest={report.ledger_digest}"
        ),
    ]
    if report.uncorrected_best_raw_p is not None:
        lines.append(
            f"  uncorrected best raw one-sided "
            f"p={report.uncorrected_best_raw_p:.4g}"
        )
    if report.claimed_adjusted_p is not None:
        lines.append(
            f"  claimed {report.claimed_entry_id} Bonferroni adjusted "
            f"one-sided p={report.claimed_adjusted_p:.4g}"
        )
    if report.required_delta_to_pass is not None:
        lines.append(
            f"  required delta to pass at claimed standard error: "
            f"{report.required_delta_to_pass:+.4g}"
        )
    for finding in report.findings:
        lines.append(f"  [{finding.kind.value}] {finding.detail}")
    lines.append("  assumptions:")
    for assumption in report.assumptions:
        lines.append(f"    - {assumption}")
    return "\n".join(lines)


@dataclass(frozen=True)
class CampaignCase:
    """A recorded campaign: sealed plan, results, and the claim.

    The digest pin is deliberately not a case field: a pin stored
    beside the plan it pins is self-attestation. Callers pass the
    campaign-start digest out of band to ``evaluate_claim``.
    """

    ledger: ComparisonLedger
    claimed_entry_id: str

    def __post_init__(self) -> None:
        if not isinstance(self.ledger, ComparisonLedger):
            raise ComparisonLedgerError(
                f"ledger must be a ComparisonLedger, got {self.ledger!r}"
            )
        object.__setattr__(
            self,
            "claimed_entry_id",
            _check_id("claimed_entry_id", self.claimed_entry_id),
        )


def _as_object(value: object, label: str) -> dict[str, object]:
    if not isinstance(value, dict):
        raise ComparisonLedgerError(f"{label} must be a JSON object")
    result: dict[str, object] = {}
    for key, item in value.items():
        if not isinstance(key, str):
            raise ComparisonLedgerError(f"{label} keys must be strings")
        result[key] = item
    return result


def _reject_unknown(
    obj: dict[str, object], allowed: frozenset[str], label: str
) -> None:
    unknown = sorted(set(obj) - allowed)
    if unknown:
        raise ComparisonLedgerError(
            f"{label} has unknown keys {unknown}; allowed: {sorted(allowed)}"
        )


def _required(obj: dict[str, object], key: str, label: str) -> object:
    if key not in obj:
        raise ComparisonLedgerError(f"{label} is missing required key {key!r}")
    return obj[key]


def _no_duplicate_keys(pairs: list[tuple[str, object]]) -> dict[str, object]:
    obj: dict[str, object] = {}
    for key, value in pairs:
        if key in obj:
            raise ComparisonLedgerError(
                f"duplicate JSON key {key!r}: a case file that says two "
                "things about one field is refused, never last-wins"
            )
        obj[key] = value
    return obj


_KIND_BY_VALUE: dict[str, ComparisonKind] = {k.value: k for k in ComparisonKind}


def case_from_json(text: str) -> CampaignCase:
    """Parse a recorded campaign case. Strict, no silent defaults.

    The file spells the two phases separately: ``planned`` identities
    are registered and sealed, then ``results`` attach by entry_id.
    ``alpha`` and per-entry ``kind`` and ``variant`` are required, so
    pre-specification is declared, never defaulted. Duplicate JSON
    keys are refused. The digest pin is not a case field: callers
    pass the campaign-start digest out of band to
    ``evaluate_claim``, and an unpinned claim cannot pass.
    """
    try:
        parsed: object = json.loads(text, object_pairs_hook=_no_duplicate_keys)
    except ComparisonLedgerError:
        raise
    except (ValueError, RecursionError) as exc:
        raise ComparisonLedgerError(f"case is not valid JSON: {exc}") from exc
    root = _as_object(parsed, "case")
    _reject_unknown(
        root,
        frozenset(
            {
                "campaign_id",
                "alpha",
                "planned",
                "results",
                "claimed_entry_id",
            }
        ),
        "case",
    )
    campaign_id = _check_id("campaign_id", _required(root, "campaign_id", "case"))
    alpha = _check_finite("alpha", _required(root, "alpha", "case"))
    raw_planned = _required(root, "planned", "case")
    if not isinstance(raw_planned, list):
        raise ComparisonLedgerError("planned must be a JSON array")
    ledger = ComparisonLedger(campaign_id=campaign_id, alpha=alpha)
    for index, raw_entry in enumerate(raw_planned):
        label = f"planned[{index}]"
        obj = _as_object(raw_entry, label)
        _reject_unknown(
            obj,
            frozenset({"entry_id", "config_id", "kind", "variant"}),
            label,
        )
        kind_value = _required(obj, "kind", label)
        if not isinstance(kind_value, str) or kind_value not in _KIND_BY_VALUE:
            raise ComparisonLedgerError(
                f"{label}.kind must be one of {sorted(_KIND_BY_VALUE)}, "
                f"got {kind_value!r}"
            )
        ledger = ledger.register(
            PlannedComparison(
                entry_id=_check_id("entry_id", _required(obj, "entry_id", label)),
                config_id=_check_id(
                    "config_id", _required(obj, "config_id", label)
                ),
                kind=_KIND_BY_VALUE[kind_value],
                variant=_check_id("variant", _required(obj, "variant", label)),
            )
        )
    ledger = ledger.seal()
    raw_results = _required(root, "results", "case")
    if not isinstance(raw_results, list):
        raise ComparisonLedgerError("results must be a JSON array")
    for index, raw_result in enumerate(raw_results):
        label = f"results[{index}]"
        obj = _as_object(raw_result, label)
        _reject_unknown(
            obj, frozenset({"entry_id", "delta", "standard_error"}), label
        )
        ledger = ledger.record(
            entry_id=_check_id("entry_id", _required(obj, "entry_id", label)),
            delta=_check_finite("delta", _required(obj, "delta", label)),
            standard_error=_check_finite(
                "standard_error", _required(obj, "standard_error", label)
            ),
        )
    claimed = _check_id(
        "claimed_entry_id", _required(root, "claimed_entry_id", "case")
    )
    return CampaignCase(ledger=ledger, claimed_entry_id=claimed)


def plan_from_json(text: str) -> ComparisonLedger:
    """Parse a plan-only case and return the sealed ledger.

    Phase one of the workflow: declare campaign, alpha, and planned
    comparisons before evaluating anything; the returned ledger's
    digest is the commitment to pin. Results and claims are refused
    here, they belong to the claim phase.
    """
    try:
        parsed: object = json.loads(text, object_pairs_hook=_no_duplicate_keys)
    except ComparisonLedgerError:
        raise
    except (ValueError, RecursionError) as exc:
        raise ComparisonLedgerError(f"plan is not valid JSON: {exc}") from exc
    root = _as_object(parsed, "plan")
    _reject_unknown(root, frozenset({"campaign_id", "alpha", "planned"}), "plan")
    campaign_id = _check_id("campaign_id", _required(root, "campaign_id", "plan"))
    alpha = _check_finite("alpha", _required(root, "alpha", "plan"))
    raw_planned = _required(root, "planned", "plan")
    if not isinstance(raw_planned, list):
        raise ComparisonLedgerError("planned must be a JSON array")
    if not raw_planned:
        raise ComparisonLedgerError(
            "planned is empty: a K=0 plan commits to nothing and "
            "can only ever return UNKNOWN"
        )
    ledger = ComparisonLedger(campaign_id=campaign_id, alpha=alpha)
    for index, raw_entry in enumerate(raw_planned):
        label = f"planned[{index}]"
        obj = _as_object(raw_entry, label)
        _reject_unknown(
            obj, frozenset({"entry_id", "config_id", "kind", "variant"}), label
        )
        kind_value = _required(obj, "kind", label)
        if not isinstance(kind_value, str) or kind_value not in _KIND_BY_VALUE:
            raise ComparisonLedgerError(
                f"{label}.kind must be one of {sorted(_KIND_BY_VALUE)}, "
                f"got {kind_value!r}"
            )
        ledger = ledger.register(
            PlannedComparison(
                entry_id=_check_id("entry_id", _required(obj, "entry_id", label)),
                config_id=_check_id(
                    "config_id", _required(obj, "config_id", label)
                ),
                kind=_KIND_BY_VALUE[kind_value],
                variant=_check_id("variant", _required(obj, "variant", label)),
            )
        )
    return ledger.seal()
