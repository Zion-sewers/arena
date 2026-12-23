"""Comparison ledger + multiplicity control for best-of-K claims (arena#94).

A benchmark campaign tries K configurations (subsets, metrics, seed
re-rolls) and reports the best as the new baseline. With K draws from
pure noise the best crosses P<0.05 by chance alone: a winner declared
from nothing. Spiegelhalter, *The Art of Statistics* ch.10: 8,064
fMRI tests at P<0.001 produced 16 "significant" voxels in a dead
salmon, and ASA principle 4 says the number of tests done is part of
the result. This module records the search budget and refuses to
crown a winner that multiplicity control cannot support.

Rules enforced here:

1. Every comparison is registered before any claim. A ledger entry is
   one evaluated comparison: configuration, kind (config / subset /
   metric / seed re-roll), the headline delta against the baseline,
   and its standard error. The one-sided p-value is derived from
   delta / standard_error inside this module, never supplied by the
   caller, so a large delta with a huge standard error cannot arrive
   wearing a small hand-written p-value.
2. The comparison count K is immutable once the campaign starts. The
   ledger is a frozen value; ``register`` returns a new ledger and
   only before ``seal``. A sealed ledger refuses new entries, there
   is no removal operation, and a claim is evaluated only against a
   sealed ledger. The report carries a SHA-256 digest of the sealed
   entries, alpha, and method, so a rebuilt ledger with a shrunken K
   is a different ledger with a different digest, not a quiet edit.
3. A best-config claim passes only after multiplicity control over
   the ledger count: Bonferroni (family-wise) or Benjamini-Hochberg
   (false discovery rate at the declared alpha), chosen when the
   ledger is created, not after seeing which one crowns a winner.
   For the single smallest p-value the two adjusted values coincide
   at K * p; BH differs only for claims beyond the best, which this
   gate does not crown.
4. An unregistered claim is a gate failure, not a softer violation:
   claiming an entry_id that is not in the sealed ledger FAILs by
   name. So does claiming a registered entry that is not the best
   delta, and a tie for best delta crowns nobody.
5. The report prints K next to the headline delta, always: the
   number of comparisons done is part of the result, including when
   the verdict refuses the winner. A refused report still names the
   uncorrected best, its raw p-value, and its corrected verdict.

Honesty limits: the ledger records the comparisons it is told about.
A campaign that evaluates configurations off-ledger and registers
only the winner defeats any ledger; this gate makes the declared
search budget binding and auditable (sealed digest in every report),
it cannot observe undeclared runs. The p-value derivation assumes
the delta estimator is approximately normal with the recorded
standard error; a caller whose estimator is not must still record an
honest standard error, and the normal approximation is named in the
report assumptions rather than hidden.
"""

from __future__ import annotations

import hashlib
import json
import math
from dataclasses import dataclass
from enum import Enum

__all__ = [
    "CampaignCase",
    "ClaimReport",
    "ComparisonEntry",
    "ComparisonKind",
    "ComparisonLedger",
    "ComparisonLedgerError",
    "CorrectionMethod",
    "Finding",
    "FindingKind",
    "Verdict",
    "adjusted_p_values",
    "case_from_json",
    "evaluate_claim",
    "one_sided_p",
    "render_summary",
]


class ComparisonLedgerError(ValueError):
    """Raised when a ledger, entry, or case is malformed."""


class Verdict(Enum):
    PASS = "pass"
    FAIL = "fail"
    UNKNOWN = "unknown"


class ComparisonKind(Enum):
    CONFIG = "config"
    SUBSET = "subset"
    METRIC = "metric"
    SEED_REROLL = "seed_reroll"


class CorrectionMethod(Enum):
    BONFERRONI = "bonferroni"
    BENJAMINI_HOCHBERG = "benjamini_hochberg"


class FindingKind(Enum):
    WINNER_CROWNED = "winner_crowned"
    MULTIPLICITY_REFUSED = "multiplicity_refused"
    NOT_SIGNIFICANT = "not_significant"
    UNREGISTERED_CLAIM = "unregistered_claim"
    NOT_BEST = "not_best"
    TIE_FOR_BEST = "tie_for_best"
    LEDGER_NOT_SEALED = "ledger_not_sealed"
    EMPTY_LEDGER = "empty_ledger"


_FAIL_KINDS = frozenset(
    {
        FindingKind.MULTIPLICITY_REFUSED,
        FindingKind.NOT_SIGNIFICANT,
        FindingKind.UNREGISTERED_CLAIM,
        FindingKind.NOT_BEST,
        FindingKind.TIE_FOR_BEST,
        FindingKind.LEDGER_NOT_SEALED,
    }
)


def _check_id(name: str, value: object) -> str:
    if not isinstance(value, str) or not value or value != value.strip():
        raise ComparisonLedgerError(
            f"{name} must be a non-empty string without surrounding "
            f"whitespace, got {value!r}"
        )
    return value


def _check_finite(name: str, value: object) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ComparisonLedgerError(f"{name} must be a number, got {value!r}")
    number = float(value)
    if not math.isfinite(number):
        raise ComparisonLedgerError(f"{name} must be finite, got {value!r}")
    return number


def one_sided_p(delta: float, standard_error: float) -> float:
    """One-sided p for H1: delta > 0 under a normal approximation.

    Uses erfc so large z values keep a nonzero, accurate tail instead
    of collapsing to exactly 0.0 through 1 - Phi(z) cancellation.
    """
    delta = _check_finite("delta", delta)
    standard_error = _check_finite("standard_error", standard_error)
    if standard_error <= 0.0:
        raise ComparisonLedgerError(
            f"standard_error must be positive, got {standard_error!r}"
        )
    z = delta / standard_error
    return 0.5 * math.erfc(z / math.sqrt(2.0))


@dataclass(frozen=True)
class ComparisonEntry:
    """One registered comparison: a configuration actually evaluated."""

    entry_id: str
    config_id: str
    kind: ComparisonKind
    delta: float
    standard_error: float

    def __post_init__(self) -> None:
        object.__setattr__(self, "entry_id", _check_id("entry_id", self.entry_id))
        object.__setattr__(self, "config_id", _check_id("config_id", self.config_id))
        if not isinstance(self.kind, ComparisonKind):
            raise ComparisonLedgerError(
                f"kind must be a ComparisonKind, got {self.kind!r}"
            )
        object.__setattr__(self, "delta", _check_finite("delta", self.delta))
        standard_error = _check_finite("standard_error", self.standard_error)
        if standard_error <= 0.0:
            raise ComparisonLedgerError(
                f"standard_error must be positive, got {standard_error!r}"
            )
        object.__setattr__(self, "standard_error", standard_error)

    @property
    def z(self) -> float:
        return self.delta / self.standard_error

    @property
    def raw_p(self) -> float:
        return one_sided_p(self.delta, self.standard_error)

    def to_dict(self) -> dict[str, object]:
        return {
            "entry_id": self.entry_id,
            "config_id": self.config_id,
            "kind": self.kind.value,
            "delta": self.delta,
            "standard_error": self.standard_error,
            "z": self.z,
            "raw_p": self.raw_p,
        }


@dataclass(frozen=True)
class ComparisonLedger:
    """The campaign search budget: every comparison, then sealed.

    Frozen value object. ``register`` and ``seal`` return new ledgers;
    a sealed ledger refuses registration, so K cannot grow or shrink
    after the campaign starts. There is deliberately no removal or
    replacement operation.
    """

    campaign_id: str
    alpha: float = 0.05
    method: CorrectionMethod = CorrectionMethod.BONFERRONI
    entries: tuple[ComparisonEntry, ...] = ()
    sealed: bool = False

    def __post_init__(self) -> None:
        object.__setattr__(
            self, "campaign_id", _check_id("campaign_id", self.campaign_id)
        )
        alpha = _check_finite("alpha", self.alpha)
        if not 0.0 < alpha < 1.0:
            raise ComparisonLedgerError(
                f"alpha must be in (0, 1), got {alpha!r}"
            )
        object.__setattr__(self, "alpha", alpha)
        if not isinstance(self.method, CorrectionMethod):
            raise ComparisonLedgerError(
                f"method must be a CorrectionMethod, got {self.method!r}"
            )
        if not isinstance(self.sealed, bool):
            raise ComparisonLedgerError(
                f"sealed must be a bool, got {self.sealed!r}"
            )
        entries = tuple(self.entries)
        seen: set[str] = set()
        for entry in entries:
            if not isinstance(entry, ComparisonEntry):
                raise ComparisonLedgerError(
                    f"entries must be ComparisonEntry values, got {entry!r}"
                )
            if entry.entry_id in seen:
                raise ComparisonLedgerError(
                    f"duplicate entry_id {entry.entry_id!r}: each evaluated "
                    "comparison registers once; a seed re-roll is its own "
                    "entry with its own entry_id"
                )
            seen.add(entry.entry_id)
        object.__setattr__(self, "entries", entries)

    @property
    def comparison_count(self) -> int:
        """K: the number of comparisons done. Part of every result."""
        return len(self.entries)

    def register(self, entry: ComparisonEntry) -> ComparisonLedger:
        if self.sealed:
            raise ComparisonLedgerError(
                "ledger is sealed: K is immutable once the campaign "
                "starts; a new comparison starts a new campaign ledger"
            )
        return ComparisonLedger(
            campaign_id=self.campaign_id,
            alpha=self.alpha,
            method=self.method,
            entries=self.entries + (entry,),
            sealed=False,
        )

    def seal(self) -> ComparisonLedger:
        return ComparisonLedger(
            campaign_id=self.campaign_id,
            alpha=self.alpha,
            method=self.method,
            entries=self.entries,
            sealed=True,
        )

    @property
    def digest(self) -> str:
        """SHA-256 over the canonical sealed content.

        Any change to entries, alpha, or method changes the digest, so
        a report can be checked against the exact ledger it came from
        and a shrunken-K rebuild cannot pass as the original.
        """
        canonical = json.dumps(
            {
                "campaign_id": self.campaign_id,
                "alpha": self.alpha,
                "method": self.method.value,
                "entries": [
                    {
                        "entry_id": e.entry_id,
                        "config_id": e.config_id,
                        "kind": e.kind.value,
                        "delta": e.delta,
                        "standard_error": e.standard_error,
                    }
                    for e in self.entries
                ],
            },
            sort_keys=True,
            separators=(",", ":"),
        )
        return hashlib.sha256(canonical.encode("utf-8")).hexdigest()

    def entry(self, entry_id: str) -> ComparisonEntry | None:
        for entry in self.entries:
            if entry.entry_id == entry_id:
                return entry
        return None


def adjusted_p_values(
    ledger: ComparisonLedger,
) -> tuple[tuple[str, float], ...]:
    """Multiplicity-adjusted p per entry, in ledger order.

    Bonferroni: min(1, K * p). Benjamini-Hochberg: step-up q-values,
    monotone non-decreasing in raw-p rank, capped at 1.
    """
    entries = ledger.entries
    k = len(entries)
    if k == 0:
        return ()
    if ledger.method is CorrectionMethod.BONFERRONI:
        return tuple(
            (entry.entry_id, min(1.0, k * entry.raw_p)) for entry in entries
        )
    ranked = sorted(entries, key=lambda e: e.raw_p)
    adjusted: dict[str, float] = {}
    running = 1.0
    for rank in range(k, 0, -1):
        entry = ranked[rank - 1]
        running = min(running, entry.raw_p * k / rank)
        # max with raw_p: p * k / k can round one ulp below p, and an
        # adjusted p below the raw p is a broken invariant, not noise.
        adjusted[entry.entry_id] = max(entry.raw_p, min(1.0, running))
    return tuple((entry.entry_id, adjusted[entry.entry_id]) for entry in entries)


@dataclass(frozen=True)
class Finding:
    kind: FindingKind
    detail: str

    def to_dict(self) -> dict[str, object]:
        return {"kind": self.kind.value, "detail": self.detail}


@dataclass(frozen=True)
class ClaimReport:
    campaign_id: str
    verdict: Verdict
    comparison_count: int
    alpha: float
    method: CorrectionMethod
    ledger_digest: str
    claimed_entry_id: str
    uncorrected_best_entry_id: str | None
    uncorrected_best_delta: float | None
    uncorrected_best_raw_p: float | None
    claimed_raw_p: float | None
    claimed_adjusted_p: float | None
    findings: tuple[Finding, ...]

    @property
    def headline(self) -> str:
        """Headline delta with K beside it, crowned or refused."""
        if self.uncorrected_best_entry_id is None:
            return (
                f"no comparisons registered (K={self.comparison_count}); "
                "no headline delta exists"
            )
        return (
            f"best delta {self.uncorrected_best_delta:+.4f} "
            f"({self.uncorrected_best_entry_id}) over "
            f"K={self.comparison_count} comparisons"
        )

    def to_dict(self) -> dict[str, object]:
        return {
            "campaign_id": self.campaign_id,
            "verdict": self.verdict.value,
            "comparison_count": self.comparison_count,
            "alpha": self.alpha,
            "method": self.method.value,
            "ledger_digest": self.ledger_digest,
            "claimed_entry_id": self.claimed_entry_id,
            "uncorrected_best_entry_id": self.uncorrected_best_entry_id,
            "uncorrected_best_delta": self.uncorrected_best_delta,
            "uncorrected_best_raw_p": self.uncorrected_best_raw_p,
            "claimed_raw_p": self.claimed_raw_p,
            "claimed_adjusted_p": self.claimed_adjusted_p,
            "headline": self.headline,
            "findings": [f.to_dict() for f in self.findings],
        }


def evaluate_claim(ledger: ComparisonLedger, claimed_entry_id: str) -> ClaimReport:
    """Gate one best-config claim against the sealed ledger.

    PASS only when the ledger is sealed, the claim names a registered
    entry, that entry is the unique best delta, and its adjusted
    p-value survives multiplicity control at the declared alpha.
    Every refusal still reports the uncorrected best and K.
    """
    claimed_entry_id = _check_id("claimed_entry_id", claimed_entry_id)
    entries = ledger.entries
    best: ComparisonEntry | None = None
    if entries:
        best = max(entries, key=lambda e: e.delta)
    adjusted = dict(adjusted_p_values(ledger))
    claimed = ledger.entry(claimed_entry_id)

    def report(verdict: Verdict, findings: tuple[Finding, ...]) -> ClaimReport:
        return ClaimReport(
            campaign_id=ledger.campaign_id,
            verdict=verdict,
            comparison_count=ledger.comparison_count,
            alpha=ledger.alpha,
            method=ledger.method,
            ledger_digest=ledger.digest,
            claimed_entry_id=claimed_entry_id,
            uncorrected_best_entry_id=best.entry_id if best else None,
            uncorrected_best_delta=best.delta if best else None,
            uncorrected_best_raw_p=best.raw_p if best else None,
            claimed_raw_p=claimed.raw_p if claimed else None,
            claimed_adjusted_p=adjusted.get(claimed_entry_id),
            findings=findings,
        )

    if not entries:
        return report(
            Verdict.UNKNOWN,
            (
                Finding(
                    FindingKind.EMPTY_LEDGER,
                    "no comparisons registered; a best-config claim over "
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
                    f"K={ledger.comparison_count} is not sealed; seal the "
                    "ledger before claiming so K cannot change under "
                    "the claim",
                ),
            ),
        )
    if claimed is None or best is None:
        return report(
            Verdict.FAIL,
            (
                Finding(
                    FindingKind.UNREGISTERED_CLAIM,
                    f"claimed entry {claimed_entry_id!r} is not in the "
                    f"sealed ledger (K={ledger.comparison_count}); "
                    "unregistered comparisons are a gate failure",
                ),
            ),
        )
    tied = [e for e in entries if e.delta == best.delta]
    if len(tied) > 1:
        names = ", ".join(sorted(e.entry_id for e in tied))
        return report(
            Verdict.FAIL,
            (
                Finding(
                    FindingKind.TIE_FOR_BEST,
                    f"tie for best delta {best.delta:+.4f} among {names} "
                    f"over K={ledger.comparison_count} comparisons; a "
                    "tie crowns nobody",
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
                    f"{claimed.delta:+.4f} is not the best delta "
                    f"{best.delta:+.4f} ({best.entry_id}) over "
                    f"K={ledger.comparison_count} comparisons",
                ),
            ),
        )
    claimed_adjusted = adjusted[claimed.entry_id]
    if claimed_adjusted <= ledger.alpha:
        return report(
            Verdict.PASS,
            (
                Finding(
                    FindingKind.WINNER_CROWNED,
                    f"{claimed.entry_id} delta {claimed.delta:+.4f} over "
                    f"K={ledger.comparison_count} comparisons: raw "
                    f"p={claimed.raw_p:.4g}, {ledger.method.value} "
                    f"adjusted p={claimed_adjusted:.4g} <= "
                    f"alpha={ledger.alpha:g}",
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
                    f"{claimed.delta:+.4f} over "
                    f"K={ledger.comparison_count} comparisons looks "
                    f"significant raw (p={claimed.raw_p:.4g} <= "
                    f"alpha={ledger.alpha:g}) but "
                    f"{ledger.method.value} adjusted "
                    f"p={claimed_adjusted:.4g} > alpha; no winner is "
                    "crowned from a best-of-K search",
                ),
            ),
        )
    return report(
        Verdict.FAIL,
        (
            Finding(
                FindingKind.NOT_SIGNIFICANT,
                f"best {claimed.entry_id} delta {claimed.delta:+.4f} "
                f"over K={ledger.comparison_count} comparisons is not "
                f"significant even uncorrected (raw "
                f"p={claimed.raw_p:.4g} > alpha={ledger.alpha:g}); "
                f"adjusted p={claimed_adjusted:.4g}",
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
            f"  method={report.method.value} alpha={report.alpha:g} "
            f"ledger_digest={report.ledger_digest[:16]}"
        ),
    ]
    if report.uncorrected_best_raw_p is not None:
        lines.append(
            f"  uncorrected best raw p={report.uncorrected_best_raw_p:.4g}"
        )
    if report.claimed_adjusted_p is not None:
        lines.append(
            f"  claimed {report.claimed_entry_id} adjusted "
            f"p={report.claimed_adjusted_p:.4g}"
        )
    for finding in report.findings:
        lines.append(f"  [{finding.kind.value}] {finding.detail}")
    return "\n".join(lines)


@dataclass(frozen=True)
class CampaignCase:
    """A recorded campaign: sealed ledger plus the claim to gate."""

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


_KIND_BY_VALUE: dict[str, ComparisonKind] = {k.value: k for k in ComparisonKind}
_METHOD_BY_VALUE: dict[str, CorrectionMethod] = {
    m.value: m for m in CorrectionMethod
}


def case_from_json(text: str) -> CampaignCase:
    """Parse a recorded campaign case. Strict: unknown keys refused.

    A case file is a sealed campaign by construction: entries are
    registered, then the ledger is sealed, then the claim is gated.
    There is no JSON spelling for an unsealed or shrunken ledger.
    """
    try:
        parsed: object = json.loads(text)
    except json.JSONDecodeError as exc:
        raise ComparisonLedgerError(f"case is not valid JSON: {exc}") from exc
    root = _as_object(parsed, "case")
    _reject_unknown(
        root,
        frozenset(
            {"campaign_id", "alpha", "method", "entries", "claimed_entry_id"}
        ),
        "case",
    )
    campaign_id = _check_id("campaign_id", _required(root, "campaign_id", "case"))
    alpha = _check_finite("alpha", root.get("alpha", 0.05))
    method_value = root.get("method", CorrectionMethod.BONFERRONI.value)
    if not isinstance(method_value, str) or method_value not in _METHOD_BY_VALUE:
        raise ComparisonLedgerError(
            f"method must be one of {sorted(_METHOD_BY_VALUE)}, "
            f"got {method_value!r}"
        )
    raw_entries = _required(root, "entries", "case")
    if not isinstance(raw_entries, list):
        raise ComparisonLedgerError("entries must be a JSON array")
    ledger = ComparisonLedger(
        campaign_id=campaign_id,
        alpha=alpha,
        method=_METHOD_BY_VALUE[method_value],
    )
    for index, raw_entry in enumerate(raw_entries):
        label = f"entries[{index}]"
        obj = _as_object(raw_entry, label)
        _reject_unknown(
            obj,
            frozenset(
                {"entry_id", "config_id", "kind", "delta", "standard_error"}
            ),
            label,
        )
        kind_value = obj.get("kind", ComparisonKind.CONFIG.value)
        if not isinstance(kind_value, str) or kind_value not in _KIND_BY_VALUE:
            raise ComparisonLedgerError(
                f"{label}.kind must be one of {sorted(_KIND_BY_VALUE)}, "
                f"got {kind_value!r}"
            )
        ledger = ledger.register(
            ComparisonEntry(
                entry_id=_check_id(
                    "entry_id", _required(obj, "entry_id", label)
                ),
                config_id=_check_id(
                    "config_id", _required(obj, "config_id", label)
                ),
                kind=_KIND_BY_VALUE[kind_value],
                delta=_check_finite("delta", _required(obj, "delta", label)),
                standard_error=_check_finite(
                    "standard_error", _required(obj, "standard_error", label)
                ),
            )
        )
    claimed = _check_id(
        "claimed_entry_id", _required(root, "claimed_entry_id", "case")
    )
    return CampaignCase(ledger=ledger.seal(), claimed_entry_id=claimed)
