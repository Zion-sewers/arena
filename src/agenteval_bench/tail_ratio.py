"""Tail-ratio gate for latency-bearing runs (arena#107).

Averages hide tails. System A averages 100ms with every request
between 90 and 110ms; system B averages 80ms while 5 percent of
requests take 500ms. A mean-based gate crowns B. The users and the
timeouts feel B's tail, so the shape of the latency distribution is
itself a gateable signal: percentile latencies matter more than
averages, SLA compliance is read at P99, and a P99/P50 ratio that
explodes indicates tail pathology even when the median is fast
(established mechanism, ported to this repo as adaptation).

Contract (from the issue, executable form):

* Every latency-bearing run reports P50, P95, P99, max and the
  derived tail ratio P99/P50 alongside any mean. A reported summary
  that carries a mean without percentiles fails validation, and
  reported values are recomputed from the full recorded latency
  set, never trusted and never sampled.
* Gate rule, bounds declared per suite: a run fails if P99 exceeds
  the declared SLA percentile bound OR the tail ratio exceeds the
  declared ratio bound, regardless of mean or median movement. An
  improved mean with a breached tail is a regression, not a
  trade-off. A breach already observed in the recorded set fails
  even below the minimum sample size; insufficient samples block
  certifying a pass, they never suppress a breach in hand.
* A ratio breach is recorded as the named ``tail-pathology`` signal
  with the worst-slice breakdown (per workload cell or case class),
  ranked by excess-latency share above the breached threshold, so
  a legitimate bimodal workload shows up as two named slices.
  Attribution never rescues the headline: a declared slow slice
  explains the tail, the blended gate still cannot pass.
* Too few samples to read a P99, or fewer records than the declared
  expected count, is UNKNOWN, never a pass.

Percentiles are nearest-rank over the full sorted set: the P99 of
n records is the observed value at rank ceil(0.99 * n), and the
P50 of an even-sized set is the lower median. No interpolation
fabricates a latency nobody measured. P95 is reported beside P99;
the policy gates P99. Breach comparisons use exact Fraction
arithmetic over the recorded values, so a ratio near the bound is
decided exactly for the values as recorded. Every quantity is
bounded at the boundary: latency in [1e-6, 1e12] ms, ratio bound
in [1, 1e6], so the reported ratio always fits a finite float.

Result types validate their invariants on construction: a PASS
result carrying a breach, a summary whose percentiles are out of
order, or a classification the verdicts do not support cannot be
constructed through the public seam. Derived values (tail ratio,
mean delta) are properties, never stored copies that can disagree.
"""

from __future__ import annotations

import json
import math
import unicodedata
from dataclasses import dataclass
from enum import Enum
from fractions import Fraction
from typing import cast

MIN_LATENCY_MS = 1e-6
MAX_LATENCY_MS = 1e12
MAX_RATIO_BOUND = 1e6
MIN_SAMPLES_FLOOR = 100
MAX_RECORDS = 1_000_000
MAX_SLICES = 10_000
MAX_LABEL_CHARS = 200
MAX_INPUT_CHARS = 16_000_000


class TailRatioError(ValueError):
    """Typed refusal: bad records, bad policy, or a lying report."""


class TailVerdict(Enum):
    PASS = "pass"
    FAIL = "fail"
    UNKNOWN = "unknown"


class TailBreach(Enum):
    SLA_P99 = "sla_p99"
    TAIL_RATIO = "tail_ratio"
    MAX_LATENCY = "max_latency"


class TailSignal(Enum):
    TAIL_PATHOLOGY = "tail-pathology"
    INSUFFICIENT_SAMPLES = "insufficient-samples"
    INCOMPLETE_RECORDS = "incomplete-records"
    EXCESS_RECORDS = "excess-records"
    MISSING_DECLARED_SLICE = "missing-declared-slice"


class ComparisonClass(Enum):
    REGRESSION = "regression"
    IMPROVEMENT = "improvement"
    UNCHANGED = "unchanged"
    UNKNOWN = "unknown"


def _safe_repr(value: object) -> str:
    if type(value) is int and value.bit_length() > 128:
        return f"<int with {value.bit_length()} bits>"
    text = repr(value)
    return text if len(text) <= 80 else text[:77] + "..."


def _check_number(name: str, value: object, lo: float, hi: float) -> float:
    if type(value) not in (int, float):
        raise TailRatioError(f"{name} must be a number, got {_safe_repr(value)}")
    if type(value) is int and not lo <= value <= hi:
        raise TailRatioError(
            f"{name} must be in [{lo:g}, {hi:g}], got {_safe_repr(value)}"
        )
    result = float(cast("int | float", value))
    if not math.isfinite(result) or not lo <= result <= hi:
        raise TailRatioError(
            f"{name} must be in [{lo:g}, {hi:g}], got {_safe_repr(value)}"
        )
    return result


def _check_label(name: str, value: object) -> str:
    if type(value) is not str or not value:
        raise TailRatioError(f"{name} must be a non-empty string, got {_safe_repr(value)}")
    if len(value) > MAX_LABEL_CHARS:
        raise TailRatioError(f"{name} exceeds {MAX_LABEL_CHARS} characters")
    value = unicodedata.normalize("NFC", value)
    for ch in value:
        if (
            unicodedata.category(ch) in ("Cs", "Cc", "Cf")
            or ch.isspace()
            or ch == "="
        ):
            raise TailRatioError(
                f"{name} must be an identifier without whitespace, "
                f"control, format, surrogate, or '=' characters"
            )
    return value


@dataclass(frozen=True)
class LatencyRecord:
    """One recorded latency, attributed to a named slice.

    Retries are distinct records: give each attempt its own case_id
    (for example ``case-7-attempt-2``); duplicate ids are refused so
    a tail cannot be diluted by recounting fast cases.
    """

    case_id: str
    latency_ms: float
    slice_name: str

    def __post_init__(self) -> None:
        _check_label("case_id", self.case_id)
        _check_label("slice_name", self.slice_name)
        object.__setattr__(
            self,
            "latency_ms",
            _check_number(
                "latency_ms", self.latency_ms, MIN_LATENCY_MS, MAX_LATENCY_MS
            ),
        )


@dataclass(frozen=True)
class TailPolicy:
    """Declared per-suite bounds. Bounds are inclusive: equal passes.

    ``min_samples`` floors at 100: below that a nearest-rank P99 is
    the maximum observation, not a percentile. ``expected_samples``
    binds completeness: fewer records than declared is UNKNOWN
    (unless a breach is already observed, which fails).
    ``declared_slices`` binds attribution: a record whose slice was
    not declared in the policy is refused. ``sla_max_ms`` optionally
    gates the maximum, for suites where the top 1 percent must also
    be bounded; P99 alone leaves it unbounded by construction.
    """

    sla_p99_ms: float
    max_tail_ratio: float
    min_samples: int = 100
    expected_samples: int | None = None
    declared_slices: tuple[str, ...] = ()
    sla_max_ms: float | None = None

    def __post_init__(self) -> None:
        object.__setattr__(
            self,
            "sla_p99_ms",
            _check_number("sla_p99_ms", self.sla_p99_ms, MIN_LATENCY_MS, MAX_LATENCY_MS),
        )
        object.__setattr__(
            self,
            "max_tail_ratio",
            _check_number("max_tail_ratio", self.max_tail_ratio, 1.0, MAX_RATIO_BOUND),
        )
        if type(self.min_samples) is not int:
            raise TailRatioError(
                f"min_samples must be an int, got {_safe_repr(self.min_samples)}"
            )
        if not MIN_SAMPLES_FLOOR <= self.min_samples <= MAX_RECORDS:
            raise TailRatioError(
                f"min_samples must be in [{MIN_SAMPLES_FLOOR}, {MAX_RECORDS}], "
                f"got {_safe_repr(self.min_samples)}"
            )
        if self.expected_samples is not None and (
            type(self.expected_samples) is not int
            or not 1 <= self.expected_samples <= MAX_RECORDS
        ):
            raise TailRatioError(
                "expected_samples must be an int in "
                f"[1, {MAX_RECORDS}], got {_safe_repr(self.expected_samples)}"
            )
        if type(self.declared_slices) is not tuple:
            raise TailRatioError("declared_slices must be a tuple of slice names")
        if len(self.declared_slices) > MAX_SLICES:
            raise TailRatioError(f"declared_slices exceed {MAX_SLICES}")
        seen: set[str] = set()
        for name in self.declared_slices:
            _check_label("declared slice", name)
            if name in seen:
                raise TailRatioError(f"duplicate declared slice {name!r}")
            seen.add(name)
        if self.sla_max_ms is not None:
            object.__setattr__(
                self,
                "sla_max_ms",
                _check_number(
                    "sla_max_ms", self.sla_max_ms, MIN_LATENCY_MS, MAX_LATENCY_MS
                ),
            )

    def to_dict(self) -> dict[str, object]:
        return {
            "sla_p99_ms": self.sla_p99_ms,
            "max_tail_ratio": self.max_tail_ratio,
            "min_samples": self.min_samples,
            "expected_samples": self.expected_samples,
            "declared_slices": list(self.declared_slices),
            "sla_max_ms": self.sla_max_ms,
        }


@dataclass(frozen=True)
class LatencySummary:
    """Percentiles over the full recorded set, mean beside them.

    ``tail_ratio`` is derived from p99/p50 on every read; it is
    never stored, so it cannot disagree with the percentiles.
    """

    n: int
    mean_ms: float
    p50_ms: float
    p95_ms: float
    p99_ms: float
    max_ms: float

    def __post_init__(self) -> None:
        if type(self.n) is not int or not 1 <= self.n <= MAX_RECORDS:
            raise TailRatioError(f"summary n out of range: {_safe_repr(self.n)}")
        for name in ("mean_ms", "p50_ms", "p95_ms", "p99_ms", "max_ms"):
            object.__setattr__(
                self,
                name,
                _check_number(
                    f"summary {name}", getattr(self, name),
                    MIN_LATENCY_MS, MAX_LATENCY_MS,
                ),
            )
        if not self.p50_ms <= self.p95_ms <= self.p99_ms <= self.max_ms:
            raise TailRatioError(
                "summary percentiles must satisfy p50 <= p95 <= p99 <= max"
            )
        if self.n == 1 and not (
            self.mean_ms == self.p50_ms == self.p95_ms == self.p99_ms == self.max_ms
        ):
            raise TailRatioError("a one-record summary has all values equal")
        # Order-statistic bounds on the mean: values at ranks >= the
        # P50 rank are at least p50; values below the P99 rank are at
        # most p99 and the rest at most max. A mean outside these
        # bounds cannot come from any recorded set with these
        # percentiles. Slack covers float rounding of the mean.
        slack = Fraction(1, 10**9)
        r50 = -(-50 * self.n // 100)
        r99 = -(-99 * self.n // 100)
        mean_exact = Fraction(self.mean_ms)
        lower = Fraction(self.n - r50 + 1, self.n) * Fraction(self.p50_ms)
        upper = (
            Fraction(r99 - 1, self.n) * Fraction(self.p99_ms)
            + Fraction(self.n - r99 + 1, self.n) * Fraction(self.max_ms)
        )
        if mean_exact < lower * (1 - slack) or mean_exact > upper * (1 + slack):
            raise TailRatioError(
                "summary mean is impossible for its percentiles and n"
            )

    @property
    def tail_ratio(self) -> float:
        return float(Fraction(self.p99_ms) / Fraction(self.p50_ms))

    def to_dict(self) -> dict[str, object]:
        return {
            "n": self.n,
            "mean_ms": self.mean_ms,
            "p50_ms": self.p50_ms,
            "p95_ms": self.p95_ms,
            "p99_ms": self.p99_ms,
            "max_ms": self.max_ms,
            "tail_ratio": self.tail_ratio,
        }


@dataclass(frozen=True)
class TailSliceSummary:
    """One slice's own shape plus its share of the blended tail.

    ``tail_share`` is the slice's share of records above the
    attribution threshold; ``tail_excess_share`` is its share of
    the total excess latency above that threshold. Worst-slice
    ranking reads excess first, so a few catastrophic records
    outrank many barely-over-threshold ones.
    """

    slice_name: str
    summary: LatencySummary
    tail_records: int
    tail_share: float
    tail_excess_share: float

    def __post_init__(self) -> None:
        _check_label("slice_name", self.slice_name)
        if type(self.summary) is not LatencySummary:
            raise TailRatioError("slice summary must be a LatencySummary")
        if type(self.tail_records) is not int or not (
            0 <= self.tail_records <= self.summary.n
        ):
            raise TailRatioError("tail_records out of range for slice")
        for name in ("tail_share", "tail_excess_share"):
            object.__setattr__(
                self, name, _check_number(name, getattr(self, name), 0.0, 1.0)
            )

    def to_dict(self) -> dict[str, object]:
        return {
            "slice": self.slice_name,
            **self.summary.to_dict(),
            "tail_records": self.tail_records,
            "tail_share": self.tail_share,
            "tail_excess_share": self.tail_excess_share,
        }


def _rebuild_policy(policy: TailPolicy) -> TailPolicy:
    """Revalidate a policy field by field; forged objects fail typed."""
    if type(policy) is not TailPolicy:
        raise TailRatioError(f"policy must be a TailPolicy, got {_safe_repr(policy)}")
    return TailPolicy(
        sla_p99_ms=getattr(policy, "sla_p99_ms", None),  # type: ignore[arg-type]
        max_tail_ratio=getattr(policy, "max_tail_ratio", None),  # type: ignore[arg-type]
        min_samples=getattr(policy, "min_samples", None),  # type: ignore[arg-type]
        expected_samples=getattr(policy, "expected_samples", None),
        declared_slices=getattr(policy, "declared_slices", None),  # type: ignore[arg-type]
        sla_max_ms=getattr(policy, "sla_max_ms", None),
    )


# Relative slack for binary-float representation of decimal
# recordings: 0.9 recorded against a 3.0 ratio bound over a 0.3 P50
# is exactly at the bound in decimal and must pass the inclusive
# bound, although the binary floats sit a hair above it.
_BOUND_SLACK = Fraction(1, 10**12)


def _exceeds(value: float, bound: Fraction) -> bool:
    return Fraction(value) > bound * (1 + _BOUND_SLACK)


def _breaches_for(summary: LatencySummary, policy: TailPolicy) -> tuple[TailBreach, ...]:
    breaches: list[TailBreach] = []
    if _exceeds(summary.p99_ms, Fraction(policy.sla_p99_ms)):
        breaches.append(TailBreach.SLA_P99)
    if _exceeds(
        summary.p99_ms,
        Fraction(policy.max_tail_ratio) * Fraction(summary.p50_ms),
    ):
        breaches.append(TailBreach.TAIL_RATIO)
    if policy.sla_max_ms is not None and _exceeds(
        summary.max_ms, Fraction(policy.sla_max_ms)
    ):
        breaches.append(TailBreach.MAX_LATENCY)
    return tuple(breaches)


def _signals_for(
    summary: LatencySummary,
    policy: TailPolicy,
    breaches: tuple[TailBreach, ...],
    present_slices: frozenset[str] = frozenset(),
) -> tuple[TailSignal, ...]:
    signals: list[TailSignal] = []
    if TailBreach.TAIL_RATIO in breaches:
        signals.append(TailSignal.TAIL_PATHOLOGY)
    if summary.n < policy.min_samples:
        signals.append(TailSignal.INSUFFICIENT_SAMPLES)
    if policy.expected_samples is not None and summary.n < policy.expected_samples:
        signals.append(TailSignal.INCOMPLETE_RECORDS)
    if policy.expected_samples is not None and summary.n > policy.expected_samples:
        signals.append(TailSignal.EXCESS_RECORDS)
    if policy.declared_slices and not set(policy.declared_slices) <= present_slices:
        signals.append(TailSignal.MISSING_DECLARED_SLICE)
    return tuple(signals)


def _verdict_for(
    summary: LatencySummary,
    policy: TailPolicy,
    breaches: tuple[TailBreach, ...],
    present_slices: frozenset[str] = frozenset(),
) -> TailVerdict:
    if breaches:
        return TailVerdict.FAIL
    if summary.n < policy.min_samples:
        return TailVerdict.UNKNOWN
    if policy.declared_slices and not set(policy.declared_slices) <= present_slices:
        return TailVerdict.UNKNOWN
    if policy.expected_samples is not None and summary.n != policy.expected_samples:
        return TailVerdict.UNKNOWN
    return TailVerdict.PASS


@dataclass(frozen=True)
class TailGateResult:
    """A gate verdict whose fields must agree with summary + policy.

    Construction recomputes breaches, signals, and verdict from the
    summary and policy and refuses any disagreement, so an illegal
    state (PASS carrying a breach, FAIL with none) is not
    representable through the public seam.
    """

    verdict: TailVerdict
    summary: LatencySummary
    policy: TailPolicy
    breaches: tuple[TailBreach, ...]
    signals: tuple[TailSignal, ...]
    slices: tuple[TailSliceSummary, ...]
    worst_slice: str | None
    reason: str

    def __post_init__(self) -> None:
        if type(self.summary) is not LatencySummary:
            raise TailRatioError("result summary must be a LatencySummary")
        if type(self.policy) is not TailPolicy:
            raise TailRatioError("result policy must be a TailPolicy")
        for field_name in ("breaches", "signals", "slices"):
            if type(getattr(self, field_name)) is not tuple:
                raise TailRatioError(f"result {field_name} must be a tuple")
        # Rebuild summary, policy, and slices through their
        # constructors: fields mutated after construction are
        # revalidated, never trusted.
        summary = LatencySummary(
            n=getattr(self.summary, "n", None),  # type: ignore[arg-type]
            mean_ms=getattr(self.summary, "mean_ms", None),  # type: ignore[arg-type]
            p50_ms=getattr(self.summary, "p50_ms", None),  # type: ignore[arg-type]
            p95_ms=getattr(self.summary, "p95_ms", None),  # type: ignore[arg-type]
            p99_ms=getattr(self.summary, "p99_ms", None),  # type: ignore[arg-type]
            max_ms=getattr(self.summary, "max_ms", None),  # type: ignore[arg-type]
        )
        policy = _rebuild_policy(self.policy)
        slices: list[TailSliceSummary] = []
        for entry in self.slices:
            if type(entry) is not TailSliceSummary:
                raise TailRatioError("result slices must be TailSliceSummary")
            entry_summary = getattr(entry, "summary", None)
            if type(entry_summary) is not LatencySummary:
                raise TailRatioError("slice summary must be a LatencySummary")
            slices.append(
                TailSliceSummary(
                    slice_name=getattr(entry, "slice_name", None),  # type: ignore[arg-type]
                    summary=LatencySummary(
                        n=getattr(entry_summary, "n", None),  # type: ignore[arg-type]
                        mean_ms=getattr(entry_summary, "mean_ms", None),  # type: ignore[arg-type]
                        p50_ms=getattr(entry_summary, "p50_ms", None),  # type: ignore[arg-type]
                        p95_ms=getattr(entry_summary, "p95_ms", None),  # type: ignore[arg-type]
                        p99_ms=getattr(entry_summary, "p99_ms", None),  # type: ignore[arg-type]
                        max_ms=getattr(entry_summary, "max_ms", None),  # type: ignore[arg-type]
                    ),
                    tail_records=getattr(entry, "tail_records", None),  # type: ignore[arg-type]
                    tail_share=getattr(entry, "tail_share", None),  # type: ignore[arg-type]
                    tail_excess_share=getattr(entry, "tail_excess_share", None),  # type: ignore[arg-type]
                )
            )
        object.__setattr__(self, "summary", summary)
        object.__setattr__(self, "policy", policy)
        object.__setattr__(self, "slices", tuple(slices))
        names = [entry.slice_name for entry in slices]
        if len(names) != len(set(names)):
            raise TailRatioError("result slices contain duplicate names")
        if sum(entry.summary.n for entry in slices) != summary.n:
            raise TailRatioError("result slices do not add up to the summary n")
        if slices:
            weighted_mean = sum(
                (Fraction(entry.summary.mean_ms) * entry.summary.n for entry in slices),
                Fraction(0),
            ) / summary.n
            if abs(weighted_mean - Fraction(summary.mean_ms)) > Fraction(
                summary.mean_ms
            ) * Fraction(1, 10**9):
                raise TailRatioError(
                    "slice means do not add up to the headline mean"
                )
            if max(entry.summary.max_ms for entry in slices) != summary.max_ms:
                raise TailRatioError(
                    "slice maximum does not match the headline maximum"
                )
            for entry in slices:
                if entry.summary.p99_ms > summary.max_ms:
                    raise TailRatioError("slice p99 exceeds the headline maximum")
            for share_name in ("tail_share", "tail_excess_share"):
                total_share = sum(getattr(entry, share_name) for entry in slices)
                if total_share > 1e-9 and abs(total_share - 1.0) > 1e-6:
                    raise TailRatioError(f"slice {share_name} values must sum to 1")
        present = frozenset(names)
        expected_breaches = _breaches_for(summary, policy)
        if tuple(self.breaches) != expected_breaches:
            raise TailRatioError(
                "result breaches disagree with summary and policy: "
                f"{self.breaches!r} vs {expected_breaches!r}"
            )
        expected_signals = _signals_for(summary, policy, expected_breaches, present)
        if tuple(self.signals) != expected_signals:
            raise TailRatioError(
                "result signals disagree with summary and policy: "
                f"{self.signals!r} vs {expected_signals!r}"
            )
        expected_verdict = _verdict_for(summary, policy, expected_breaches, present)
        if self.verdict is not expected_verdict:
            raise TailRatioError(
                f"result verdict {self.verdict!r} disagrees with derived "
                f"{expected_verdict!r}"
            )
        if self.worst_slice is not None:
            _check_label("worst_slice", self.worst_slice)
            if self.worst_slice not in names:
                raise TailRatioError("worst_slice is not among the result slices")
            if not self.breaches:
                raise TailRatioError("worst_slice set without a breach")
            worst_entry = next(
                entry for entry in slices if entry.slice_name == self.worst_slice
            )
            if worst_entry.tail_excess_share < max(
                entry.tail_excess_share for entry in slices
            ) - 1e-12:
                raise TailRatioError(
                    "worst_slice does not hold the largest excess share"
                )
        if type(self.reason) is not str or not self.reason:
            raise TailRatioError("result reason must be a non-empty string")

    @property
    def passed(self) -> bool:
        return self.verdict is TailVerdict.PASS

    def to_dict(self) -> dict[str, object]:
        return {
            "verdict": self.verdict.value,
            "summary": self.summary.to_dict(),
            "policy": self.policy.to_dict(),
            "breaches": [b.value for b in self.breaches],
            "signals": [s.value for s in self.signals],
            "slices": [
                {**s.to_dict(), "thin": s.summary.n < self.policy.min_samples}
                for s in self.slices
            ],
            "worst_slice": self.worst_slice,
            "reason": self.reason,
        }


def _classify(
    baseline: TailGateResult, candidate: TailGateResult, mean_delta: Fraction
) -> ComparisonClass:
    """Classification reads verdicts, mean movement, and tail movement.

    An improved mean with a breached candidate tail is REGRESSION
    even when the baseline was UNKNOWN. A tail that worsens (P99 or
    ratio up) is never IMPROVEMENT and, with a non-improving mean,
    is REGRESSION even inside the bounds. IMPROVEMENT requires a
    passing candidate whose tail did not worsen.
    """
    tail_worsened = (
        Fraction(candidate.summary.p99_ms) > Fraction(baseline.summary.p99_ms)
        or Fraction(candidate.summary.p95_ms) > Fraction(baseline.summary.p95_ms)
        or Fraction(candidate.summary.p99_ms) * Fraction(baseline.summary.p50_ms)
        > Fraction(baseline.summary.p99_ms) * Fraction(candidate.summary.p50_ms)
    )
    tail_improved = Fraction(candidate.summary.p99_ms) < Fraction(
        baseline.summary.p99_ms
    )
    if candidate.verdict is TailVerdict.FAIL:
        if (
            baseline.verdict is not TailVerdict.FAIL
            or mean_delta < 0
            or tail_worsened
        ):
            return ComparisonClass.REGRESSION
        return ComparisonClass.UNCHANGED
    if TailVerdict.UNKNOWN in (baseline.verdict, candidate.verdict):
        return ComparisonClass.UNKNOWN
    # Candidate passes here.
    if baseline.verdict is TailVerdict.FAIL:
        if mean_delta > 0 and Fraction(candidate.summary.p99_ms) > Fraction(
            baseline.summary.p99_ms
        ):
            # The gate passes now, but the system got slower on both
            # mean and P99: that is not an improvement to celebrate.
            return ComparisonClass.UNCHANGED
        return ComparisonClass.IMPROVEMENT
    if tail_worsened:
        # Tail-first: a worsened P95/P99/ratio is a regression even
        # when the mean improved inside the bounds. The mean never
        # outvotes the tail.
        return ComparisonClass.REGRESSION
    if mean_delta < 0:
        return ComparisonClass.IMPROVEMENT
    if tail_improved and mean_delta <= 0:
        return ComparisonClass.IMPROVEMENT
    return ComparisonClass.UNCHANGED


@dataclass(frozen=True)
class TailComparison:
    """Baseline vs candidate under one policy.

    ``mean_delta_exact`` is the exact Fraction mean delta from the
    recorded values; construction validates it against the summary
    means within float-rounding distance, so a forged delta that
    would flip the classification is refused. ``mean_delta_ms``
    is derived from the summaries, never stored.
    """

    classification: ComparisonClass
    baseline: TailGateResult
    candidate: TailGateResult
    mean_delta_exact: Fraction | None = None

    def __post_init__(self) -> None:
        if type(self.baseline) is not TailGateResult or type(
            self.candidate
        ) is not TailGateResult:
            raise TailRatioError("comparison sides must be TailGateResult")
        baseline = TailGateResult(
            verdict=self.baseline.verdict,
            summary=self.baseline.summary,
            policy=self.baseline.policy,
            breaches=self.baseline.breaches,
            signals=self.baseline.signals,
            slices=self.baseline.slices,
            worst_slice=self.baseline.worst_slice,
            reason=self.baseline.reason,
        )
        candidate = TailGateResult(
            verdict=self.candidate.verdict,
            summary=self.candidate.summary,
            policy=self.candidate.policy,
            breaches=self.candidate.breaches,
            signals=self.candidate.signals,
            slices=self.candidate.slices,
            worst_slice=self.candidate.worst_slice,
            reason=self.candidate.reason,
        )
        object.__setattr__(self, "baseline", baseline)
        object.__setattr__(self, "candidate", candidate)
        if baseline.policy != candidate.policy:
            raise TailRatioError("comparison sides must share one policy")
        float_delta = Fraction(candidate.summary.mean_ms) - Fraction(
            baseline.summary.mean_ms
        )
        if self.mean_delta_exact is None:
            object.__setattr__(self, "mean_delta_exact", float_delta)
        elif type(self.mean_delta_exact) is not Fraction:
            raise TailRatioError("mean_delta_exact must be a Fraction")
        exact = self.mean_delta_exact
        assert exact is not None
        # The exact delta may differ from the float-summary delta
        # only by float rounding of the two means.
        rounding_bound = (
            Fraction(max(baseline.summary.mean_ms, candidate.summary.mean_ms))
            * Fraction(1, 10**12)
        )
        if abs(exact - float_delta) > rounding_bound:
            raise TailRatioError(
                "mean_delta_exact disagrees with the summary means"
            )
        expected = _classify(baseline, candidate, exact)
        if self.classification is not expected:
            raise TailRatioError(
                f"classification {self.classification!r} disagrees with "
                f"derived {expected!r}"
            )

    @property
    def mean_delta_ms(self) -> float:
        return self.candidate.summary.mean_ms - self.baseline.summary.mean_ms

    @property
    def is_regression(self) -> bool:
        return self.classification is ComparisonClass.REGRESSION

    def to_dict(self) -> dict[str, object]:
        return {
            "classification": self.classification.value,
            "mean_delta_ms": self.mean_delta_ms,
            "baseline": self.baseline.to_dict(),
            "candidate": self.candidate.to_dict(),
        }


@dataclass(frozen=True)
class ReportedLatency:
    """A summary as reported by a run; percentiles may be missing."""

    mean_ms: float
    p50_ms: float | None = None
    p95_ms: float | None = None
    p99_ms: float | None = None
    tail_ratio: float | None = None

    def __post_init__(self) -> None:
        object.__setattr__(
            self,
            "mean_ms",
            _check_number("reported mean_ms", self.mean_ms, MIN_LATENCY_MS, MAX_LATENCY_MS),
        )
        for name in ("p50_ms", "p95_ms", "p99_ms"):
            value = getattr(self, name)
            if value is not None:
                object.__setattr__(
                    self,
                    name,
                    _check_number(
                        f"reported {name}", value, MIN_LATENCY_MS, MAX_LATENCY_MS
                    ),
                )
        if self.tail_ratio is not None:
            object.__setattr__(
                self,
                "tail_ratio",
                _check_number("reported tail_ratio", self.tail_ratio, 0.0, 1e18),
            )


def _validate_records(
    records: object, policy: TailPolicy | None = None
) -> tuple[LatencyRecord, ...]:
    if type(records) not in (list, tuple):
        raise TailRatioError("records must be a list or tuple of LatencyRecord")
    raw_items: tuple[object, ...] = tuple(
        cast("list[object] | tuple[object, ...]", records)
    )
    if not raw_items:
        raise TailRatioError("records must not be empty")
    if len(raw_items) > MAX_RECORDS:
        raise TailRatioError(f"records exceed {MAX_RECORDS}")
    # Rebuild every record through the constructor: a record mutated
    # after construction (object.__setattr__) or forged via
    # object.__new__ is revalidated field by field, never trusted.
    items: list[LatencyRecord] = []
    seen: set[str] = set()
    slices: set[str] = set()
    for item in raw_items:
        if type(item) is not LatencyRecord:
            raise TailRatioError(f"record must be a LatencyRecord, got {_safe_repr(item)}")
        record = LatencyRecord(
            case_id=getattr(item, "case_id", None),  # type: ignore[arg-type]
            latency_ms=getattr(item, "latency_ms", None),  # type: ignore[arg-type]
            slice_name=getattr(item, "slice_name", None),  # type: ignore[arg-type]
        )
        if record.case_id in seen:
            raise TailRatioError(f"duplicate case_id {record.case_id!r}")
        seen.add(record.case_id)
        slices.add(record.slice_name)
        items.append(record)
    if len(slices) > MAX_SLICES:
        raise TailRatioError(f"slices exceed {MAX_SLICES}")
    if policy is not None:
        policy = _rebuild_policy(policy)
    if policy is not None and policy.declared_slices:
        undeclared = slices - set(policy.declared_slices)
        if undeclared:
            raise TailRatioError(
                f"records carry undeclared slices {sorted(undeclared)}; "
                "declare slices in the policy before attribution"
            )
    return tuple(items)


def _nearest_rank(sorted_values: list[float], percentile: int) -> float:
    rank = -(-percentile * len(sorted_values) // 100)
    return sorted_values[max(1, rank) - 1]


def summarize_latencies(records: tuple[LatencyRecord, ...]) -> LatencySummary:
    """Mean and nearest-rank percentiles over the full recorded set."""
    items = _validate_records(records)
    values = sorted(r.latency_ms for r in items)
    mean = float(sum((Fraction(v) for v in values), Fraction(0)) / len(values))
    return LatencySummary(
        n=len(values),
        mean_ms=mean,
        p50_ms=_nearest_rank(values, 50),
        p95_ms=_nearest_rank(values, 95),
        p99_ms=_nearest_rank(values, 99),
        max_ms=values[-1],
    )


def evaluate_tail_gate(
    records: tuple[LatencyRecord, ...], policy: TailPolicy
) -> TailGateResult:
    """Gate one run on its tail shape; the mean never decides."""
    policy = _rebuild_policy(policy)
    items = _validate_records(records, policy)
    summary = summarize_latencies(items)
    breaches = _breaches_for(summary, policy)
    present = frozenset(r.slice_name for r in items)
    signals = _signals_for(summary, policy, breaches, present)
    verdict = _verdict_for(summary, policy, breaches, present)

    # Attribution reads excess above the threshold of the breach it
    # explains: the ratio threshold for tail pathology, the SLA
    # bound for an SLA breach, the max bound for a max breach. An
    # SLA breach never contaminates ratio attribution.
    if TailBreach.TAIL_RATIO in breaches:
        threshold = Fraction(policy.max_tail_ratio) * Fraction(summary.p50_ms)
    elif TailBreach.SLA_P99 in breaches:
        threshold = Fraction(policy.sla_p99_ms)
    elif TailBreach.MAX_LATENCY in breaches and policy.sla_max_ms is not None:
        threshold = Fraction(policy.sla_max_ms)
    else:
        threshold = min(
            Fraction(policy.max_tail_ratio) * Fraction(summary.p50_ms),
            Fraction(policy.sla_p99_ms),
        )
    by_slice: dict[str, list[LatencyRecord]] = {}
    for record in items:
        by_slice.setdefault(record.slice_name, []).append(record)
    tail_total = sum(1 for r in items if Fraction(r.latency_ms) > threshold)
    excess_total = sum(
        (Fraction(r.latency_ms) - threshold)
        for r in items
        if Fraction(r.latency_ms) > threshold
    )
    slices: list[TailSliceSummary] = []
    for name in sorted(by_slice):
        group = tuple(by_slice[name])
        tail_records = sum(
            1 for r in group if Fraction(r.latency_ms) > threshold
        )
        excess = sum(
            (Fraction(r.latency_ms) - threshold)
            for r in group
            if Fraction(r.latency_ms) > threshold
        )
        slices.append(
            TailSliceSummary(
                slice_name=name,
                summary=summarize_latencies(group),
                tail_records=tail_records,
                tail_share=(tail_records / tail_total) if tail_total else 0.0,
                tail_excess_share=(
                    float(excess / excess_total) if excess_total else 0.0
                ),
            )
        )
    slices.sort(
        key=lambda s: (
            -s.tail_excess_share,
            -s.tail_share,
            -s.summary.tail_ratio,
            -s.summary.p99_ms,
            s.slice_name,
        )
    )
    worst = slices[0].slice_name if breaches and slices and tail_total else None

    if verdict is TailVerdict.FAIL:
        names = ", ".join(b.value for b in breaches)
        attribution = f"; worst slice {worst!r}" if worst else ""
        reason = (
            f"tail gate breached ({names}): p99={summary.p99_ms:g}ms "
            f"against sla {policy.sla_p99_ms:g}ms, "
            f"tail_ratio={summary.tail_ratio:g} against bound "
            f"{policy.max_tail_ratio:g}, max={summary.max_ms:g}ms; "
            f"mean {summary.mean_ms:g}ms does not decide{attribution}"
        )
    elif verdict is TailVerdict.UNKNOWN:
        reason = (
            f"n={summary.n} cannot certify a pass "
            f"(min_samples={policy.min_samples}, "
            f"expected_samples={policy.expected_samples}): "
            "no breach observed, percentiles reported, verdict UNKNOWN"
        )
    else:
        reason = (
            f"p99={summary.p99_ms:g}ms within sla {policy.sla_p99_ms:g}ms "
            f"and tail_ratio={summary.tail_ratio:g} within bound "
            f"{policy.max_tail_ratio:g} over n={summary.n}"
        )
    return TailGateResult(
        verdict=verdict,
        summary=summary,
        policy=policy,
        breaches=breaches,
        signals=signals,
        slices=tuple(slices),
        worst_slice=worst,
        reason=reason,
    )


def compare_tail_gate(
    baseline_records: tuple[LatencyRecord, ...],
    candidate_records: tuple[LatencyRecord, ...],
    policy: TailPolicy,
) -> TailComparison:
    """Classify a candidate against a baseline under the same bounds.

    Both sides must record the same cases in the same slices:
    comparing different workloads would attribute workload change
    to the system. An improved mean with a breached tail is a
    regression; the mean delta is reported and never outvotes the
    candidate verdict or its tail movement.
    """
    policy = _rebuild_policy(policy)
    baseline_items = _validate_records(baseline_records, policy)
    candidate_items = _validate_records(candidate_records, policy)
    baseline_cases = {r.case_id: r.slice_name for r in baseline_items}
    candidate_cases = {r.case_id: r.slice_name for r in candidate_items}
    if baseline_cases != candidate_cases:
        raise TailRatioError(
            "baseline and candidate must record the same case ids in "
            "the same slices; refusing to compare different workloads"
        )
    baseline = evaluate_tail_gate(baseline_items, policy)
    candidate = evaluate_tail_gate(candidate_items, policy)
    exact_delta: Fraction = sum(
        (Fraction(r.latency_ms) for r in candidate_items), Fraction(0)
    ) / len(
        candidate_items
    ) - sum(
        (Fraction(r.latency_ms) for r in baseline_items), Fraction(0)
    ) / len(baseline_items)
    classification = _classify(baseline, candidate, exact_delta)
    return TailComparison(
        classification=classification,
        baseline=baseline,
        candidate=candidate,
        mean_delta_exact=exact_delta,
    )


def validate_reported_latency(
    reported: ReportedLatency,
    records: tuple[LatencyRecord, ...],
    *,
    rel_tolerance: float = 1e-6,
) -> LatencySummary:
    """Refuse a mean without percentiles; recompute every value.

    Returns the recomputed summary. A report whose percentiles or
    ratio disagree with the full recorded set is refused, so a
    flattering summary cannot be pasted over a bad tail.
    """
    if type(reported) is not ReportedLatency:
        raise TailRatioError(f"reported must be ReportedLatency, got {_safe_repr(reported)}")
    reported = ReportedLatency(
        mean_ms=getattr(reported, "mean_ms", None),  # type: ignore[arg-type]
        p50_ms=getattr(reported, "p50_ms", None),
        p95_ms=getattr(reported, "p95_ms", None),
        p99_ms=getattr(reported, "p99_ms", None),
        tail_ratio=getattr(reported, "tail_ratio", None),
    )
    _check_number("rel_tolerance", rel_tolerance, 0.0, 0.01)
    missing = [
        name
        for name in ("p50_ms", "p95_ms", "p99_ms", "tail_ratio")
        if getattr(reported, name) is None
    ]
    if missing:
        raise TailRatioError(
            "latency report carries a mean without "
            + ", ".join(missing)
            + ": percentiles and tail ratio are required beside any mean"
        )
    summary = summarize_latencies(records)
    pairs = (
        ("mean_ms", reported.mean_ms, summary.mean_ms),
        ("p50_ms", reported.p50_ms, summary.p50_ms),
        ("p95_ms", reported.p95_ms, summary.p95_ms),
        ("p99_ms", reported.p99_ms, summary.p99_ms),
        ("tail_ratio", reported.tail_ratio, summary.tail_ratio),
    )
    for name, claimed, actual in pairs:
        assert claimed is not None
        if abs(claimed - actual) > rel_tolerance * max(abs(actual), 1e-12):
            raise TailRatioError(
                f"reported {name}={claimed:g} disagrees with recomputed "
                f"{actual:g} over the full recorded set"
            )
    return summary


def render_gate_summary(result: TailGateResult) -> str:
    if type(result) is not TailGateResult:
        raise TailRatioError("render needs a TailGateResult")
    result = TailGateResult(
        verdict=result.verdict,
        summary=result.summary,
        policy=result.policy,
        breaches=result.breaches,
        signals=result.signals,
        slices=result.slices,
        worst_slice=result.worst_slice,
        reason=result.reason,
    )
    s = result.summary
    lines = [
        f"tail-ratio verdict: {result.verdict.value}",
        (
            f"n={s.n} mean_ms={s.mean_ms:.4f} p50_ms={s.p50_ms:.4f} "
            f"p95_ms={s.p95_ms:.4f} p99_ms={s.p99_ms:.4f} "
            f"max_ms={s.max_ms:.4f}"
        ),
        f"tail_ratio_p99_p50: {s.tail_ratio:.4f}",
    ]
    if result.signals:
        lines.append("signals: " + ", ".join(sig.value for sig in result.signals))
    if result.breaches:
        lines.append("breaches: " + ", ".join(b.value for b in result.breaches))
    for sl in result.slices:
        ss = sl.summary
        thin = (
            " (thin slice: percentiles unmeasured)"
            if ss.n < result.policy.min_samples
            else ""
        )
        lines.append(
            f"  SLICE slice={sl.slice_name} n={ss.n} "
            f"mean_ms={ss.mean_ms:.4f} p50_ms={ss.p50_ms:.4f} "
            f"p99_ms={ss.p99_ms:.4f} tail_ratio={ss.tail_ratio:.4f} "
            f"tail_share={sl.tail_share:.4f} "
            f"tail_excess_share={sl.tail_excess_share:.4f}{thin}"
        )
    lines.append(f"reason: {result.reason}")
    return "\n".join(lines)


# ---------------------------------------------------------------------------
# Strict JSON boundary
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class TailCase:
    policy: TailPolicy
    records: tuple[LatencyRecord, ...]
    baseline_records: tuple[LatencyRecord, ...] | None
    reported: ReportedLatency | None


def _no_duplicates(pairs: list[tuple[str, object]]) -> dict[str, object]:
    obj: dict[str, object] = {}
    for key, value in pairs:
        if key in obj:
            raise TailRatioError(f"duplicate JSON key {key!r}")
        obj[key] = value
    return obj


def _parse_int(text: str) -> int:
    if len(text.lstrip("-")) > 19:
        raise TailRatioError(f"integer literal too large: {text[:24]}...")
    return int(text)


def _parse_float(text: str) -> float:
    value = float(text)
    if not math.isfinite(value):
        raise TailRatioError(f"non-finite number literal: {text}")
    return value


def _reject_constant(name: str) -> object:
    raise TailRatioError(f"non-finite JSON constant {name} refused")


def _exact_keys(obj: dict[str, object], allowed: set[str], where: str) -> None:
    unknown = set(obj) - allowed
    if unknown:
        raise TailRatioError(f"{where}: unknown keys {sorted(unknown)}")


def _require_keys(obj: dict[str, object], required: set[str], where: str) -> None:
    missing = required - set(obj)
    if missing:
        raise TailRatioError(f"{where}: missing keys {sorted(missing)}")


def _as_object(value: object, where: str) -> dict[str, object]:
    if type(value) is not dict:
        raise TailRatioError(f"{where} must be an object")
    return cast("dict[str, object]", value)


def _records_from_json(value: object, where: str) -> tuple[LatencyRecord, ...]:
    if type(value) is not list:
        raise TailRatioError(f"{where} must be an array")
    records: list[LatencyRecord] = []
    for index, raw in enumerate(cast("list[object]", value)):
        item_where = f"{where}[{index}]"
        obj = _as_object(raw, item_where)
        _exact_keys(obj, {"case_id", "latency_ms", "slice"}, item_where)
        _require_keys(obj, {"case_id", "latency_ms", "slice"}, item_where)
        records.append(
            LatencyRecord(
                case_id=obj["case_id"],  # type: ignore[arg-type]
                latency_ms=obj["latency_ms"],  # type: ignore[arg-type]
                slice_name=obj["slice"],  # type: ignore[arg-type]
            )
        )
    return _validate_records(tuple(records))


def case_from_json(text: str) -> TailCase:
    """Parse a recorded tail-ratio case, fail closed on any defect."""
    if type(text) is not str:
        raise TailRatioError("case input must be text")
    if len(text) > MAX_INPUT_CHARS:
        raise TailRatioError(f"case input exceeds {MAX_INPUT_CHARS} characters")
    try:
        data = json.loads(
            text,
            object_pairs_hook=_no_duplicates,
            parse_int=_parse_int,
            parse_float=_parse_float,
            parse_constant=_reject_constant,
        )
    except TailRatioError:
        raise
    except (json.JSONDecodeError, RecursionError, ValueError) as exc:
        raise TailRatioError(f"invalid JSON: {exc}") from exc
    root = _as_object(data, "case")
    _exact_keys(
        root, {"policy", "records", "baseline_records", "reported"}, "case"
    )
    _require_keys(root, {"policy", "records"}, "case")
    policy_obj = _as_object(root["policy"], "policy")
    _exact_keys(
        policy_obj,
        {
            "sla_p99_ms", "max_tail_ratio", "min_samples",
            "expected_samples", "declared_slices", "sla_max_ms",
        },
        "policy",
    )
    _require_keys(policy_obj, {"sla_p99_ms", "max_tail_ratio"}, "policy")
    declared_raw = policy_obj.get("declared_slices", [])
    if type(declared_raw) is not list:
        raise TailRatioError("policy.declared_slices must be an array")
    policy_kwargs: dict[str, object] = {
        "sla_p99_ms": policy_obj["sla_p99_ms"],
        "max_tail_ratio": policy_obj["max_tail_ratio"],
        "declared_slices": tuple(cast("list[object]", declared_raw)),
    }
    for key in ("min_samples", "expected_samples", "sla_max_ms"):
        if key in policy_obj:
            policy_kwargs[key] = policy_obj[key]
    policy = TailPolicy(**policy_kwargs)  # type: ignore[arg-type]
    records = _validate_records(_records_from_json(root["records"], "records"), policy)
    baseline = (
        _validate_records(
            _records_from_json(root["baseline_records"], "baseline_records"), policy
        )
        if "baseline_records" in root
        else None
    )
    reported: ReportedLatency | None = None
    if "reported" in root:
        rep = _as_object(root["reported"], "reported")
        _exact_keys(
            rep, {"mean_ms", "p50_ms", "p95_ms", "p99_ms", "tail_ratio"}, "reported"
        )
        _require_keys(rep, {"mean_ms"}, "reported")
        reported = ReportedLatency(
            mean_ms=rep["mean_ms"],  # type: ignore[arg-type]
            p50_ms=rep.get("p50_ms"),  # type: ignore[arg-type]
            p95_ms=rep.get("p95_ms"),  # type: ignore[arg-type]
            p99_ms=rep.get("p99_ms"),  # type: ignore[arg-type]
            tail_ratio=rep.get("tail_ratio"),  # type: ignore[arg-type]
        )
        validate_reported_latency(reported, records)
    return TailCase(
        policy=policy, records=records,
        baseline_records=baseline, reported=reported,
    )
