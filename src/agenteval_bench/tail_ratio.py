"""Tail-ratio gate for latency-bearing runs (arena#107).

Averages hide tails. System A averages 100ms with every request
between 90 and 110ms; system B averages 80ms while 5 percent of
requests take 500ms. A mean-based gate crowns B. The users and the
timeouts feel B's tail, so the shape of the latency distribution is
itself a gateable signal: percentile latencies matter more than
averages, SLA compliance is read at P95/P99, and a P99/P50 ratio
that explodes indicates tail pathology even when the median is fast
(established mechanism, ported to this repo as adaptation).

Contract (from the issue, executable form):

* Every latency-bearing run reports P50, P95, P99 and the derived
  tail ratio P99/P50 alongside any mean. A reported summary that
  carries a mean without percentiles fails validation, and reported
  values are recomputed from the full recorded latency set, never
  trusted and never sampled.
* Gate rule, bounds declared per suite: a run fails if P99 exceeds
  the declared SLA percentile bound OR the tail ratio exceeds the
  declared ratio bound, regardless of mean or median movement. An
  improved mean with a breached tail is a regression, not a
  trade-off.
* A ratio breach is recorded as the named ``tail-pathology`` signal
  with the worst-slice breakdown (per workload cell or case class),
  so a legitimate bimodal workload shows up as two named slices.
  Attribution never rescues the headline: a declared slow slice
  explains the tail, the blended gate still cannot pass.
* Too few samples to read a P99 is UNKNOWN, never a pass.

Percentiles are nearest-rank over the full sorted set: the P99 of
n records is the observed value at rank ceil(0.99 * n). No
interpolation fabricates a latency nobody measured. Ratio and mean
comparisons use exact Fraction arithmetic over the recorded values,
so a ratio near the bound is decided exactly, not by float rounding.
Every quantity is bounded at the boundary: latency in
[1e-6, 1e12] ms, ratio bound in [1, 1e6], so the reported ratio
always fits a finite float.
"""

from __future__ import annotations

import json
import math
from dataclasses import dataclass
from enum import Enum
from fractions import Fraction
from typing import cast

MIN_LATENCY_MS = 1e-6
MAX_LATENCY_MS = 1e12
MAX_RATIO_BOUND = 1e6
MIN_SAMPLES_FLOOR = 20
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


class ComparisonClass(Enum):
    REGRESSION = "regression"
    IMPROVEMENT = "improvement"
    UNCHANGED = "unchanged"
    UNKNOWN = "unknown"


def _check_number(name: str, value: object, lo: float, hi: float) -> float:
    if type(value) not in (int, float):
        raise TailRatioError(f"{name} must be a number, got {value!r}")
    if type(value) is int and not lo <= value <= hi:
        raise TailRatioError(f"{name} must be in [{lo:g}, {hi:g}], got {value!r}")
    result = float(cast('int | float', value))
    if not math.isfinite(result) or not lo <= result <= hi:
        raise TailRatioError(f"{name} must be in [{lo:g}, {hi:g}], got {value!r}")
    return result


def _check_label(name: str, value: object) -> str:
    if type(value) is not str or not value.strip():
        raise TailRatioError(f"{name} must be a non-empty string, got {value!r}")
    if len(value) > MAX_LABEL_CHARS:
        raise TailRatioError(f"{name} exceeds {MAX_LABEL_CHARS} characters")
    if any(ord(ch) < 0x20 or ord(ch) == 0x7F for ch in value):
        raise TailRatioError(f"{name} contains control characters")
    return value


@dataclass(frozen=True)
class LatencyRecord:
    """One recorded latency, attributed to a named slice."""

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
    """Declared per-suite bounds. Bounds are inclusive: equal passes."""

    sla_p99_ms: float
    max_tail_ratio: float
    min_samples: int = 100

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
                f"min_samples must be an int, got {self.min_samples!r}"
            )
        if not MIN_SAMPLES_FLOOR <= self.min_samples <= MAX_RECORDS:
            raise TailRatioError(
                f"min_samples must be in [{MIN_SAMPLES_FLOOR}, {MAX_RECORDS}], "
                f"got {self.min_samples}"
            )

    def to_dict(self) -> dict[str, object]:
        return {
            "sla_p99_ms": self.sla_p99_ms,
            "max_tail_ratio": self.max_tail_ratio,
            "min_samples": self.min_samples,
        }


@dataclass(frozen=True)
class LatencySummary:
    """Percentiles over the full recorded set, mean beside them."""

    n: int
    mean_ms: float
    p50_ms: float
    p95_ms: float
    p99_ms: float
    tail_ratio: float

    def to_dict(self) -> dict[str, object]:
        return {
            "n": self.n,
            "mean_ms": self.mean_ms,
            "p50_ms": self.p50_ms,
            "p95_ms": self.p95_ms,
            "p99_ms": self.p99_ms,
            "tail_ratio": self.tail_ratio,
        }


@dataclass(frozen=True)
class TailSliceSummary:
    """One slice's own shape plus its share of the blended tail."""

    slice_name: str
    summary: LatencySummary
    tail_records: int
    tail_share: float

    def to_dict(self) -> dict[str, object]:
        return {
            "slice": self.slice_name,
            **self.summary.to_dict(),
            "tail_records": self.tail_records,
            "tail_share": self.tail_share,
        }


@dataclass(frozen=True)
class TailGateResult:
    verdict: TailVerdict
    summary: LatencySummary
    policy: TailPolicy
    breaches: tuple[TailBreach, ...]
    signals: tuple[str, ...]
    slices: tuple[TailSliceSummary, ...]
    worst_slice: str | None
    reason: str

    @property
    def passed(self) -> bool:
        return self.verdict is TailVerdict.PASS

    def to_dict(self) -> dict[str, object]:
        return {
            "verdict": self.verdict.value,
            "summary": self.summary.to_dict(),
            "policy": self.policy.to_dict(),
            "breaches": [b.value for b in self.breaches],
            "signals": list(self.signals),
            "slices": [s.to_dict() for s in self.slices],
            "worst_slice": self.worst_slice,
            "reason": self.reason,
        }


@dataclass(frozen=True)
class TailComparison:
    classification: ComparisonClass
    baseline: TailGateResult
    candidate: TailGateResult
    mean_delta_ms: float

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


def _validate_records(records: object) -> tuple[LatencyRecord, ...]:
    if type(records) not in (list, tuple):
        raise TailRatioError("records must be a list or tuple of LatencyRecord")
    items: tuple[object, ...] = tuple(cast('list[object] | tuple[object, ...]', records))
    if not items:
        raise TailRatioError("records must not be empty")
    if len(items) > MAX_RECORDS:
        raise TailRatioError(f"records exceed {MAX_RECORDS}")
    seen: set[str] = set()
    slices: set[str] = set()
    for item in items:
        if type(item) is not LatencyRecord:
            raise TailRatioError(f"record must be a LatencyRecord, got {item!r}")
        if item.case_id in seen:
            raise TailRatioError(f"duplicate case_id {item.case_id!r}")
        seen.add(item.case_id)
        slices.add(item.slice_name)
    if len(slices) > MAX_SLICES:
        raise TailRatioError(f"slices exceed {MAX_SLICES}")
    return cast('tuple[LatencyRecord, ...]', items)


def _nearest_rank(sorted_values: list[float], percentile: int) -> float:
    rank = -(-percentile * len(sorted_values) // 100)
    return sorted_values[max(1, rank) - 1]


def summarize_latencies(records: tuple[LatencyRecord, ...]) -> LatencySummary:
    """Mean and nearest-rank percentiles over the full recorded set."""
    items = _validate_records(records)
    values = sorted(r.latency_ms for r in items)
    mean = float(sum(Fraction(v) for v in values) / len(values))
    p50 = _nearest_rank(values, 50)
    p95 = _nearest_rank(values, 95)
    p99 = _nearest_rank(values, 99)
    ratio = float(Fraction(p99) / Fraction(p50))
    return LatencySummary(
        n=len(values), mean_ms=mean, p50_ms=p50, p95_ms=p95,
        p99_ms=p99, tail_ratio=ratio,
    )


def evaluate_tail_gate(
    records: tuple[LatencyRecord, ...], policy: TailPolicy
) -> TailGateResult:
    """Gate one run on its tail shape; the mean never decides."""
    if type(policy) is not TailPolicy:
        raise TailRatioError(f"policy must be a TailPolicy, got {policy!r}")
    items = _validate_records(records)
    summary = summarize_latencies(items)

    tail_threshold = Fraction(policy.max_tail_ratio) * Fraction(summary.p50_ms)
    by_slice: dict[str, list[LatencyRecord]] = {}
    for record in items:
        by_slice.setdefault(record.slice_name, []).append(record)
    tail_total = sum(
        1 for r in items if Fraction(r.latency_ms) > tail_threshold
    )
    slices: list[TailSliceSummary] = []
    for name in sorted(by_slice):
        group = tuple(by_slice[name])
        tail_records = sum(
            1 for r in group if Fraction(r.latency_ms) > tail_threshold
        )
        slices.append(
            TailSliceSummary(
                slice_name=name,
                summary=summarize_latencies(group),
                tail_records=tail_records,
                tail_share=(tail_records / tail_total) if tail_total else 0.0,
            )
        )
    slices.sort(
        key=lambda s: (-s.tail_share, -s.summary.tail_ratio, -s.summary.p99_ms,
                       s.slice_name)
    )
    worst = slices[0].slice_name if slices and tail_total else None

    if summary.n < policy.min_samples:
        return TailGateResult(
            verdict=TailVerdict.UNKNOWN,
            summary=summary,
            policy=policy,
            breaches=(),
            signals=("insufficient-samples",),
            slices=tuple(slices),
            worst_slice=worst,
            reason=(
                f"n={summary.n} below declared min_samples="
                f"{policy.min_samples}: a P99 read from this set "
                "cannot gate"
            ),
        )

    breaches: list[TailBreach] = []
    if Fraction(summary.p99_ms) > Fraction(policy.sla_p99_ms):
        breaches.append(TailBreach.SLA_P99)
    if Fraction(summary.p99_ms) > tail_threshold:
        breaches.append(TailBreach.TAIL_RATIO)
    signals: tuple[str, ...] = (
        ("tail-pathology",) if TailBreach.TAIL_RATIO in breaches else ()
    )
    if breaches:
        names = ", ".join(b.value for b in breaches)
        attribution = f"; worst slice {worst!r}" if worst else ""
        return TailGateResult(
            verdict=TailVerdict.FAIL,
            summary=summary,
            policy=policy,
            breaches=tuple(breaches),
            signals=signals,
            slices=tuple(slices),
            worst_slice=worst,
            reason=(
                f"tail gate breached ({names}): p99={summary.p99_ms:g}ms "
                f"against sla {policy.sla_p99_ms:g}ms, "
                f"tail_ratio={summary.tail_ratio:g} against bound "
                f"{policy.max_tail_ratio:g}; mean {summary.mean_ms:g}ms "
                f"does not decide{attribution}"
            ),
        )
    return TailGateResult(
        verdict=TailVerdict.PASS,
        summary=summary,
        policy=policy,
        breaches=(),
        signals=(),
        slices=tuple(slices),
        worst_slice=worst,
        reason=(
            f"p99={summary.p99_ms:g}ms within sla {policy.sla_p99_ms:g}ms "
            f"and tail_ratio={summary.tail_ratio:g} within bound "
            f"{policy.max_tail_ratio:g} over n={summary.n}"
        ),
    )


def compare_tail_gate(
    baseline_records: tuple[LatencyRecord, ...],
    candidate_records: tuple[LatencyRecord, ...],
    policy: TailPolicy,
) -> TailComparison:
    """Classify a candidate against a baseline under the same bounds.

    An improved mean with a breached tail is a regression. The mean
    delta is reported; it never outvotes the candidate verdict.
    """
    baseline = evaluate_tail_gate(baseline_records, policy)
    candidate = evaluate_tail_gate(candidate_records, policy)
    mean_delta = candidate.summary.mean_ms - baseline.summary.mean_ms
    if TailVerdict.UNKNOWN in (baseline.verdict, candidate.verdict):
        classification = ComparisonClass.UNKNOWN
    elif candidate.verdict is TailVerdict.FAIL and (
        baseline.verdict is TailVerdict.PASS or mean_delta < 0
    ):
        classification = ComparisonClass.REGRESSION
    elif candidate.verdict is TailVerdict.PASS and (
        baseline.verdict is TailVerdict.FAIL or mean_delta < 0
    ):
        classification = ComparisonClass.IMPROVEMENT
    else:
        classification = ComparisonClass.UNCHANGED
    return TailComparison(
        classification=classification,
        baseline=baseline,
        candidate=candidate,
        mean_delta_ms=mean_delta,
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
        raise TailRatioError(f"reported must be ReportedLatency, got {reported!r}")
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
    s = result.summary
    lines = [
        f"tail-ratio verdict: {result.verdict.value}",
        (
            f"n={s.n} mean_ms={s.mean_ms:.4f} p50_ms={s.p50_ms:.4f} "
            f"p95_ms={s.p95_ms:.4f} p99_ms={s.p99_ms:.4f}"
        ),
        f"tail_ratio_p99_p50: {s.tail_ratio:.4f}",
    ]
    if result.signals:
        lines.append("signals: " + ", ".join(result.signals))
    if result.breaches:
        lines.append("breaches: " + ", ".join(b.value for b in result.breaches))
    for sl in result.slices:
        ss = sl.summary
        lines.append(
            f"  SLICE slice={sl.slice_name} n={ss.n} "
            f"mean_ms={ss.mean_ms:.4f} p50_ms={ss.p50_ms:.4f} "
            f"p99_ms={ss.p99_ms:.4f} tail_ratio={ss.tail_ratio:.4f} "
            f"tail_share={sl.tail_share:.4f}"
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
    return cast('dict[str, object]', value)


def _records_from_json(value: object, where: str) -> tuple[LatencyRecord, ...]:
    if type(value) is not list:
        raise TailRatioError(f"{where} must be an array")
    records: list[LatencyRecord] = []
    for index, raw in enumerate(cast('list[object]', value)):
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
    _exact_keys(policy_obj, {"sla_p99_ms", "max_tail_ratio", "min_samples"}, "policy")
    _require_keys(policy_obj, {"sla_p99_ms", "max_tail_ratio"}, "policy")
    policy = TailPolicy(
        sla_p99_ms=policy_obj["sla_p99_ms"],  # type: ignore[arg-type]
        max_tail_ratio=policy_obj["max_tail_ratio"],  # type: ignore[arg-type]
        min_samples=policy_obj.get("min_samples", 100),  # type: ignore[arg-type]
    )
    records = _records_from_json(root["records"], "records")
    baseline = (
        _records_from_json(root["baseline_records"], "baseline_records")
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
