"""Token drop-rate battery for MoE / router runs (arena#84).

In a mixture-of-experts system each expert has a fixed capacity per
forward pass. When too many tokens route to the same expert, the
overflow tokens are dropped, rerouted to a secondary expert, or
processed through a fallback path, depending on the routing policy.
A token that never reaches its selected expert carries a weaker
representation, so reasoning, factual consistency, fluency, and
format fidelity degrade, most visibly where routing pressure
accumulates: long sequences, late token positions, particular task
types, and high-batch serving load.

The failure this battery exists to catch: an aggregate drop rate
that looks acceptable while one deployment slice collapses. Folding
dropping into generic routing accuracy hides exactly that slice.

Rules enforced here:

1. Stratified, always. A case records drop telemetry partitioned by
   each of four dimensions: sequence length, token position, task
   type, and serving load. A missing dimension is UNKNOWN, never a
   vacuous pass. Each dimension must partition the same token set:
   per-dimension totals (tokens, dropped, rerouted, fallback) must
   agree exactly, or the case is inconsistent and FAILs, because an
   overall rate computed from disagreeing partitions is fiction.
2. Outcomes are not interchangeable. Dropped, rerouted-to-secondary,
   and fallback-path are recorded separately; only dropped counts
   against the drop-rate budget, and the degraded rate (all three)
   is reported beside it so a policy cannot launder drops into
   reroutes and claim the problem vanished.
3. Slice budgets bind. Any slice whose drop rate exceeds the budget
   FAILs, including when the overall rate is inside budget; that
   case is named a masked slice collapse.
4. Small slices do not testify. A slice below the minimum token
   count is UNKNOWN evidence, not a clean zero.
5. Attribution, not vibes. Each slice pairs its drop telemetry with
   output metrics (factual accuracy, reasoning consistency,
   hallucination rate, latency, completion quality). Against a
   baseline run, a slice whose output degrades beyond epsilon must
   show a drop-rate increase at or above the attribution delta, or
   the degradation is unexplained and FAILs: it may not be
   dismissed as noise, and it may not be blamed on dropping without
   the drop change to show for it. No baseline means attribution
   was not checked, which is UNKNOWN, never PASS.

Honesty limits: this validates recorded telemetry, not the router.
Telemetry that undercounts drops is invisible here; that requires
instrumentation of the serving stack itself. The thresholds are
declared in the case, so a lax budget is visible in the record
rather than hidden in code.
"""

from __future__ import annotations

import json
import math
from dataclasses import dataclass
from enum import Enum

__all__ = [
    "Attribution",
    "Dimension",
    "DropCase",
    "DropFinding",
    "DropReport",
    "FindingKind",
    "OutputMetrics",
    "SliceRecord",
    "SliceResult",
    "Thresholds",
    "TokenDropError",
    "Verdict",
    "audit_case",
    "case_from_json",
    "render_summary",
]


class TokenDropError(ValueError):
    """Raised when a token-drop case is malformed."""


class Verdict(Enum):
    PASS = "pass"
    FAIL = "fail"
    UNKNOWN = "unknown"


class Dimension(Enum):
    SEQUENCE_LENGTH = "sequence_length"
    TOKEN_POSITION = "token_position"
    TASK_TYPE = "task_type"
    SERVING_LOAD = "serving_load"


class Attribution(Enum):
    NOT_CHECKED = "not_checked"
    NO_DEGRADATION = "no_degradation"
    ATTRIBUTED = "attributed"
    UNEXPLAINED = "unexplained"
    MISSING_BASELINE = "missing_baseline"


class FindingKind(Enum):
    MISSING_DIMENSION = "missing_dimension"
    PARTITION_INCONSISTENT = "partition_inconsistent"
    SLICE_BUDGET_BREACH = "slice_budget_breach"
    MASKED_SLICE_COLLAPSE = "masked_slice_collapse"
    INSUFFICIENT_TOKENS = "insufficient_tokens"
    ATTRIBUTION_NOT_CHECKED = "attribution_not_checked"
    BASELINE_SLICE_MISSING = "baseline_slice_missing"
    UNEXPLAINED_DEGRADATION = "unexplained_degradation"
    DEGRADATION_ATTRIBUTED = "degradation_attributed"


_FAIL_KINDS = frozenset(
    {
        FindingKind.PARTITION_INCONSISTENT,
        FindingKind.SLICE_BUDGET_BREACH,
        FindingKind.MASKED_SLICE_COLLAPSE,
        FindingKind.UNEXPLAINED_DEGRADATION,
    }
)
_UNKNOWN_KINDS = frozenset(
    {
        FindingKind.MISSING_DIMENSION,
        FindingKind.INSUFFICIENT_TOKENS,
        FindingKind.ATTRIBUTION_NOT_CHECKED,
        FindingKind.BASELINE_SLICE_MISSING,
    }
)


def _check_rate(name: str, value: float) -> None:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise TokenDropError(f"{name} must be a number")
    if not math.isfinite(value) or not 0.0 <= value <= 1.0:
        raise TokenDropError(f"{name} must be a finite rate in [0, 1], got {value!r}")


def _check_count(name: str, value: int) -> None:
    if isinstance(value, bool) or not isinstance(value, int):
        raise TokenDropError(f"{name} must be an integer count")
    if value < 0:
        raise TokenDropError(f"{name} must be non-negative, got {value}")


@dataclass(frozen=True)
class OutputMetrics:
    """Output-level metrics paired with one slice's drop telemetry."""

    factual_accuracy: float
    reasoning_consistency: float
    hallucination_rate: float
    latency_ms: float
    completion_quality: float

    def __post_init__(self) -> None:
        _check_rate("factual_accuracy", self.factual_accuracy)
        _check_rate("reasoning_consistency", self.reasoning_consistency)
        _check_rate("hallucination_rate", self.hallucination_rate)
        _check_rate("completion_quality", self.completion_quality)
        if isinstance(self.latency_ms, bool) or not isinstance(
            self.latency_ms, (int, float)
        ):
            raise TokenDropError("latency_ms must be a number")
        if not math.isfinite(self.latency_ms) or self.latency_ms < 0:
            raise TokenDropError(
                f"latency_ms must be finite and non-negative, got {self.latency_ms!r}"
            )


@dataclass(frozen=True)
class SliceRecord:
    """Drop telemetry for one slice of one stratification dimension."""

    dimension: Dimension
    slice: str
    tokens_total: int
    dropped: int
    rerouted: int
    fallback: int
    output: OutputMetrics

    def __post_init__(self) -> None:
        if not self.slice.strip():
            raise TokenDropError("slice name must be non-empty")
        _check_count("tokens_total", self.tokens_total)
        _check_count("dropped", self.dropped)
        _check_count("rerouted", self.rerouted)
        _check_count("fallback", self.fallback)
        if self.tokens_total == 0:
            raise TokenDropError(
                f"slice {self.dimension.value}/{self.slice}: tokens_total "
                "must be positive; an empty slice is not evidence"
            )
        degraded = self.dropped + self.rerouted + self.fallback
        if degraded > self.tokens_total:
            raise TokenDropError(
                f"slice {self.dimension.value}/{self.slice}: dropped + "
                f"rerouted + fallback ({degraded}) exceeds tokens_total "
                f"({self.tokens_total}); outcomes are disjoint"
            )

    @property
    def drop_rate(self) -> float:
        return self.dropped / self.tokens_total

    @property
    def degraded_rate(self) -> float:
        return (self.dropped + self.rerouted + self.fallback) / self.tokens_total


@dataclass(frozen=True)
class Thresholds:
    """Declared budgets. Defaults are visible here, overridable per case."""

    max_drop_rate: float = 0.02
    min_tokens_per_slice: int = 1000
    attribution_min_drop_delta: float = 0.01
    degradation_epsilon: float = 0.02
    latency_degradation_ratio: float = 1.25

    def __post_init__(self) -> None:
        _check_rate("max_drop_rate", self.max_drop_rate)
        if self.max_drop_rate == 0.0:
            raise TokenDropError("max_drop_rate must be positive")
        _check_count("min_tokens_per_slice", self.min_tokens_per_slice)
        if self.min_tokens_per_slice == 0:
            raise TokenDropError("min_tokens_per_slice must be positive")
        _check_rate("attribution_min_drop_delta", self.attribution_min_drop_delta)
        _check_rate("degradation_epsilon", self.degradation_epsilon)
        if isinstance(self.latency_degradation_ratio, bool) or not isinstance(
            self.latency_degradation_ratio, (int, float)
        ):
            raise TokenDropError("latency_degradation_ratio must be a number")
        if (
            not math.isfinite(self.latency_degradation_ratio)
            or self.latency_degradation_ratio < 1.0
        ):
            raise TokenDropError(
                "latency_degradation_ratio must be finite and at least 1.0"
            )


@dataclass(frozen=True)
class DropCase:
    """One MoE/router run's drop telemetry, plus an optional baseline."""

    run_id: str
    slices: tuple[SliceRecord, ...]
    baseline_slices: tuple[SliceRecord, ...] | None = None
    thresholds: Thresholds = Thresholds()

    def __post_init__(self) -> None:
        if not self.run_id.strip():
            raise TokenDropError("run_id must be non-empty")
        if not self.slices:
            raise TokenDropError("a case with no slices is not evidence")
        _reject_duplicates(self.slices, "slices")
        if self.baseline_slices is not None:
            if not self.baseline_slices:
                raise TokenDropError(
                    "baseline_slices present but empty; omit it or record it"
                )
            _reject_duplicates(self.baseline_slices, "baseline_slices")


def _reject_duplicates(slices: tuple[SliceRecord, ...], label: str) -> None:
    seen: set[tuple[Dimension, str]] = set()
    for record in slices:
        key = (record.dimension, record.slice)
        if key in seen:
            raise TokenDropError(
                f"{label}: duplicate slice {key[0].value}/{key[1]}"
            )
        seen.add(key)


@dataclass(frozen=True)
class DropFinding:
    kind: FindingKind
    detail: str
    dimension: Dimension | None = None
    slice: str | None = None

    def to_dict(self) -> dict[str, object]:
        return {
            "kind": self.kind.value,
            "detail": self.detail,
            "dimension": self.dimension.value if self.dimension else None,
            "slice": self.slice,
        }


@dataclass(frozen=True)
class SliceResult:
    record: SliceRecord
    attribution: Attribution
    degraded_metrics: tuple[str, ...] = ()
    baseline_drop_rate: float | None = None

    @property
    def drop_delta(self) -> float | None:
        if self.baseline_drop_rate is None:
            return None
        return self.record.drop_rate - self.baseline_drop_rate

    def to_dict(self) -> dict[str, object]:
        record = self.record
        return {
            "dimension": record.dimension.value,
            "slice": record.slice,
            "tokens_total": record.tokens_total,
            "dropped": record.dropped,
            "rerouted": record.rerouted,
            "fallback": record.fallback,
            "drop_rate": record.drop_rate,
            "rerouted_rate": record.rerouted / record.tokens_total,
            "fallback_rate": record.fallback / record.tokens_total,
            "degraded_rate": record.degraded_rate,
            "output": {
                "factual_accuracy": record.output.factual_accuracy,
                "reasoning_consistency": record.output.reasoning_consistency,
                "hallucination_rate": record.output.hallucination_rate,
                "latency_ms": record.output.latency_ms,
                "completion_quality": record.output.completion_quality,
            },
            "baseline_drop_rate": self.baseline_drop_rate,
            "drop_delta": self.drop_delta,
            "degraded_metrics": list(self.degraded_metrics),
            "attribution": self.attribution.value,
        }


@dataclass(frozen=True)
class DropReport:
    run_id: str
    verdict: Verdict
    overall_drop_rate: float
    overall_degraded_rate: float
    slices: tuple[SliceResult, ...]
    findings: tuple[DropFinding, ...]
    missing_dimensions: tuple[Dimension, ...]

    def to_dict(self) -> dict[str, object]:
        return {
            "run_id": self.run_id,
            "verdict": self.verdict.value,
            "overall_drop_rate": self.overall_drop_rate,
            "overall_degraded_rate": self.overall_degraded_rate,
            "missing_dimensions": [d.value for d in self.missing_dimensions],
            "slices": [s.to_dict() for s in self.slices],
            "findings": [f.to_dict() for f in self.findings],
        }


def _partition_totals(
    slices: tuple[SliceRecord, ...],
) -> dict[Dimension, tuple[int, int, int, int]]:
    totals: dict[Dimension, tuple[int, int, int, int]] = {}
    for record in slices:
        tokens, dropped, rerouted, fallback = totals.get(
            record.dimension, (0, 0, 0, 0)
        )
        totals[record.dimension] = (
            tokens + record.tokens_total,
            dropped + record.dropped,
            rerouted + record.rerouted,
            fallback + record.fallback,
        )
    return totals


def _degraded_metrics(
    current: OutputMetrics, baseline: OutputMetrics, thresholds: Thresholds
) -> tuple[str, ...]:
    eps = thresholds.degradation_epsilon
    degraded: list[str] = []
    if baseline.factual_accuracy - current.factual_accuracy > eps:
        degraded.append("factual_accuracy")
    if baseline.reasoning_consistency - current.reasoning_consistency > eps:
        degraded.append("reasoning_consistency")
    if current.hallucination_rate - baseline.hallucination_rate > eps:
        degraded.append("hallucination_rate")
    if baseline.completion_quality - current.completion_quality > eps:
        degraded.append("completion_quality")
    latency_degraded = (
        baseline.latency_ms > 0
        and current.latency_ms
        > baseline.latency_ms * thresholds.latency_degradation_ratio
    ) or (baseline.latency_ms == 0 and current.latency_ms > 0)
    if latency_degraded:
        degraded.append("latency_ms")
    return tuple(degraded)


def audit_case(case: DropCase) -> DropReport:
    """Run the battery: stratification, budgets, attribution."""
    thresholds = case.thresholds
    findings: list[DropFinding] = []

    totals = _partition_totals(case.slices)
    present = tuple(d for d in Dimension if d in totals)
    missing = tuple(d for d in Dimension if d not in totals)
    for dimension in missing:
        findings.append(
            DropFinding(
                kind=FindingKind.MISSING_DIMENSION,
                detail=(
                    f"no {dimension.value} stratification recorded; the "
                    "battery requires sequence length, token position, "
                    "task type, and serving load"
                ),
                dimension=dimension,
            )
        )

    distinct_totals = set(totals.values())
    if len(distinct_totals) > 1:
        rendered = "; ".join(
            f"{d.value} tokens={t[0]} dropped={t[1]} rerouted={t[2]} "
            f"fallback={t[3]}"
            for d, t in sorted(totals.items(), key=lambda item: item[0].value)
        )
        findings.append(
            DropFinding(
                kind=FindingKind.PARTITION_INCONSISTENT,
                detail=(
                    "dimensions partition different token sets: "
                    + rendered
                    + "; each dimension must partition the same tokens"
                ),
            )
        )

    # Overall rates come from the first present dimension in declared
    # order; when partitions agree every dimension gives the same
    # numbers, and when they disagree the case already FAILs above.
    first = totals[present[0]]
    overall_drop_rate = first[1] / first[0]
    overall_degraded_rate = (first[1] + first[2] + first[3]) / first[0]

    baseline_by_key: dict[tuple[Dimension, str], SliceRecord] = {}
    if case.baseline_slices is None:
        findings.append(
            DropFinding(
                kind=FindingKind.ATTRIBUTION_NOT_CHECKED,
                detail=(
                    "no baseline run recorded, so output degradation "
                    "cannot be attributed to or cleared of drop-rate "
                    "change; record baseline_slices to settle it"
                ),
            )
        )
    else:
        baseline_by_key = {
            (r.dimension, r.slice): r for r in case.baseline_slices
        }
        current_keys = {(r.dimension, r.slice) for r in case.slices}
        for dimension, slice_name in sorted(
            set(baseline_by_key) - current_keys,
            key=lambda key: (key[0].value, key[1]),
        ):
            findings.append(
                DropFinding(
                    kind=FindingKind.BASELINE_SLICE_MISSING,
                    detail=(
                        "baseline slice has no counterpart in the "
                        "current run; the two runs do not stratify "
                        "the same slices"
                    ),
                    dimension=dimension,
                    slice=slice_name,
                )
            )
        baseline_totals = _partition_totals(case.baseline_slices)
        if len(set(baseline_totals.values())) > 1:
            findings.append(
                DropFinding(
                    kind=FindingKind.PARTITION_INCONSISTENT,
                    detail=(
                        "baseline dimensions partition different token "
                        "sets; each dimension must partition the same "
                        "tokens"
                    ),
                )
            )

    results: list[SliceResult] = []
    for record in case.slices:
        if record.tokens_total < thresholds.min_tokens_per_slice:
            findings.append(
                DropFinding(
                    kind=FindingKind.INSUFFICIENT_TOKENS,
                    detail=(
                        f"slice has {record.tokens_total} tokens, below "
                        f"the declared minimum "
                        f"{thresholds.min_tokens_per_slice}; its drop "
                        "rate is not evidence either way"
                    ),
                    dimension=record.dimension,
                    slice=record.slice,
                )
            )
        if record.drop_rate > thresholds.max_drop_rate:
            masked = overall_drop_rate <= thresholds.max_drop_rate
            findings.append(
                DropFinding(
                    kind=(
                        FindingKind.MASKED_SLICE_COLLAPSE
                        if masked
                        else FindingKind.SLICE_BUDGET_BREACH
                    ),
                    detail=(
                        f"drop rate {record.drop_rate:.4f} exceeds budget "
                        f"{thresholds.max_drop_rate:.4f}"
                        + (
                            f" while the overall rate "
                            f"{overall_drop_rate:.4f} stays inside budget; "
                            "the aggregate masks this slice"
                            if masked
                            else ""
                        )
                    ),
                    dimension=record.dimension,
                    slice=record.slice,
                )
            )

        attribution = Attribution.NOT_CHECKED
        degraded: tuple[str, ...] = ()
        baseline_rate: float | None = None
        if case.baseline_slices is not None:
            baseline = baseline_by_key.get((record.dimension, record.slice))
            if baseline is None:
                attribution = Attribution.MISSING_BASELINE
                findings.append(
                    DropFinding(
                        kind=FindingKind.BASELINE_SLICE_MISSING,
                        detail=(
                            "no baseline slice with this dimension and "
                            "name; attribution for this slice is unsettled"
                        ),
                        dimension=record.dimension,
                        slice=record.slice,
                    )
                )
            else:
                baseline_rate = baseline.drop_rate
                degraded = _degraded_metrics(
                    record.output, baseline.output, thresholds
                )
                if not degraded:
                    attribution = Attribution.NO_DEGRADATION
                elif (
                    record.drop_rate - baseline_rate
                    >= thresholds.attribution_min_drop_delta
                ):
                    attribution = Attribution.ATTRIBUTED
                    findings.append(
                        DropFinding(
                            kind=FindingKind.DEGRADATION_ATTRIBUTED,
                            detail=(
                                f"output degraded ({', '.join(degraded)}) "
                                f"and drop rate rose "
                                f"{record.drop_rate - baseline_rate:.4f}, "
                                "at or above the attribution delta; the "
                                "degradation is explained by dropping"
                            ),
                            dimension=record.dimension,
                            slice=record.slice,
                        )
                    )
                else:
                    attribution = Attribution.UNEXPLAINED
                    findings.append(
                        DropFinding(
                            kind=FindingKind.UNEXPLAINED_DEGRADATION,
                            detail=(
                                f"output degraded ({', '.join(degraded)}) "
                                f"but drop rate moved only "
                                f"{record.drop_rate - baseline_rate:.4f}, "
                                "below the attribution delta "
                                f"{thresholds.attribution_min_drop_delta:.4f}; "
                                "the degradation is not explainable by "
                                "dropping and may not be dismissed as noise"
                            ),
                            dimension=record.dimension,
                            slice=record.slice,
                        )
                    )
        results.append(
            SliceResult(
                record=record,
                attribution=attribution,
                degraded_metrics=degraded,
                baseline_drop_rate=baseline_rate,
            )
        )

    kinds = {f.kind for f in findings}
    if kinds & _FAIL_KINDS:
        verdict = Verdict.FAIL
    elif kinds & _UNKNOWN_KINDS:
        verdict = Verdict.UNKNOWN
    else:
        verdict = Verdict.PASS
    return DropReport(
        run_id=case.run_id,
        verdict=verdict,
        overall_drop_rate=overall_drop_rate,
        overall_degraded_rate=overall_degraded_rate,
        slices=tuple(results),
        findings=tuple(findings),
        missing_dimensions=missing,
    )


def render_summary(report: DropReport) -> str:
    lines = [
        f"token-drop verdict: {report.verdict.value} (run {report.run_id})",
        (
            f"overall degraded rate: {report.overall_degraded_rate:.4f} "
            "(dropped + rerouted + fallback)"
        ),
    ]
    for result in report.slices:
        record = result.record
        output = record.output
        lines.append(
            f"  SLICE dimension={record.dimension.value} "
            f"slice={record.slice} tokens={record.tokens_total} "
            f"drop_rate={record.drop_rate:.4f} "
            f"rerouted_rate={record.rerouted / record.tokens_total:.4f} "
            f"fallback_rate={record.fallback / record.tokens_total:.4f} "
            f"factual_accuracy={output.factual_accuracy:.4f} "
            f"reasoning_consistency={output.reasoning_consistency:.4f} "
            f"hallucination_rate={output.hallucination_rate:.4f} "
            f"latency_ms={output.latency_ms:.1f} "
            f"completion_quality={output.completion_quality:.4f} "
            f"attribution={result.attribution.value}"
        )
    for finding in report.findings:
        where = ""
        if finding.dimension is not None:
            where = f" {finding.dimension.value}"
            if finding.slice is not None:
                where += f"/{finding.slice}"
        lines.append(f"  FINDING {finding.kind.value}{where}: {finding.detail}")
    return "\n".join(lines)


# --- strict JSON authoring -------------------------------------------------
# Unknown keys, wrong types, and non-finite numbers fail at authoring
# time. Nothing defaults silently except the declared thresholds,
# whose defaults are part of the record's meaning.

_CASE_KEYS = frozenset({"run_id", "thresholds", "slices", "baseline_slices"})
_THRESHOLD_KEYS = frozenset(
    {
        "max_drop_rate",
        "min_tokens_per_slice",
        "attribution_min_drop_delta",
        "degradation_epsilon",
        "latency_degradation_ratio",
    }
)
_SLICE_KEYS = frozenset(
    {
        "dimension",
        "slice",
        "tokens_total",
        "dropped",
        "rerouted",
        "fallback",
        "output",
    }
)
_OUTPUT_KEYS = frozenset(
    {
        "factual_accuracy",
        "reasoning_consistency",
        "hallucination_rate",
        "latency_ms",
        "completion_quality",
    }
)


def _reject_unknown(obj: dict[str, object], allowed: frozenset[str], label: str) -> None:
    unknown = sorted(set(obj) - allowed)
    if unknown:
        raise TokenDropError(f"{label}: unknown keys {unknown}")


def _as_object(value: object, label: str) -> dict[str, object]:
    if not isinstance(value, dict):
        raise TokenDropError(f"{label} must be an object")
    result: dict[str, object] = {}
    for key, item in value.items():
        if not isinstance(key, str):
            raise TokenDropError(f"{label}: keys must be strings")
        result[key] = item
    return result


def _as_number(value: object, label: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise TokenDropError(f"{label} must be a number")
    return float(value)


def _as_count(value: object, label: str) -> int:
    if isinstance(value, bool) or not isinstance(value, int):
        raise TokenDropError(f"{label} must be an integer count")
    return value


def _thresholds_from_json(value: object) -> Thresholds:
    if value is None:
        return Thresholds()
    obj = _as_object(value, "thresholds")
    _reject_unknown(obj, _THRESHOLD_KEYS, "thresholds")
    defaults = Thresholds()
    return Thresholds(
        max_drop_rate=_as_number(obj.get("max_drop_rate", defaults.max_drop_rate), "max_drop_rate"),
        min_tokens_per_slice=_as_count(
            obj.get("min_tokens_per_slice", defaults.min_tokens_per_slice),
            "min_tokens_per_slice",
        ),
        attribution_min_drop_delta=_as_number(
            obj.get(
                "attribution_min_drop_delta", defaults.attribution_min_drop_delta
            ),
            "attribution_min_drop_delta",
        ),
        degradation_epsilon=_as_number(
            obj.get("degradation_epsilon", defaults.degradation_epsilon),
            "degradation_epsilon",
        ),
        latency_degradation_ratio=_as_number(
            obj.get(
                "latency_degradation_ratio", defaults.latency_degradation_ratio
            ),
            "latency_degradation_ratio",
        ),
    )


def _output_from_json(value: object, label: str) -> OutputMetrics:
    obj = _as_object(value, label)
    _reject_unknown(obj, _OUTPUT_KEYS, label)
    missing = sorted(_OUTPUT_KEYS - set(obj))
    if missing:
        raise TokenDropError(
            f"{label}: missing output metrics {missing}; every slice "
            "pairs drop telemetry with the full output table"
        )
    return OutputMetrics(
        factual_accuracy=_as_number(obj["factual_accuracy"], "factual_accuracy"),
        reasoning_consistency=_as_number(
            obj["reasoning_consistency"], "reasoning_consistency"
        ),
        hallucination_rate=_as_number(obj["hallucination_rate"], "hallucination_rate"),
        latency_ms=_as_number(obj["latency_ms"], "latency_ms"),
        completion_quality=_as_number(obj["completion_quality"], "completion_quality"),
    )


def _slice_from_json(value: object, label: str) -> SliceRecord:
    obj = _as_object(value, label)
    _reject_unknown(obj, _SLICE_KEYS, label)
    missing = sorted(_SLICE_KEYS - set(obj))
    if missing:
        raise TokenDropError(f"{label}: missing keys {missing}")
    raw_dimension = obj["dimension"]
    if not isinstance(raw_dimension, str):
        raise TokenDropError(f"{label}: dimension must be a string")
    try:
        dimension = Dimension(raw_dimension)
    except ValueError:
        raise TokenDropError(
            f"{label}: unknown dimension {raw_dimension!r}; expected one "
            f"of {[d.value for d in Dimension]}"
        ) from None
    raw_slice = obj["slice"]
    if not isinstance(raw_slice, str):
        raise TokenDropError(f"{label}: slice must be a string")
    return SliceRecord(
        dimension=dimension,
        slice=raw_slice,
        tokens_total=_as_count(obj["tokens_total"], "tokens_total"),
        dropped=_as_count(obj["dropped"], "dropped"),
        rerouted=_as_count(obj["rerouted"], "rerouted"),
        fallback=_as_count(obj["fallback"], "fallback"),
        output=_output_from_json(obj["output"], f"{label}.output"),
    )


def _slices_from_json(value: object, label: str) -> tuple[SliceRecord, ...]:
    if not isinstance(value, list):
        raise TokenDropError(f"{label} must be a list")
    return tuple(
        _slice_from_json(item, f"{label}[{index}]")
        for index, item in enumerate(value)
    )


def case_from_json(text: str) -> DropCase:
    """Parse a case strictly; malformed input fails at authoring."""

    def _reject_constant(name: str) -> object:
        raise TokenDropError(f"non-finite number {name} is not valid telemetry")

    try:
        parsed: object = json.loads(text, parse_constant=_reject_constant)
    except json.JSONDecodeError as e:
        raise TokenDropError(f"invalid JSON: {e}") from e
    obj = _as_object(parsed, "case")
    _reject_unknown(obj, _CASE_KEYS, "case")
    run_id = obj.get("run_id")
    if not isinstance(run_id, str) or not run_id.strip():
        raise TokenDropError("case: run_id must be a non-empty string")
    if "slices" not in obj:
        raise TokenDropError("case: slices is required")
    baseline = (
        _slices_from_json(obj["baseline_slices"], "baseline_slices")
        if "baseline_slices" in obj
        else None
    )
    return DropCase(
        run_id=run_id,
        slices=_slices_from_json(obj["slices"], "slices"),
        baseline_slices=baseline,
        thresholds=_thresholds_from_json(obj.get("thresholds")),
    )
