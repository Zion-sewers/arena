"""Partition-boundary failure metrics and signal ordering (arena#68).

Whenever input is partitioned (pages, chunks, tiles, frames, shards),
claims whose supporting evidence intersects a partition boundary get a
dedicated failure rate, reported alongside the headline rate and never
folded into it: a healthy headline can hide a broken partition policy
(overlap too narrow, a chunker splitting entities, page-break logic),
and a rising boundary rate indicts the partition policy, not the model.

Rules (from the issue, executable form):
* boundary intersection is derived from the recorded evidence span and
  the declared partition intervals, never taken as a caller boolean;
* inputs are classified into quality strata (clean / noisy /
  adversarial / low_context). Each stratum carries an acceptance
  policy (full automation, reduced confidence, human review, refusal)
  and a failure-rate threshold read on production samples only. A
  stratum below its production-sample minimum is UNMEASURED, never a
  vacuous pass: an unexamined input class cannot be auto-accepted;
* a breached stratum tightens automatically to at least human review.
  Tightening is held while the configuration is unchanged, even if a
  later window passes; only a new configuration (the remediated one)
  that measures at or under threshold restores the base policy;
* every reported metric is tagged leading or lagging. Structural
  rates (headline, boundary, interior, per-stratum) and mean
  confidence are leading; downstream rejection is lagging. A leading
  regression against a baseline fires INVESTIGATE, a distinct gate
  outcome from FAIL, so the investigation window opens before
  user-visible failures arrive;
* drift is classified by a typed taxonomy (coverage, faithfulness,
  localization, consumer), each finding carrying signal, cause, and
  action. Consumer drift requires rejection movement with no model
  change; the same movement with a model change is not consumer drift.

Honesty boundary (stated plainly, not hidden): this is a protocol
over recorded claims. The module makes no network call, samples no
production traffic, and cannot verify that a claim labelled
production really came from production, that stratum membership was
assigned before the outcome was known, or that evidence spans are
faithful; provenance rests on the operator, the same limit as every
replay surface in this repo. Partitions are one-dimensional intervals
over a recorded position axis; a two-dimensional tile grid must be
projected onto that axis by the caller, and the projection choice is
part of the recorded configuration. Overlapping partitions cannot
be represented: partitions tile contiguously, so an overlapping
chunker must be projected and that projection changes what counts
as boundary-crossing. Thresholds travel in the same recorded case
as the claims; they are operator-declared, not pinned separately,
and sampling_cadence is recorded, not enforced against wall time.
Tightening state must be carried by the operator: every report
emits next_prior_tightening for the next window, and restoration
requires a new config_id, a changed partition geometry (the
derived config fingerprint covers kind and intervals only, so
renaming partitions, changing cadence, or loosening thresholds
cannot restore), thresholds no looser than the prior state, and a
measured window at or under threshold; a prior state without a
config fingerprint is held fail-closed. Omitting the prior state
entirely is only detectable by the operator's own process. Evidence level for the mechanism:
adaptation, from a document-processing source to agent/eval pipelines.
"""

from __future__ import annotations

import hashlib
import json
import math
from dataclasses import dataclass
from enum import Enum
from typing import Literal, TypeVar

GateOutcome = Literal["pass", "fail", "investigate", "unmeasured"]


class PartitionBoundaryError(ValueError):
    """Raised when a partition-boundary input cannot be measured."""


class PartitionKind(str, Enum):
    """How the input was partitioned."""

    PAGE = "page"
    CHUNK = "chunk"
    TILE = "tile"
    FRAME = "frame"
    SHARD = "shard"


class QualityStratum(str, Enum):
    """One input quality stratum with its own acceptance policy."""

    CLEAN = "clean"
    NOISY = "noisy"
    ADVERSARIAL = "adversarial"
    LOW_CONTEXT = "low_context"


STRATA: tuple[QualityStratum, ...] = (
    QualityStratum.CLEAN,
    QualityStratum.NOISY,
    QualityStratum.ADVERSARIAL,
    QualityStratum.LOW_CONTEXT,
)


class SampleSource(str, Enum):
    """Where a recorded claim was sampled from."""

    PRODUCTION = "production"
    SYNTHETIC = "synthetic"
    CURATED = "curated"


class SamplingCadence(str, Enum):
    """Declared cadence at which production samples are drawn."""

    HOURLY = "hourly"
    DAILY = "daily"
    WEEKLY = "weekly"


class AcceptancePolicy(str, Enum):
    """Per-stratum acceptance, ordered loosest to tightest."""

    FULL_AUTOMATION = "full_automation"
    REDUCED_CONFIDENCE = "reduced_confidence"
    HUMAN_REVIEW = "human_review"
    REFUSAL = "refusal"

    @property
    def rank(self) -> int:
        return _POLICY_RANK[self]


_POLICY_RANK: dict[AcceptancePolicy, int] = {
    AcceptancePolicy.FULL_AUTOMATION: 0,
    AcceptancePolicy.REDUCED_CONFIDENCE: 1,
    AcceptancePolicy.HUMAN_REVIEW: 2,
    AcceptancePolicy.REFUSAL: 3,
}


def _tighter(left: AcceptancePolicy, right: AcceptancePolicy) -> AcceptancePolicy:
    return left if left.rank >= right.rank else right


class SignalTiming(str, Enum):
    """Whether a metric moves before or after user-visible failure."""

    LEADING = "leading"
    LAGGING = "lagging"


class DriftKind(str, Enum):
    """The drift taxonomy: one kind per signal, cause, action triple."""

    COVERAGE = "coverage"
    FAITHFULNESS = "faithfulness"
    LOCALIZATION = "localization"
    CONSUMER = "consumer"


def _require_identity(name: str, value: object) -> str:
    if not isinstance(value, str) or not value.strip():
        raise PartitionBoundaryError(f"{name} must be a non-empty string")
    return value


def _require_int(name: str, value: object) -> int:
    if isinstance(value, bool) or not isinstance(value, int):
        raise PartitionBoundaryError(f"{name} must be an int")
    return value


def _require_rate(name: str, value: object, *, allow_one: bool = False) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise PartitionBoundaryError(f"{name} must be a number")
    result = float(value)
    if not math.isfinite(result):
        raise PartitionBoundaryError(f"{name} must be finite")
    upper_ok = result <= 1.0 if allow_one else result < 1.0
    if result < 0.0 or not upper_ok:
        bound = "[0, 1]" if allow_one else "[0, 1)"
        raise PartitionBoundaryError(f"{name} must be in {bound}")
    return result


def _require_delta(name: str, value: object) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise PartitionBoundaryError(f"{name} must be a number")
    result = float(value)
    if not math.isfinite(result) or not -1.0 <= result <= 1.0:
        raise PartitionBoundaryError(f"{name} must be a finite delta in [-1, 1]")
    return result


def _require_bool(name: str, value: object) -> bool:
    if not isinstance(value, bool):
        raise PartitionBoundaryError(f"{name} must be a bool")
    return value


@dataclass(frozen=True)
class Partition:
    """One interval of the partitioned input, [start, end)."""

    partition_id: str
    start: int
    end: int

    def __post_init__(self) -> None:
        _require_identity("partition_id", self.partition_id)
        _require_int("start", self.start)
        _require_int("end", self.end)
        if self.start < 0 or self.end <= self.start:
            raise PartitionBoundaryError("partition needs 0 <= start < end")


@dataclass(frozen=True)
class ClaimRecord:
    """One recorded claim with its supporting evidence span."""

    claim_id: str
    stratum: QualityStratum
    source: SampleSource
    evidence_start: int
    evidence_end: int
    passed: bool
    confidence: float
    downstream_rejected: bool | None = None

    def __post_init__(self) -> None:
        _require_identity("claim_id", self.claim_id)
        if not isinstance(self.stratum, QualityStratum):
            raise PartitionBoundaryError("stratum must be a QualityStratum")
        if not isinstance(self.source, SampleSource):
            raise PartitionBoundaryError("source must be a SampleSource")
        _require_int("evidence_start", self.evidence_start)
        _require_int("evidence_end", self.evidence_end)
        if self.evidence_start < 0 or self.evidence_end <= self.evidence_start:
            raise PartitionBoundaryError("evidence span needs 0 <= start < end")
        _require_bool("passed", self.passed)
        _require_rate("confidence", self.confidence, allow_one=True)
        if self.downstream_rejected is not None:
            _require_bool("downstream_rejected", self.downstream_rejected)


@dataclass(frozen=True)
class StratumPolicy:
    """Acceptance policy and threshold for one quality stratum."""

    stratum: QualityStratum
    base_policy: AcceptancePolicy
    max_failure_rate: float
    min_production_samples: int = 5

    def __post_init__(self) -> None:
        if not isinstance(self.stratum, QualityStratum):
            raise PartitionBoundaryError("stratum must be a QualityStratum")
        if not isinstance(self.base_policy, AcceptancePolicy):
            raise PartitionBoundaryError("base_policy must be an AcceptancePolicy")
        _require_rate("max_failure_rate", self.max_failure_rate)
        _require_int("min_production_samples", self.min_production_samples)
        if self.min_production_samples < 1:
            raise PartitionBoundaryError("min_production_samples must be >= 1")


@dataclass(frozen=True)
class PartitionGatePolicy:
    """Gate thresholds. Degenerate values are refused outright."""

    max_headline_failure_rate: float = 0.2
    max_boundary_failure_rate: float = 0.2
    max_downstream_rejection_rate: float = 0.2
    leading_delta: float = 0.05
    drift_epsilon: float = 0.02
    min_boundary_production_samples: int = 5

    def __post_init__(self) -> None:
        _require_rate("max_headline_failure_rate", self.max_headline_failure_rate)
        _require_rate("max_boundary_failure_rate", self.max_boundary_failure_rate)
        _require_rate(
            "max_downstream_rejection_rate", self.max_downstream_rejection_rate
        )
        delta = _require_rate("leading_delta", self.leading_delta, allow_one=True)
        if delta == 0.0:
            raise PartitionBoundaryError("leading_delta must be > 0")
        epsilon = _require_rate("drift_epsilon", self.drift_epsilon, allow_one=True)
        if epsilon == 0.0:
            raise PartitionBoundaryError("drift_epsilon must be > 0")
        _require_int(
            "min_boundary_production_samples",
            self.min_boundary_production_samples,
        )
        if self.min_boundary_production_samples < 1:
            raise PartitionBoundaryError(
                "min_boundary_production_samples must be >= 1"
            )


@dataclass(frozen=True)
class DriftSignals:
    """Recorded drift deltas against the previous window."""

    coverage_overlap_delta: float
    cross_source_disagreement_delta: float
    wrong_region_delta: float
    consumer_rejection_delta: float
    model_changed: bool
    consumer_policy_changed: bool

    def __post_init__(self) -> None:
        _require_delta("coverage_overlap_delta", self.coverage_overlap_delta)
        _require_delta(
            "cross_source_disagreement_delta", self.cross_source_disagreement_delta
        )
        _require_delta("wrong_region_delta", self.wrong_region_delta)
        _require_delta("consumer_rejection_delta", self.consumer_rejection_delta)
        _require_bool("model_changed", self.model_changed)
        _require_bool("consumer_policy_changed", self.consumer_policy_changed)


@dataclass(frozen=True)
class DriftFinding:
    """One classified drift: signal, probable cause, prescribed action."""

    kind: DriftKind
    signal: str
    cause: str
    action: str

    def to_dict(self) -> dict[str, str]:
        return {
            "kind": self.kind.value,
            "signal": self.signal,
            "cause": self.cause,
            "action": self.action,
        }


def classify_drift(
    signals: DriftSignals, *, epsilon: float = 0.02
) -> tuple[DriftFinding, ...]:
    """Classify recorded deltas into the drift taxonomy.

    A delta at or under epsilon is noise, not drift. Consumer drift
    requires rejection movement with no model change: the same
    movement after a model change is attributed to the model, and a
    recorded consumer-policy change is named as a configuration event.
    """
    if not isinstance(signals, DriftSignals):
        raise PartitionBoundaryError("signals must be DriftSignals")
    eps = _require_rate("epsilon", epsilon, allow_one=True)
    if eps == 0.0:
        raise PartitionBoundaryError("epsilon must be > 0")
    findings: list[DriftFinding] = []
    if signals.coverage_overlap_delta < -eps:
        findings.append(
            DriftFinding(
                DriftKind.COVERAGE,
                "expected-region overlap fell",
                "new layout or prompt mismatch",
                "refresh slice data or the prompt directive",
            )
        )
    if signals.cross_source_disagreement_delta > eps:
        findings.append(
            DriftFinding(
                DriftKind.FAITHFULNESS,
                "cross-source disagreement rose",
                "detector or version change",
                "recalibrate against the recorded cross-check",
            )
        )
    if signals.wrong_region_delta > eps:
        findings.append(
            DriftFinding(
                DriftKind.LOCALIZATION,
                "valid structure landed on the wrong region",
                "partition or template change",
                "update layout checks and the partition policy",
            )
        )
    if abs(signals.consumer_rejection_delta) > eps and not signals.model_changed:
        cause = (
            "downstream acceptance rule changed (recorded policy change)"
            if signals.consumer_policy_changed
            else "downstream acceptance rule changed with no model change"
        )
        findings.append(
            DriftFinding(
                DriftKind.CONSUMER,
                "consumer rejection moved with no model change",
                cause,
                "version the consumer policy as a configuration event",
            )
        )
    return tuple(findings)


@dataclass(frozen=True)
class PriorTightening:
    """Effective policies carried from the previous window."""

    config_id: str
    effective: tuple[tuple[QualityStratum, AcceptancePolicy], ...]
    config_fingerprint: str | None = None
    stratum_thresholds: tuple[tuple[QualityStratum, float], ...] = ()
    max_boundary_failure_rate: float | None = None

    def __post_init__(self) -> None:
        _require_identity("config_id", self.config_id)
        if self.config_fingerprint is not None:
            _require_identity("config_fingerprint", self.config_fingerprint)
        if not isinstance(self.stratum_thresholds, tuple):
            raise PartitionBoundaryError("stratum_thresholds must be a tuple")
        seen_thresholds: set[QualityStratum] = set()
        for pair in self.stratum_thresholds:
            if not isinstance(pair, tuple) or len(pair) != 2:
                raise PartitionBoundaryError(
                    "stratum_thresholds entries must be pairs"
                )
            stratum, threshold = pair
            if not isinstance(stratum, QualityStratum):
                raise PartitionBoundaryError(
                    "stratum_thresholds stratum must be a QualityStratum"
                )
            _require_rate("stratum threshold", threshold)
            if stratum in seen_thresholds:
                raise PartitionBoundaryError(
                    f"duplicate threshold stratum {stratum.value}"
                )
            seen_thresholds.add(stratum)
        if self.max_boundary_failure_rate is not None:
            _require_rate(
                "max_boundary_failure_rate", self.max_boundary_failure_rate
            )

    def threshold_for(self, stratum: QualityStratum) -> float | None:
        for recorded_stratum, threshold in self.stratum_thresholds:
            if recorded_stratum is stratum:
                return threshold
        return None
        if not isinstance(self.effective, tuple):
            raise PartitionBoundaryError("effective must be a tuple of pairs")
        seen: set[QualityStratum] = set()
        for pair in self.effective:
            if not isinstance(pair, tuple) or len(pair) != 2:
                raise PartitionBoundaryError("effective entries must be pairs")
            stratum, policy = pair
            if not isinstance(stratum, QualityStratum):
                raise PartitionBoundaryError("effective stratum must be a QualityStratum")
            if not isinstance(policy, AcceptancePolicy):
                raise PartitionBoundaryError("effective policy must be an AcceptancePolicy")
            if stratum in seen:
                raise PartitionBoundaryError(f"duplicate prior stratum {stratum.value}")
            seen.add(stratum)

    def policy_for(self, stratum: QualityStratum) -> AcceptancePolicy | None:
        for recorded_stratum, policy in self.effective:
            if recorded_stratum is stratum:
                return policy
        return None


@dataclass(frozen=True)
class PartitionBoundaryCase:
    """One recorded window: partitions, claims, policies, identity."""

    pipeline: str
    config_id: str
    partition_kind: PartitionKind
    partitions: tuple[Partition, ...]
    claims: tuple[ClaimRecord, ...]
    stratum_policies: tuple[StratumPolicy, ...]
    sampling_cadence: SamplingCadence = SamplingCadence.DAILY
    gate_policy: PartitionGatePolicy = PartitionGatePolicy()
    drift_signals: DriftSignals | None = None
    prior_tightening: PriorTightening | None = None

    def __post_init__(self) -> None:
        _require_identity("pipeline", self.pipeline)
        _require_identity("config_id", self.config_id)
        if not isinstance(self.partition_kind, PartitionKind):
            raise PartitionBoundaryError("partition_kind must be a PartitionKind")
        if not isinstance(self.partitions, tuple) or not all(
            isinstance(p, Partition) for p in self.partitions
        ):
            raise PartitionBoundaryError("partitions must be a tuple of Partition")
        if len(self.partitions) < 2:
            raise PartitionBoundaryError(
                "at least two partitions are required: one partition has no boundary"
            )
        ids = [p.partition_id for p in self.partitions]
        if len(set(ids)) != len(ids):
            raise PartitionBoundaryError("duplicate partition_id")
        ordered = sorted(self.partitions, key=lambda p: p.start)
        if tuple(ordered) != self.partitions:
            raise PartitionBoundaryError("partitions must be ordered by start")
        for left, right in zip(self.partitions, self.partitions[1:], strict=False):
            if right.start != left.end:
                raise PartitionBoundaryError(
                    "partitions must tile contiguously: gap or overlap at "
                    f"{left.partition_id}/{right.partition_id}"
                )
        if not isinstance(self.claims, tuple) or not all(
            isinstance(c, ClaimRecord) for c in self.claims
        ):
            raise PartitionBoundaryError("claims must be a tuple of ClaimRecord")
        if not self.claims:
            raise PartitionBoundaryError("at least one claim is required")
        claim_ids = [c.claim_id for c in self.claims]
        if len(set(claim_ids)) != len(claim_ids):
            raise PartitionBoundaryError("duplicate claim_id")
        low = self.partitions[0].start
        high = self.partitions[-1].end
        for claim in self.claims:
            if claim.evidence_start < low or claim.evidence_end > high:
                raise PartitionBoundaryError(
                    f"claim {claim.claim_id} evidence span lies outside the "
                    "partitioned range"
                )
        if not isinstance(self.stratum_policies, tuple) or not all(
            isinstance(s, StratumPolicy) for s in self.stratum_policies
        ):
            raise PartitionBoundaryError(
                "stratum_policies must be a tuple of StratumPolicy"
            )
        covered = [s.stratum for s in self.stratum_policies]
        if sorted(covered, key=lambda s: s.value) != sorted(
            STRATA, key=lambda s: s.value
        ):
            raise PartitionBoundaryError(
                "stratum_policies must cover each stratum exactly once: "
                + ", ".join(s.value for s in STRATA)
            )
        if not isinstance(self.sampling_cadence, SamplingCadence):
            raise PartitionBoundaryError(
                "sampling_cadence must be a SamplingCadence"
            )
        if not isinstance(self.gate_policy, PartitionGatePolicy):
            raise PartitionBoundaryError("gate_policy must be a PartitionGatePolicy")
        if self.drift_signals is not None and not isinstance(
            self.drift_signals, DriftSignals
        ):
            raise PartitionBoundaryError("drift_signals must be DriftSignals or None")
        if self.prior_tightening is not None and not isinstance(
            self.prior_tightening, PriorTightening
        ):
            raise PartitionBoundaryError(
                "prior_tightening must be PriorTightening or None"
            )


def config_fingerprint(case: PartitionBoundaryCase) -> str:
    """Derived identity of the partition geometry under measurement.

    Covers partition kind and intervals only. Partition ids, sampling
    cadence, and thresholds are excluded on purpose: renaming a
    partition, changing cadence, or retuning a threshold is not a
    remediated configuration and must not restore a tightened
    stratum. Only a geometry change can.
    """
    canonical = json.dumps(
        {
            "partition_kind": case.partition_kind.value,
            "partitions": [[p.start, p.end] for p in case.partitions],
        },
        sort_keys=True,
        separators=(",", ":"),
    )
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()


def intersects_boundary(claim: ClaimRecord, partitions: tuple[Partition, ...]) -> bool:
    """True when the evidence span strictly crosses a partition boundary.

    A span that ends exactly at a boundary does not intersect it: the
    evidence lies wholly inside one partition.
    """
    return any(
        claim.evidence_start < partition.end < claim.evidence_end
        for partition in partitions[:-1]
    )


@dataclass(frozen=True)
class MetricSignal:
    """One reported metric, tagged leading or lagging, never untagged."""

    name: str
    timing: SignalTiming
    value: float | None
    numerator: int
    denominator: int
    higher_is_worse: bool = True

    def to_dict(self) -> dict[str, object]:
        return {
            "name": self.name,
            "timing": self.timing.value,
            "value": self.value,
            "numerator": self.numerator,
            "denominator": self.denominator,
            "higher_is_worse": self.higher_is_worse,
        }


@dataclass(frozen=True)
class StratumReport:
    """Per-stratum production measurement and effective policy."""

    stratum: QualityStratum
    n: int
    production_n: int
    production_failures: int
    failure_rate: float | None
    boundary_production_n: int
    boundary_production_failures: int
    boundary_failure_rate: float | None
    base_policy: AcceptancePolicy
    effective_policy: AcceptancePolicy
    measured: bool
    breached: bool
    held_by_prior: bool

    def to_dict(self) -> dict[str, object]:
        return {
            "stratum": self.stratum.value,
            "n": self.n,
            "production_n": self.production_n,
            "production_failures": self.production_failures,
            "failure_rate": self.failure_rate,
            "boundary_production_n": self.boundary_production_n,
            "boundary_production_failures": self.boundary_production_failures,
            "boundary_failure_rate": self.boundary_failure_rate,
            "base_policy": self.base_policy.value,
            "effective_policy": self.effective_policy.value,
            "measured": self.measured,
            "breached": self.breached,
            "held_by_prior": self.held_by_prior,
        }


def _rate(numerator: int, denominator: int) -> float | None:
    if denominator == 0:
        return None
    return numerator / denominator


@dataclass(frozen=True)
class PartitionBoundaryReport:
    """Measured window: headline, boundary axis, strata, drift, tags."""

    case: PartitionBoundaryCase
    headline_failure_rate: float | None
    headline_production_failure_rate: float | None
    boundary_failure_rate: float | None
    boundary_production_failure_rate: float | None
    interior_failure_rate: float | None
    downstream_rejection_rate: float | None
    mean_confidence: float
    boundary_n: int
    boundary_failures: int
    boundary_production_n: int
    boundary_production_failures: int
    metrics: tuple[MetricSignal, ...]
    strata: tuple[StratumReport, ...]
    drift_findings: tuple[DriftFinding, ...]
    fingerprint: str

    def stratum(self, stratum: QualityStratum) -> StratumReport:
        for report in self.strata:
            if report.stratum is stratum:
                return report
        raise PartitionBoundaryError(f"no stratum report for {stratum.value}")

    def summary(self) -> str:
        def fmt(value: float | None) -> str:
            return "UNMEASURED" if value is None else f"{value:.3f}"

        return (
            f"{self.case.pipeline} ({self.case.config_id}, "
            f"{self.case.partition_kind.value}): "
            f"headline_failure={fmt(self.headline_failure_rate)} "
            f"partition_boundary_failure_rate={fmt(self.boundary_failure_rate)} "
            f"(production {fmt(self.boundary_production_failure_rate)}, "
            f"n={self.boundary_n}) "
            f"interior_failure={fmt(self.interior_failure_rate)} "
            f"downstream_rejection={fmt(self.downstream_rejection_rate)}"
        )

    def to_dict(self) -> dict[str, object]:
        return {
            "pipeline": self.case.pipeline,
            "config_id": self.case.config_id,
            "partition_kind": self.case.partition_kind.value,
            "sampling_cadence": self.case.sampling_cadence.value,
            "claims": len(self.case.claims),
            "boundary_n": self.boundary_n,
            "boundary_failures": self.boundary_failures,
            "boundary_production_n": self.boundary_production_n,
            "boundary_production_failures": self.boundary_production_failures,
            "metrics": [metric.to_dict() for metric in self.metrics],
            "strata": [stratum.to_dict() for stratum in self.strata],
            "drift_findings": [finding.to_dict() for finding in self.drift_findings],
            "next_prior_tightening": {
                "config_id": self.case.config_id,
                "config_fingerprint": config_fingerprint(self.case),
                "effective": {
                    s.stratum.value: s.effective_policy.value
                    for s in self.strata
                },
                "stratum_thresholds": {
                    sp.stratum.value: sp.max_failure_rate
                    for sp in self.case.stratum_policies
                },
                "max_boundary_failure_rate": (
                    self.case.gate_policy.max_boundary_failure_rate
                ),
            },
            "fingerprint": self.fingerprint,
            "scope": (
                "recorded claims only; production provenance, stratum "
                "assignment timing, and evidence spans rest on the operator"
            ),
        }


def _fingerprint(case: PartitionBoundaryCase, payload: dict[str, object]) -> str:
    canonical = json.dumps(
        {
            "pipeline": case.pipeline,
            "config_id": case.config_id,
            "partition_kind": case.partition_kind.value,
            "sampling_cadence": case.sampling_cadence.value,
            "config_fingerprint": config_fingerprint(case),
            "partitions": [
                [p.partition_id, p.start, p.end] for p in case.partitions
            ],
            "claims": [
                [
                    c.claim_id,
                    c.stratum.value,
                    c.source.value,
                    c.evidence_start,
                    c.evidence_end,
                    c.passed,
                    c.confidence,
                    c.downstream_rejected,
                ]
                for c in case.claims
            ],
            "derived": payload,
        },
        sort_keys=True,
        separators=(",", ":"),
    )
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()


def analyze_partition_boundary(
    case: PartitionBoundaryCase,
) -> PartitionBoundaryReport:
    """Measure one recorded window. Rates with no denominator are None."""
    if not isinstance(case, PartitionBoundaryCase):
        raise PartitionBoundaryError("case must be a PartitionBoundaryCase")
    claims = case.claims
    boundary = tuple(c for c in claims if intersects_boundary(c, case.partitions))
    boundary_ids = {c.claim_id for c in boundary}
    interior = tuple(c for c in claims if c.claim_id not in boundary_ids)
    boundary_production = tuple(
        c for c in boundary if c.source is SampleSource.PRODUCTION
    )
    failures = sum(1 for c in claims if not c.passed)
    boundary_failures = sum(1 for c in boundary if not c.passed)
    boundary_production_failures = sum(
        1 for c in boundary_production if not c.passed
    )
    interior_failures = sum(1 for c in interior if not c.passed)
    production_claims = tuple(
        c for c in claims if c.source is SampleSource.PRODUCTION
    )
    headline_production_failures = sum(
        1 for c in production_claims if not c.passed
    )
    downstream = tuple(c for c in claims if c.downstream_rejected is not None)
    rejections = sum(1 for c in downstream if c.downstream_rejected)
    mean_confidence = sum(c.confidence for c in claims) / len(claims)

    policies = {s.stratum: s for s in case.stratum_policies}
    strata: list[StratumReport] = []
    for stratum in STRATA:
        policy = policies[stratum]
        in_stratum = tuple(c for c in claims if c.stratum is stratum)
        production = tuple(
            c for c in in_stratum if c.source is SampleSource.PRODUCTION
        )
        production_failures = sum(1 for c in production if not c.passed)
        failure_rate = _rate(production_failures, len(production))
        measured = len(production) >= policy.min_production_samples
        breached = (
            measured
            and failure_rate is not None
            and failure_rate > policy.max_failure_rate
        )
        stratum_boundary = tuple(
            c for c in production if intersects_boundary(c, case.partitions)
        )
        stratum_boundary_failures = sum(1 for c in stratum_boundary if not c.passed)
        effective = policy.base_policy
        held = False
        if not measured:
            # An unexamined stratum is never auto-accepted.
            effective = _tighter(effective, AcceptancePolicy.HUMAN_REVIEW)
        if breached:
            effective = _tighter(effective, AcceptancePolicy.HUMAN_REVIEW)
        elif case.prior_tightening is not None:
            prior = case.prior_tightening.policy_for(stratum)
            prior_state = case.prior_tightening
            prior_threshold = prior_state.threshold_for(stratum)
            loosened = (
                prior_threshold is not None
                and policy.max_failure_rate > prior_threshold
            ) or (
                prior_state.max_boundary_failure_rate is not None
                and case.gate_policy.max_boundary_failure_rate
                > prior_state.max_boundary_failure_rate
            )
            same_config = (
                prior_state.config_id == case.config_id
                or prior_state.config_fingerprint is None
                or prior_state.config_fingerprint == config_fingerprint(case)
                or loosened
            )
            if (
                prior is not None
                and prior.rank > policy.base_policy.rank
                and same_config
            ):
                # Same configuration: a passing window does not restore.
                # A new configuration at or under threshold restores base.
                effective = _tighter(effective, prior)
                held = True
        strata.append(
            StratumReport(
                stratum=stratum,
                n=len(in_stratum),
                production_n=len(production),
                production_failures=production_failures,
                failure_rate=failure_rate,
                boundary_production_n=len(stratum_boundary),
                boundary_production_failures=stratum_boundary_failures,
                boundary_failure_rate=_rate(
                    stratum_boundary_failures, len(stratum_boundary)
                ),
                base_policy=policy.base_policy,
                effective_policy=effective,
                measured=measured,
                breached=breached,
                held_by_prior=held,
            )
        )

    metrics: list[MetricSignal] = [
        MetricSignal(
            "headline_failure_rate",
            SignalTiming.LEADING,
            _rate(failures, len(claims)),
            failures,
            len(claims),
        ),
        MetricSignal(
            "headline_failure_rate_production",
            SignalTiming.LEADING,
            _rate(headline_production_failures, len(production_claims)),
            headline_production_failures,
            len(production_claims),
        ),
        MetricSignal(
            "partition_boundary_failure_rate",
            SignalTiming.LEADING,
            _rate(boundary_failures, len(boundary)),
            boundary_failures,
            len(boundary),
        ),
        MetricSignal(
            "partition_boundary_failure_rate_production",
            SignalTiming.LEADING,
            _rate(boundary_production_failures, len(boundary_production)),
            boundary_production_failures,
            len(boundary_production),
        ),
        MetricSignal(
            "interior_failure_rate",
            SignalTiming.LEADING,
            _rate(interior_failures, len(interior)),
            interior_failures,
            len(interior),
        ),
        MetricSignal(
            "mean_confidence",
            SignalTiming.LEADING,
            mean_confidence,
            len(claims),
            len(claims),
            higher_is_worse=False,
        ),
        MetricSignal(
            "downstream_rejection_rate",
            SignalTiming.LAGGING,
            _rate(rejections, len(downstream)),
            rejections,
            len(downstream),
        ),
    ]
    for stratum_report in strata:
        metrics.append(
            MetricSignal(
                f"stratum_failure_rate:{stratum_report.stratum.value}",
                SignalTiming.LEADING,
                stratum_report.failure_rate,
                stratum_report.production_failures,
                stratum_report.production_n,
            )
        )
        metrics.append(
            MetricSignal(
                f"stratum_boundary_failure_rate:{stratum_report.stratum.value}",
                SignalTiming.LEADING,
                stratum_report.boundary_failure_rate,
                stratum_report.boundary_production_failures,
                stratum_report.boundary_production_n,
            )
        )

    drift_findings = (
        classify_drift(
            case.drift_signals, epsilon=case.gate_policy.drift_epsilon
        )
        if case.drift_signals is not None
        else ()
    )
    derived: dict[str, object] = {
        "metrics": [m.to_dict() for m in metrics],
        "strata": [s.to_dict() for s in strata],
        "drift": [d.to_dict() for d in drift_findings],
    }
    return PartitionBoundaryReport(
        case=case,
        headline_failure_rate=_rate(failures, len(claims)),
        headline_production_failure_rate=_rate(
            headline_production_failures, len(production_claims)
        ),
        boundary_failure_rate=_rate(boundary_failures, len(boundary)),
        boundary_production_failure_rate=_rate(
            boundary_production_failures, len(boundary_production)
        ),
        interior_failure_rate=_rate(interior_failures, len(interior)),
        downstream_rejection_rate=_rate(rejections, len(downstream)),
        mean_confidence=mean_confidence,
        boundary_n=len(boundary),
        boundary_failures=boundary_failures,
        boundary_production_n=len(boundary_production),
        boundary_production_failures=boundary_production_failures,
        metrics=tuple(metrics),
        strata=tuple(strata),
        drift_findings=drift_findings,
        fingerprint=_fingerprint(case, derived),
    )


@dataclass(frozen=True)
class PartitionGateVerdict:
    """Gate outcome: pass, fail, investigate, or unmeasured."""

    outcome: GateOutcome
    reasons: tuple[str, ...]
    investigate_reasons: tuple[str, ...]
    tightened: tuple[QualityStratum, ...]

    @property
    def passed(self) -> bool:
        return self.outcome == "pass"

    def to_dict(self) -> dict[str, object]:
        return {
            "outcome": self.outcome,
            "reasons": list(self.reasons),
            "investigate_reasons": list(self.investigate_reasons),
            "tightened": [s.value for s in self.tightened],
        }


def check_partition_boundary_gate(
    report: PartitionBoundaryReport,
    *,
    baseline: PartitionBoundaryReport | None = None,
) -> PartitionGateVerdict:
    """Rule on a measured window, optionally against a baseline window.

    FAIL: a threshold breached (headline, boundary, production
    boundary, downstream rejection, or a stratum, which also tightens
    that stratum to human review). UNMEASURED: no boundary claims, no
    production boundary claims, or a stratum below its production
    minimum. INVESTIGATE: thresholds hold but a leading signal
    regressed against the baseline past leading_delta, or drift was
    classified; the investigation window opens before lagging
    failures arrive. Precedence: fail, then unmeasured, then
    investigate, then pass.
    """
    if not isinstance(report, PartitionBoundaryReport):
        raise PartitionBoundaryError("report must be a PartitionBoundaryReport")
    policy = report.case.gate_policy
    fail_reasons: list[str] = []
    unmeasured_reasons: list[str] = []
    investigate_reasons: list[str] = []

    def _check_rate(
        name: str, value: float | None, maximum: float, *, unmeasured: bool
    ) -> None:
        if value is None:
            if unmeasured:
                unmeasured_reasons.append(f"{name} is UNMEASURED (no denominator)")
            return
        if value > maximum:
            fail_reasons.append(
                f"{name} {value:.3f} exceeds max {maximum:.3f}"
            )

    _check_rate(
        "headline_failure_rate",
        report.headline_failure_rate,
        policy.max_headline_failure_rate,
        unmeasured=True,
    )
    _check_rate(
        "headline_failure_rate_production",
        report.headline_production_failure_rate,
        policy.max_headline_failure_rate,
        unmeasured=True,
    )
    _check_rate(
        "partition_boundary_failure_rate",
        report.boundary_failure_rate,
        policy.max_boundary_failure_rate,
        unmeasured=True,
    )
    _check_rate(
        "partition_boundary_failure_rate_production",
        report.boundary_production_failure_rate,
        policy.max_boundary_failure_rate,
        unmeasured=True,
    )
    _check_rate(
        "downstream_rejection_rate",
        report.downstream_rejection_rate,
        policy.max_downstream_rejection_rate,
        unmeasured=False,
    )
    if report.downstream_rejection_rate is None:
        investigate_reasons.append(
            "downstream_rejection_rate (lagging) is UNMEASURED: no "
            "downstream labels recorded"
        )
    if report.boundary_production_n < policy.min_boundary_production_samples:
        unmeasured_reasons.append(
            "partition boundary axis is UNMEASURED: "
            f"{report.boundary_production_n} production boundary claims "
            f"below the policy minimum "
            f"{policy.min_boundary_production_samples}"
        )
    tightened: list[QualityStratum] = []
    for stratum_report in report.strata:
        if not stratum_report.measured:
            tightened.append(stratum_report.stratum)
            unmeasured_reasons.append(
                f"stratum {stratum_report.stratum.value} is UNMEASURED: "
                f"{stratum_report.production_n} production samples below "
                "the policy minimum"
            )
        if stratum_report.breached:
            tightened.append(stratum_report.stratum)
            fail_reasons.append(
                f"stratum {stratum_report.stratum.value} failure rate "
                f"{stratum_report.failure_rate} breached its threshold; "
                f"policy tightened to {stratum_report.effective_policy.value}"
            )
        if (
            stratum_report.boundary_production_n >= 2
            and stratum_report.boundary_failure_rate is not None
            and stratum_report.boundary_failure_rate
            > policy.max_boundary_failure_rate
        ):
            fail_reasons.append(
                f"stratum {stratum_report.stratum.value} boundary failure "
                f"rate {stratum_report.boundary_failure_rate:.3f} exceeds "
                f"max {policy.max_boundary_failure_rate:.3f} on "
                f"{stratum_report.boundary_production_n} production "
                "boundary claims"
            )
        if stratum_report.held_by_prior:
            tightened.append(stratum_report.stratum)
            investigate_reasons.append(
                f"stratum {stratum_report.stratum.value} tightening held: "
                "same configuration cannot restore itself"
            )
    if report.case.drift_signals is None:
        investigate_reasons.append(
            "drift signals are UNMEASURED: no recorded deltas, so the "
            "drift taxonomy was not exercised"
        )
    for finding in report.drift_findings:
        investigate_reasons.append(
            f"{finding.kind.value} drift: {finding.signal}; "
            f"cause: {finding.cause}; action: {finding.action}"
        )

    if baseline is not None:
        if not isinstance(baseline, PartitionBoundaryReport):
            raise PartitionBoundaryError("baseline must be a PartitionBoundaryReport")
        if baseline.case.pipeline != report.case.pipeline:
            raise PartitionBoundaryError(
                "baseline pipeline differs: leading deltas across pipelines "
                "are not a regression signal"
            )
        if baseline.case.partition_kind is not report.case.partition_kind:
            raise PartitionBoundaryError(
                "baseline partition_kind differs: boundary rates are not comparable"
            )
        delta = min(policy.leading_delta, baseline.case.gate_policy.leading_delta)
        baseline_metrics = {m.name: m for m in baseline.metrics}
        for metric in report.metrics:
            if metric.timing is not SignalTiming.LEADING:
                continue
            before_metric = baseline_metrics.get(metric.name)
            if before_metric is None:
                investigate_reasons.append(
                    f"leading signal {metric.name} has no baseline "
                    "counterpart: investigate"
                )
                continue
            before, after = before_metric.value, metric.value
            if before is None or after is None:
                continue
            regressed = (
                after - before > delta
                if metric.higher_is_worse
                else before - after > delta
            )
            if regressed:
                investigate_reasons.append(
                    f"leading signal {metric.name} regressed "
                    f"{before:.3f} -> {after:.3f} (delta {delta:.3f}): "
                    "investigate before lagging failures arrive"
                )

    if fail_reasons:
        outcome: GateOutcome = "fail"
    elif unmeasured_reasons:
        outcome = "unmeasured"
    elif investigate_reasons:
        outcome = "investigate"
    else:
        outcome = "pass"
    return PartitionGateVerdict(
        outcome=outcome,
        reasons=tuple(fail_reasons + unmeasured_reasons),
        investigate_reasons=tuple(investigate_reasons),
        tightened=tuple(tightened),
    )


def verify_partition_boundary_report(report: PartitionBoundaryReport) -> bool:
    """Recompute the window from its recorded case; tampering fails."""
    if not isinstance(report, PartitionBoundaryReport):
        raise PartitionBoundaryError("report must be a PartitionBoundaryReport")
    recomputed = analyze_partition_boundary(report.case)
    return recomputed == report


def _exact_keys(
    name: str, payload: dict[str, object], required: set[str], optional: set[str]
) -> None:
    keys = set(payload)
    if not required <= keys or not keys <= required | optional:
        raise PartitionBoundaryError(
            f"{name} keys must be {sorted(required)} plus optional "
            f"{sorted(optional)}, got {sorted(keys)}"
        )


def _as_dict(name: str, value: object) -> dict[str, object]:
    if not isinstance(value, dict) or not all(isinstance(k, str) for k in value):
        raise PartitionBoundaryError(f"{name} must be an object")
    return value


def _as_list(name: str, value: object) -> list[object]:
    if not isinstance(value, list):
        raise PartitionBoundaryError(f"{name} must be a list")
    return value


_EnumT = TypeVar("_EnumT", bound=Enum)


def _enum_value(name: str, value: object, enum_type: type[_EnumT]) -> _EnumT:
    if not isinstance(value, str):
        raise PartitionBoundaryError(f"{name} must be a string")
    try:
        return enum_type(value)
    except ValueError:
        allowed = ", ".join(str(member.value) for member in enum_type)
        raise PartitionBoundaryError(f"{name} must be one of: {allowed}") from None


def partition_boundary_case_from_json(payload: object) -> PartitionBoundaryCase:
    """Strictly parse a recorded case from decoded JSON. No Any."""
    doc = _as_dict("case", payload)
    _exact_keys(
        "case",
        doc,
        {"pipeline", "config_id", "partition_kind", "partitions", "claims",
         "stratum_policies"},
        {"gate_policy", "drift_signals", "prior_tightening", "sampling_cadence"},
    )
    partitions: list[Partition] = []
    for raw in _as_list("partitions", doc["partitions"]):
        item = _as_dict("partition", raw)
        _exact_keys("partition", item, {"partition_id", "start", "end"}, set())
        partitions.append(
            Partition(
                partition_id=_require_identity("partition_id", item["partition_id"]),
                start=_require_int("start", item["start"]),
                end=_require_int("end", item["end"]),
            )
        )
    claims: list[ClaimRecord] = []
    for raw in _as_list("claims", doc["claims"]):
        item = _as_dict("claim", raw)
        _exact_keys(
            "claim",
            item,
            {"claim_id", "stratum", "source", "evidence_start", "evidence_end",
             "passed", "confidence"},
            {"downstream_rejected"},
        )
        downstream = item.get("downstream_rejected")
        claims.append(
            ClaimRecord(
                claim_id=_require_identity("claim_id", item["claim_id"]),
                stratum=_enum_value("stratum", item["stratum"], QualityStratum),
                source=_enum_value("source", item["source"], SampleSource),
                evidence_start=_require_int("evidence_start", item["evidence_start"]),
                evidence_end=_require_int("evidence_end", item["evidence_end"]),
                passed=_require_bool("passed", item["passed"]),
                confidence=_require_rate(
                    "confidence", item["confidence"], allow_one=True
                ),
                downstream_rejected=(
                    None
                    if downstream is None
                    else _require_bool("downstream_rejected", downstream)
                ),
            )
        )
    stratum_policies: list[StratumPolicy] = []
    for raw in _as_list("stratum_policies", doc["stratum_policies"]):
        item = _as_dict("stratum_policy", raw)
        _exact_keys(
            "stratum_policy",
            item,
            {"stratum", "base_policy", "max_failure_rate"},
            {"min_production_samples"},
        )
        stratum_policies.append(
            StratumPolicy(
                stratum=_enum_value("stratum", item["stratum"], QualityStratum),
                base_policy=_enum_value(
                    "base_policy", item["base_policy"], AcceptancePolicy
                ),
                max_failure_rate=_require_rate(
                    "max_failure_rate", item["max_failure_rate"]
                ),
                min_production_samples=_require_int(
                    "min_production_samples", item.get("min_production_samples", 5)
                ),
            )
        )
    gate_policy = PartitionGatePolicy()
    if "gate_policy" in doc:
        item = _as_dict("gate_policy", doc["gate_policy"])
        _exact_keys(
            "gate_policy",
            item,
            set(),
            {"max_headline_failure_rate", "max_boundary_failure_rate",
             "max_downstream_rejection_rate", "leading_delta", "drift_epsilon",
             "min_boundary_production_samples"},
        )
        gate_policy = PartitionGatePolicy(
            max_headline_failure_rate=_require_rate(
                "max_headline_failure_rate",
                item.get("max_headline_failure_rate", 0.2),
            ),
            max_boundary_failure_rate=_require_rate(
                "max_boundary_failure_rate",
                item.get("max_boundary_failure_rate", 0.2),
            ),
            max_downstream_rejection_rate=_require_rate(
                "max_downstream_rejection_rate",
                item.get("max_downstream_rejection_rate", 0.2),
            ),
            leading_delta=_require_rate(
                "leading_delta", item.get("leading_delta", 0.05), allow_one=True
            ),
            drift_epsilon=_require_rate(
                "drift_epsilon", item.get("drift_epsilon", 0.02), allow_one=True
            ),
            min_boundary_production_samples=_require_int(
                "min_boundary_production_samples",
                item.get("min_boundary_production_samples", 5),
            ),
        )
    drift_signals = None
    if doc.get("drift_signals") is not None:
        item = _as_dict("drift_signals", doc["drift_signals"])
        _exact_keys(
            "drift_signals",
            item,
            {"coverage_overlap_delta", "cross_source_disagreement_delta",
             "wrong_region_delta", "consumer_rejection_delta", "model_changed",
             "consumer_policy_changed"},
            set(),
        )
        drift_signals = DriftSignals(
            coverage_overlap_delta=_require_delta(
                "coverage_overlap_delta", item["coverage_overlap_delta"]
            ),
            cross_source_disagreement_delta=_require_delta(
                "cross_source_disagreement_delta",
                item["cross_source_disagreement_delta"],
            ),
            wrong_region_delta=_require_delta(
                "wrong_region_delta", item["wrong_region_delta"]
            ),
            consumer_rejection_delta=_require_delta(
                "consumer_rejection_delta", item["consumer_rejection_delta"]
            ),
            model_changed=_require_bool("model_changed", item["model_changed"]),
            consumer_policy_changed=_require_bool(
                "consumer_policy_changed", item["consumer_policy_changed"]
            ),
        )
    prior_tightening = None
    if doc.get("prior_tightening") is not None:
        item = _as_dict("prior_tightening", doc["prior_tightening"])
        _exact_keys(
            "prior_tightening", item, {"config_id", "effective"},
            {"config_fingerprint", "stratum_thresholds",
             "max_boundary_failure_rate"},
        )
        effective_doc = _as_dict("effective", item["effective"])
        prior_tightening = PriorTightening(
            config_id=_require_identity("config_id", item["config_id"]),
            config_fingerprint=(
                None
                if item.get("config_fingerprint") is None
                else _require_identity(
                    "config_fingerprint", item["config_fingerprint"]
                )
            ),
            stratum_thresholds=tuple(
                (
                    _enum_value("stratum", stratum_name, QualityStratum),
                    _require_rate("stratum threshold", threshold),
                )
                for stratum_name, threshold in sorted(
                    _as_dict(
                        "stratum_thresholds",
                        item.get("stratum_thresholds", {}),
                    ).items()
                )
            ),
            max_boundary_failure_rate=(
                None
                if item.get("max_boundary_failure_rate") is None
                else _require_rate(
                    "max_boundary_failure_rate",
                    item["max_boundary_failure_rate"],
                )
            ),
            effective=tuple(
                (
                    _enum_value("stratum", stratum_name, QualityStratum),
                    _enum_value("policy", policy_value, AcceptancePolicy),
                )
                for stratum_name, policy_value in sorted(effective_doc.items())
            ),
        )
    return PartitionBoundaryCase(
        pipeline=_require_identity("pipeline", doc["pipeline"]),
        config_id=_require_identity("config_id", doc["config_id"]),
        partition_kind=_enum_value(
            "partition_kind", doc["partition_kind"], PartitionKind
        ),
        partitions=tuple(partitions),
        claims=tuple(claims),
        stratum_policies=tuple(stratum_policies),
        sampling_cadence=_enum_value(
            "sampling_cadence", doc.get("sampling_cadence", "daily"),
            SamplingCadence,
        ),
        gate_policy=gate_policy,
        drift_signals=drift_signals,
        prior_tightening=prior_tightening,
    )
