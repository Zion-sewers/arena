"""Workload-realism gate: claims need the declared workload matrix (arena#105).

A benchmark that runs one fixed-length cell at one concurrency can
crown a winner that production traffic reverses: short prompts hide
the code paths long documents trigger, and low concurrency hides
batching and memory pressure. Every existing gate can be green while
the selection claim is still an artifact of the cell it was measured
on.

This gate scopes claims to the workload that supports them. A run
declares a versioned workload profile: cells over input length,
output length, and concurrency, each with its production weight.
Results from a single cell support component claims only (this path
is faster on this cell). Selection claims (system A over B for a
declared use) and capacity claims require every required cell: every
cell whose production weight is at or above the declared threshold.
A selection or capacity claim whose run is missing a required cell
is recorded UNSUPPORTED, never as a win for either side.

Declarations are not trusted. The profile carries a content hash
that the run record and the claim must both match, the weighted
aggregate is recomputed from the per-cell results, and the claimed
winner must actually win that aggregate. Re-weighting a profile
creates a new derived record with a new version and a parent hash;
the original record is frozen and never edited.

Deterministic, standard library only, no judge in the core path.
"""

from __future__ import annotations

import hashlib
import json
import math
from dataclasses import dataclass
from enum import Enum

# A declared threshold above the reference value would let a run
# declare its way out of the matrix: set the bar above every cell
# except the one already measured and nothing is required. The
# threshold may only be stricter (lower) than the reference.
MAX_REQUIRED_WEIGHT_THRESHOLD = 0.1
WEIGHT_SUM_TOLERANCE = 1e-9
VALUE_TOLERANCE = 1e-6


class WorkloadError(ValueError):
    """Malformed workload input (bad shape, bad types, bad values)."""


class ClaimKind(Enum):
    COMPONENT = "component"
    SELECTION = "selection"
    CAPACITY = "capacity"


class MetricKind(Enum):
    THROUGHPUT_RPS = "throughput_rps"
    LATENCY_MS = "latency_ms"

    @property
    def higher_is_better(self) -> bool:
        return self is MetricKind.THROUGHPUT_RPS


class ClaimStatus(Enum):
    SUPPORTED = "supported"
    UNSUPPORTED = "unsupported"


class Verdict(Enum):
    PASS = "pass"
    FAIL = "fail"
    UNKNOWN = "unknown"


class FindingKind(Enum):
    PROFILE_HASH_MISMATCH = "profile_hash_mismatch"
    CLAIM_PROFILE_MISMATCH = "claim_profile_mismatch"
    UNKNOWN_CELL_RESULT = "unknown_cell_result"
    MISSING_REQUIRED_CELL = "missing_required_cell"
    INSUFFICIENT_COVERAGE = "insufficient_coverage"
    ASYMMETRIC_COVERAGE = "asymmetric_coverage"
    CLAIM_CELL_NOT_IN_PROFILE = "claim_cell_not_in_profile"
    WINNER_NOT_SUPPORTED_BY_CELL = "winner_not_supported_by_cell"
    WINNER_NOT_SUPPORTED_BY_AGGREGATE = (
        "winner_not_supported_by_aggregate"
    )
    CAPACITY_EXCEEDS_AGGREGATE = "capacity_exceeds_aggregate"
    CAPACITY_METRIC_NOT_THROUGHPUT = "capacity_metric_not_throughput"
    AGGREGATE_VALUE_MISMATCH = "aggregate_value_mismatch"
    NO_RESULTS = "no_results"


def _check_number(value: float, where: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise WorkloadError(f"{where}: {value!r} is not a number")
    result = float(value)
    if not math.isfinite(result):
        raise WorkloadError(f"{where}: {value!r} is not finite")
    return result


def _check_positive_int(value: int, where: str) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or value < 1:
        raise WorkloadError(f"{where} must be an integer >= 1")
    return value


@dataclass(frozen=True)
class WorkloadCell:
    """One cell of the declared production workload matrix.

    ``input_tokens`` and ``output_tokens`` are the cell's
    representative lengths, ``concurrency`` its load level, and
    ``weight`` its share of production traffic. The weights of a
    profile are the declared length and concurrency distribution.
    """

    cell_id: str
    input_tokens: int
    output_tokens: int
    concurrency: int
    weight: float

    def __post_init__(self) -> None:
        if not self.cell_id:
            raise WorkloadError("cell_id must be non-empty")
        _check_positive_int(self.input_tokens, "input_tokens")
        _check_positive_int(self.output_tokens, "output_tokens")
        _check_positive_int(self.concurrency, "concurrency")
        weight = _check_number(self.weight, f"cell {self.cell_id} weight")
        if not 0.0 < weight <= 1.0:
            raise WorkloadError(
                f"cell {self.cell_id}: weight {weight} outside (0, 1]"
            )
        object.__setattr__(self, "weight", weight)

    @property
    def shape(self) -> tuple[int, int, int]:
        return (self.input_tokens, self.output_tokens, self.concurrency)


@dataclass(frozen=True)
class WorkloadProfile:
    """A versioned declared production workload.

    The content hash binds the run record and the claim to exactly
    these cells and weights. ``parent_hash`` links a re-weighted
    profile to the profile it was derived from.
    """

    profile_id: str
    version: int
    cells: tuple[WorkloadCell, ...]
    required_weight_threshold: float = MAX_REQUIRED_WEIGHT_THRESHOLD
    parent_hash: str | None = None

    def __post_init__(self) -> None:
        if not self.profile_id:
            raise WorkloadError("profile_id must be non-empty")
        _check_positive_int(self.version, "profile version")
        if not self.cells:
            raise WorkloadError("profile must declare at least one cell")
        ids = [c.cell_id for c in self.cells]
        if len(set(ids)) != len(ids):
            raise WorkloadError("duplicate cell_id in profile")
        total = sum(c.weight for c in self.cells)
        if abs(total - 1.0) > WEIGHT_SUM_TOLERANCE:
            raise WorkloadError(
                f"profile weights sum to {total:.9f}, not 1.0; the "
                "declared distribution must cover production traffic"
            )
        threshold = _check_number(
            self.required_weight_threshold, "required_weight_threshold"
        )
        if not 0.0 < threshold <= MAX_REQUIRED_WEIGHT_THRESHOLD:
            raise WorkloadError(
                "required_weight_threshold must be in "
                f"(0, {MAX_REQUIRED_WEIGHT_THRESHOLD}]; a higher "
                "threshold declares required cells away"
            )
        object.__setattr__(self, "required_weight_threshold", threshold)

    @property
    def content_hash(self) -> str:
        canonical = json.dumps(
            {
                "profile_id": self.profile_id,
                "version": self.version,
                "required_weight_threshold": (
                    self.required_weight_threshold
                ),
                "parent_hash": self.parent_hash,
                "cells": [
                    {
                        "cell_id": c.cell_id,
                        "input_tokens": c.input_tokens,
                        "output_tokens": c.output_tokens,
                        "concurrency": c.concurrency,
                        "weight": c.weight,
                    }
                    for c in sorted(self.cells, key=lambda c: c.cell_id)
                ],
            },
            sort_keys=True,
            separators=(",", ":"),
        )
        return hashlib.sha256(canonical.encode("utf-8")).hexdigest()

    def required_cells(self) -> tuple[WorkloadCell, ...]:
        """Cells a selection or capacity claim must have measured.

        Weight is aggregated by cell shape first: splitting one
        production cell into several identical-shape cells, each
        below the threshold, does not make the shape optional.
        """
        shape_weight: dict[tuple[int, int, int], float] = {}
        for cell in self.cells:
            shape_weight[cell.shape] = (
                shape_weight.get(cell.shape, 0.0) + cell.weight
            )
        return tuple(
            cell
            for cell in self.cells
            if shape_weight[cell.shape] >= self.required_weight_threshold
        )

    def cell(self, cell_id: str) -> WorkloadCell | None:
        for cell in self.cells:
            if cell.cell_id == cell_id:
                return cell
        return None

    def reweighted(
        self, weights: dict[str, float]
    ) -> WorkloadProfile:
        """A new profile version with new weights; self is untouched."""
        if set(weights) != {c.cell_id for c in self.cells}:
            raise WorkloadError(
                "reweighting must give a weight for every cell and "
                "no unknown cells"
            )
        return WorkloadProfile(
            profile_id=self.profile_id,
            version=self.version + 1,
            cells=tuple(
                WorkloadCell(
                    cell_id=c.cell_id,
                    input_tokens=c.input_tokens,
                    output_tokens=c.output_tokens,
                    concurrency=c.concurrency,
                    weight=weights[c.cell_id],
                )
                for c in self.cells
            ),
            required_weight_threshold=self.required_weight_threshold,
            parent_hash=self.content_hash,
        )


@dataclass(frozen=True)
class CellResult:
    """One system's measured value on one workload cell."""

    system: str
    cell_id: str
    value: float
    samples: int = 1

    def __post_init__(self) -> None:
        if not self.system:
            raise WorkloadError("system must be non-empty")
        if not self.cell_id:
            raise WorkloadError("cell_id must be non-empty")
        value = _check_number(self.value, f"result {self.system}")
        if value <= 0.0:
            raise WorkloadError(
                f"result {self.system} on {self.cell_id}: value "
                f"{value} must be positive"
            )
        object.__setattr__(self, "value", value)
        _check_positive_int(self.samples, "samples")


@dataclass(frozen=True)
class BenchmarkRun:
    """A frozen run record: profile, metric, and per-cell results.

    ``profile_hash`` is the hash recorded when the run was made; the
    audit recomputes it from the profile so a record whose weights
    were edited after the fact fails by name. ``derived_from`` names
    the original run when this record is a re-weighting of it.
    """

    run_id: str
    profile: WorkloadProfile
    metric: MetricKind
    results: tuple[CellResult, ...]
    profile_hash: str
    derived_from: str | None = None

    def __post_init__(self) -> None:
        if not self.run_id:
            raise WorkloadError("run_id must be non-empty")
        seen: set[tuple[str, str]] = set()
        for result in self.results:
            key = (result.system, result.cell_id)
            if key in seen:
                raise WorkloadError(
                    f"duplicate result for {result.system} on "
                    f"{result.cell_id}"
                )
            seen.add(key)

    @classmethod
    def record(
        cls,
        run_id: str,
        profile: WorkloadProfile,
        metric: MetricKind,
        results: tuple[CellResult, ...],
    ) -> BenchmarkRun:
        return cls(
            run_id=run_id,
            profile=profile,
            metric=metric,
            results=results,
            profile_hash=profile.content_hash,
        )

    def result(self, system: str, cell_id: str) -> CellResult | None:
        for result in self.results:
            if result.system == system and result.cell_id == cell_id:
                return result
        return None

    def systems(self) -> tuple[str, ...]:
        return tuple(sorted({r.system for r in self.results}))


def reweight_run(
    run: BenchmarkRun, weights: dict[str, float], new_run_id: str
) -> BenchmarkRun:
    """Re-weight a run into a new derived record; run is untouched."""
    profile = run.profile.reweighted(weights)
    return BenchmarkRun(
        run_id=new_run_id,
        profile=profile,
        metric=run.metric,
        results=run.results,
        profile_hash=profile.content_hash,
        derived_from=run.run_id,
    )


@dataclass(frozen=True)
class Claim:
    """A claim quoted from a run, scoped to a profile version.

    Component: subject beats rival on one named cell. Selection:
    subject beats rival on the profile-weighted aggregate, which
    requires the full required matrix for both. Capacity: subject
    sustains ``claimed_value`` throughput under the declared mix,
    which requires the full required matrix for the subject.
    ``claimed_aggregate`` optionally quotes the subject's aggregate;
    when present it is recomputed and must match.
    """

    kind: ClaimKind
    subject: str
    profile_id: str
    profile_version: int
    profile_hash: str
    rival: str | None = None
    cell_id: str | None = None
    claimed_value: float | None = None
    claimed_aggregate: float | None = None

    def __post_init__(self) -> None:
        if not self.subject:
            raise WorkloadError("claim subject must be non-empty")
        if not self.profile_id or not self.profile_hash:
            raise WorkloadError("claim must name its profile and hash")
        _check_positive_int(self.profile_version, "profile_version")
        if self.kind is ClaimKind.COMPONENT:
            if not self.rival or not self.cell_id:
                raise WorkloadError(
                    "component claim needs a rival and a cell_id"
                )
            if self.claimed_value is not None:
                raise WorkloadError(
                    "component claim takes no claimed_value"
                )
        elif self.kind is ClaimKind.SELECTION:
            if not self.rival:
                raise WorkloadError("selection claim needs a rival")
            if self.cell_id is not None or self.claimed_value is not None:
                raise WorkloadError(
                    "selection claim takes no cell_id or claimed_value; "
                    "it is a claim about the whole declared matrix"
                )
        elif self.kind is ClaimKind.CAPACITY:
            if self.rival is not None or self.cell_id is not None:
                raise WorkloadError(
                    "capacity claim takes no rival or cell_id"
                )
            if self.claimed_value is None:
                raise WorkloadError("capacity claim needs claimed_value")
            value = _check_number(self.claimed_value, "claimed_value")
            if value <= 0.0:
                raise WorkloadError("claimed_value must be positive")
            object.__setattr__(self, "claimed_value", value)
        if self.rival is not None and self.rival == self.subject:
            raise WorkloadError("claim subject and rival must differ")
        if self.claimed_aggregate is not None:
            aggregate = _check_number(
                self.claimed_aggregate, "claimed_aggregate"
            )
            if aggregate <= 0.0:
                raise WorkloadError("claimed_aggregate must be positive")
            object.__setattr__(self, "claimed_aggregate", aggregate)


@dataclass(frozen=True)
class Finding:
    kind: FindingKind
    detail: str

    def to_dict(self) -> dict[str, str]:
        return {"kind": self.kind.value, "detail": self.detail}


@dataclass(frozen=True)
class SystemAggregate:
    """One system's profile-weighted aggregate over measured cells.

    ``coverage_weight`` is the share of production weight actually
    measured. The aggregate is renormalized over measured cells, so
    it is only the production aggregate when coverage is complete
    over the required cells; the report says so instead of hiding
    the gap inside the number.
    """

    system: str
    value: float | None
    coverage_weight: float
    measured_cells: tuple[str, ...]
    missing_required_cells: tuple[str, ...]

    def to_dict(self) -> dict[str, object]:
        return {
            "system": self.system,
            "value": self.value,
            "coverage_weight": self.coverage_weight,
            "measured_cells": list(self.measured_cells),
            "missing_required_cells": list(self.missing_required_cells),
        }


@dataclass(frozen=True)
class Report:
    run_id: str
    verdict: Verdict
    claim_status: ClaimStatus
    claim_kind: ClaimKind
    findings: tuple[Finding, ...]
    checks: int
    profile_hash: str
    required_cells: tuple[str, ...]
    per_cell: tuple[tuple[str, str, float], ...]
    aggregates: tuple[SystemAggregate, ...]

    @property
    def violation_rate(self) -> float:
        if self.checks == 0:
            return 0.0
        return len(self.findings) / self.checks

    def aggregate(self, system: str) -> SystemAggregate | None:
        for aggregate in self.aggregates:
            if aggregate.system == system:
                return aggregate
        return None

    def to_dict(self) -> dict[str, object]:
        return {
            "run_id": self.run_id,
            "verdict": self.verdict.value,
            "claim_status": self.claim_status.value,
            "claim_kind": self.claim_kind.value,
            "findings": [f.to_dict() for f in self.findings],
            "checks": self.checks,
            "profile_hash": self.profile_hash,
            "required_cells": list(self.required_cells),
            "per_cell": [
                {"system": s, "cell_id": c, "value": v}
                for s, c, v in self.per_cell
            ],
            "aggregates": [a.to_dict() for a in self.aggregates],
            "violation_rate": self.violation_rate,
        }


def weighted_aggregate(
    run: BenchmarkRun, system: str
) -> SystemAggregate:
    """Recompute one system's aggregate from its per-cell results.

    Latency aggregates as the traffic-weighted mean. Throughput
    aggregates harmonically: with request-share weights, the mixed
    throughput is 1 / sum(weight / cell throughput), because slow
    cells hold each request longer. An arithmetic mean of cell
    throughputs overstates capacity exactly where long cells bite.
    """
    profile = run.profile
    required = {c.cell_id for c in profile.required_cells()}
    measured: list[tuple[WorkloadCell, CellResult]] = []
    for cell in profile.cells:
        result = run.result(system, cell.cell_id)
        if result is not None:
            measured.append((cell, result))
    coverage = sum(cell.weight for cell, _ in measured)
    value: float | None = None
    if measured and coverage > 0.0:
        if run.metric is MetricKind.THROUGHPUT_RPS:
            denominator = sum(
                cell.weight / result.value for cell, result in measured
            )
            value = coverage / denominator
        else:
            value = (
                sum(cell.weight * result.value for cell, result in measured)
                / coverage
            )
    return SystemAggregate(
        system=system,
        value=value,
        coverage_weight=coverage,
        measured_cells=tuple(cell.cell_id for cell, _ in measured),
        missing_required_cells=tuple(
            sorted(required - {cell.cell_id for cell, _ in measured})
        ),
    )


def _beats(metric: MetricKind, subject: float, rival: float) -> bool:
    if metric.higher_is_better:
        return subject > rival
    return subject < rival


def audit_claim(run: BenchmarkRun, claim: Claim) -> Report:
    findings: list[Finding] = []
    checks = 0

    def check(condition: bool, kind: FindingKind, detail: str) -> None:
        nonlocal checks
        checks += 1
        if not condition:
            findings.append(Finding(kind=kind, detail=detail))

    profile = run.profile
    required = profile.required_cells()
    required_ids = tuple(c.cell_id for c in required)

    check(
        bool(run.results),
        FindingKind.NO_RESULTS,
        "run carries no per-cell results; nothing can support a claim",
    )
    check(
        run.profile_hash == profile.content_hash,
        FindingKind.PROFILE_HASH_MISMATCH,
        "recorded profile hash does not match the profile content; "
        "the weights or cells were edited after the run was recorded",
    )
    check(
        claim.profile_id == profile.profile_id
        and claim.profile_version == profile.version
        and claim.profile_hash == profile.content_hash,
        FindingKind.CLAIM_PROFILE_MISMATCH,
        f"claim is scoped to profile {claim.profile_id} "
        f"v{claim.profile_version} but the run declares "
        f"{profile.profile_id} v{profile.version}; a claim cannot "
        "borrow a matrix it was not measured under",
    )
    known = {c.cell_id for c in profile.cells}
    for result in run.results:
        check(
            result.cell_id in known,
            FindingKind.UNKNOWN_CELL_RESULT,
            f"{result.system} has a result on cell {result.cell_id}, "
            "which is not in the declared profile",
        )

    systems = {claim.subject}
    if claim.rival is not None:
        systems.add(claim.rival)
    aggregates = tuple(
        weighted_aggregate(run, system) for system in sorted(systems)
    )
    by_system = {a.system: a for a in aggregates}
    subject_agg = by_system[claim.subject]

    if claim.kind is ClaimKind.COMPONENT:
        cell_id = claim.cell_id or ""
        check(
            profile.cell(cell_id) is not None,
            FindingKind.CLAIM_CELL_NOT_IN_PROFILE,
            f"component claim names cell {cell_id}, which is not in "
            "the declared profile",
        )
        subject_result = run.result(claim.subject, cell_id)
        rival_result = (
            run.result(claim.rival, cell_id)
            if claim.rival is not None
            else None
        )
        check(
            subject_result is not None and rival_result is not None,
            FindingKind.MISSING_REQUIRED_CELL,
            f"component claim on cell {cell_id} needs both systems "
            "measured on that cell",
        )
        if subject_result is not None and rival_result is not None:
            check(
                _beats(
                    run.metric, subject_result.value, rival_result.value
                ),
                FindingKind.WINNER_NOT_SUPPORTED_BY_CELL,
                f"{claim.subject} does not beat {claim.rival} on cell "
                f"{cell_id}: {subject_result.value} vs "
                f"{rival_result.value} {run.metric.value}",
            )
    else:
        # Selection and capacity claims require the full required
        # matrix for every system the claim is about.
        for aggregate in aggregates:
            check(
                aggregate.coverage_weight
                >= 1.0 - profile.required_weight_threshold
                - WEIGHT_SUM_TOLERANCE,
                FindingKind.INSUFFICIENT_COVERAGE,
                f"{aggregate.system} measured "
                f"{aggregate.coverage_weight:.4f} of production "
                "weight; a selection or capacity claim needs at "
                "least "
                f"{1.0 - profile.required_weight_threshold:.4f}, so "
                "splitting production into many sub-threshold cells "
                "and measuring one of them cannot support the claim",
            )
            check(
                not aggregate.missing_required_cells,
                FindingKind.MISSING_REQUIRED_CELL,
                f"{aggregate.system} is missing required cells "
                f"{list(aggregate.missing_required_cells)} (weight >= "
                f"{profile.required_weight_threshold}); a "
                f"{claim.kind.value} claim from a partial matrix is "
                "unsupported, not a win for either side",
            )
        if claim.kind is ClaimKind.SELECTION:
            measured_sets = {
                frozenset(a.measured_cells) for a in aggregates
            }
            check(
                len(measured_sets) == 1,
                FindingKind.ASYMMETRIC_COVERAGE,
                "selection aggregates are computed over different "
                "measured cells per system; optional cells measured "
                "for one side only can move a close result, so both "
                "systems must be measured on the same cells",
            )
        complete = all(
            not a.missing_required_cells
            and a.coverage_weight
            >= 1.0 - profile.required_weight_threshold
            - WEIGHT_SUM_TOLERANCE
            and a.value is not None
            for a in aggregates
        ) and (
            claim.kind is not ClaimKind.SELECTION
            or len({frozenset(a.measured_cells) for a in aggregates})
            == 1
        )
        if complete and claim.kind is ClaimKind.SELECTION:
            rival_agg = by_system[claim.rival or ""]
            assert subject_agg.value is not None
            assert rival_agg.value is not None
            check(
                _beats(run.metric, subject_agg.value, rival_agg.value),
                FindingKind.WINNER_NOT_SUPPORTED_BY_AGGREGATE,
                f"{claim.subject} does not beat {claim.rival} on the "
                f"profile-weighted aggregate: {subject_agg.value:.6f} "
                f"vs {rival_agg.value:.6f} {run.metric.value}; the "
                "fixed cell and the production mix disagree, and the "
                "mix is the claim",
            )
        if claim.kind is ClaimKind.CAPACITY:
            check(
                run.metric is MetricKind.THROUGHPUT_RPS,
                FindingKind.CAPACITY_METRIC_NOT_THROUGHPUT,
                "capacity is a throughput claim; a latency run cannot "
                "support it",
            )
            if (
                complete
                and run.metric is MetricKind.THROUGHPUT_RPS
                and claim.claimed_value is not None
            ):
                assert subject_agg.value is not None
                check(
                    claim.claimed_value
                    <= subject_agg.value * (1.0 + VALUE_TOLERANCE),
                    FindingKind.CAPACITY_EXCEEDS_AGGREGATE,
                    f"claimed capacity {claim.claimed_value} exceeds "
                    f"the profile-weighted throughput "
                    f"{subject_agg.value:.6f} under the declared mix",
                )

    if claim.claimed_aggregate is not None:
        complete_subject = (
            not subject_agg.missing_required_cells
            and subject_agg.coverage_weight
            >= 1.0 - profile.required_weight_threshold
            - WEIGHT_SUM_TOLERANCE
            and subject_agg.value is not None
        )
        check(
            complete_subject
            and subject_agg.value is not None
            and abs(subject_agg.value - claim.claimed_aggregate)
            <= VALUE_TOLERANCE * max(1.0, abs(subject_agg.value)),
            FindingKind.AGGREGATE_VALUE_MISMATCH,
            f"claimed aggregate {claim.claimed_aggregate} does not "
            "match the aggregate recomputed from the per-cell "
            "results over the required matrix",
        )

    if any(f.kind is FindingKind.NO_RESULTS for f in findings):
        verdict = Verdict.UNKNOWN
    elif findings:
        verdict = Verdict.FAIL
    else:
        verdict = Verdict.PASS
    return Report(
        run_id=run.run_id,
        verdict=verdict,
        claim_status=(
            ClaimStatus.SUPPORTED
            if verdict is Verdict.PASS
            else ClaimStatus.UNSUPPORTED
        ),
        claim_kind=claim.kind,
        findings=tuple(findings),
        checks=checks,
        profile_hash=profile.content_hash,
        required_cells=required_ids,
        per_cell=tuple(
            (r.system, r.cell_id, r.value)
            for r in sorted(
                run.results, key=lambda r: (r.system, r.cell_id)
            )
        ),
        aggregates=aggregates,
    )


def _require_keys(
    obj: dict[str, object], keys: set[str], where: str
) -> None:
    if set(obj) != keys:
        raise WorkloadError(
            f"{where}: keys {sorted(obj)} do not match {sorted(keys)}"
        )


def _as_str(value: object, where: str) -> str:
    if not isinstance(value, str) or not value:
        raise WorkloadError(f"{where} must be a non-empty string")
    return value


def _as_int(value: object, where: str) -> int:
    if isinstance(value, bool) or not isinstance(value, int):
        raise WorkloadError(f"{where} must be an integer")
    return value


def _as_number(value: object, where: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise WorkloadError(f"{where} must be a number")
    return float(value)


def _profile_from_json(raw: object) -> WorkloadProfile:
    if not isinstance(raw, dict):
        raise WorkloadError("profile must be a JSON object")
    keys = set(raw)
    base = {"profile_id", "version", "cells"}
    if keys not in (
        base,
        base | {"required_weight_threshold"},
        base | {"parent_hash"},
        base | {"required_weight_threshold", "parent_hash"},
    ):
        raise WorkloadError(
            f"profile keys {sorted(keys)} do not match the schema"
        )
    raw_cells = raw["cells"]
    if not isinstance(raw_cells, list):
        raise WorkloadError("profile cells must be a list")
    cells: list[WorkloadCell] = []
    for entry in raw_cells:
        if not isinstance(entry, dict):
            raise WorkloadError("each cell must be an object")
        _require_keys(
            entry,
            {
                "cell_id",
                "input_tokens",
                "output_tokens",
                "concurrency",
                "weight",
            },
            "cell",
        )
        cells.append(
            WorkloadCell(
                cell_id=_as_str(entry["cell_id"], "cell_id"),
                input_tokens=_as_int(
                    entry["input_tokens"], "input_tokens"
                ),
                output_tokens=_as_int(
                    entry["output_tokens"], "output_tokens"
                ),
                concurrency=_as_int(entry["concurrency"], "concurrency"),
                weight=_as_number(entry["weight"], "weight"),
            )
        )
    parent = raw.get("parent_hash")
    return WorkloadProfile(
        profile_id=_as_str(raw["profile_id"], "profile_id"),
        version=_as_int(raw["version"], "version"),
        cells=tuple(cells),
        required_weight_threshold=_as_number(
            raw.get(
                "required_weight_threshold",
                MAX_REQUIRED_WEIGHT_THRESHOLD,
            ),
            "required_weight_threshold",
        ),
        parent_hash=(
            _as_str(parent, "parent_hash") if parent is not None else None
        ),
    )


def case_from_json(text: str) -> tuple[BenchmarkRun, Claim]:
    try:
        raw = json.loads(text)
    except json.JSONDecodeError as exc:
        raise WorkloadError(f"invalid JSON: {exc}") from exc
    if not isinstance(raw, dict):
        raise WorkloadError("case must be a JSON object")
    _require_keys(raw, {"run", "claim"}, "case")
    raw_run = raw["run"]
    if not isinstance(raw_run, dict):
        raise WorkloadError("run must be a JSON object")
    run_keys = set(raw_run)
    base_run = {"run_id", "profile", "metric", "results", "profile_hash"}
    if run_keys not in (base_run, base_run | {"derived_from"}):
        raise WorkloadError(
            f"run keys {sorted(run_keys)} do not match the schema"
        )
    profile = _profile_from_json(raw_run["profile"])
    try:
        metric = MetricKind(_as_str(raw_run["metric"], "metric"))
    except ValueError as exc:
        raise WorkloadError(str(exc)) from exc
    raw_results = raw_run["results"]
    if not isinstance(raw_results, list):
        raise WorkloadError("results must be a list")
    results: list[CellResult] = []
    for entry in raw_results:
        if not isinstance(entry, dict):
            raise WorkloadError("each result must be an object")
        keys = set(entry)
        if keys not in (
            {"system", "cell_id", "value"},
            {"system", "cell_id", "value", "samples"},
        ):
            raise WorkloadError(
                f"result keys {sorted(keys)} do not match the schema"
            )
        results.append(
            CellResult(
                system=_as_str(entry["system"], "system"),
                cell_id=_as_str(entry["cell_id"], "cell_id"),
                value=_as_number(entry["value"], "value"),
                samples=_as_int(entry.get("samples", 1), "samples"),
            )
        )
    derived = raw_run.get("derived_from")
    run = BenchmarkRun(
        run_id=_as_str(raw_run["run_id"], "run_id"),
        profile=profile,
        metric=metric,
        results=tuple(results),
        profile_hash=_as_str(raw_run["profile_hash"], "profile_hash"),
        derived_from=(
            _as_str(derived, "derived_from")
            if derived is not None
            else None
        ),
    )
    raw_claim = raw["claim"]
    if not isinstance(raw_claim, dict):
        raise WorkloadError("claim must be a JSON object")
    claim_keys = set(raw_claim)
    base_claim = {
        "kind",
        "subject",
        "profile_id",
        "profile_version",
        "profile_hash",
    }
    optional = {"rival", "cell_id", "claimed_value", "claimed_aggregate"}
    if not base_claim <= claim_keys <= base_claim | optional:
        raise WorkloadError(
            f"claim keys {sorted(claim_keys)} do not match the schema"
        )
    try:
        kind = ClaimKind(_as_str(raw_claim["kind"], "claim kind"))
    except ValueError as exc:
        raise WorkloadError(str(exc)) from exc
    rival = raw_claim.get("rival")
    cell_id = raw_claim.get("cell_id")
    claimed_value = raw_claim.get("claimed_value")
    claimed_aggregate = raw_claim.get("claimed_aggregate")
    claim = Claim(
        kind=kind,
        subject=_as_str(raw_claim["subject"], "subject"),
        profile_id=_as_str(raw_claim["profile_id"], "profile_id"),
        profile_version=_as_int(
            raw_claim["profile_version"], "profile_version"
        ),
        profile_hash=_as_str(raw_claim["profile_hash"], "profile_hash"),
        rival=_as_str(rival, "rival") if rival is not None else None,
        cell_id=(
            _as_str(cell_id, "cell_id") if cell_id is not None else None
        ),
        claimed_value=(
            _as_number(claimed_value, "claimed_value")
            if claimed_value is not None
            else None
        ),
        claimed_aggregate=(
            _as_number(claimed_aggregate, "claimed_aggregate")
            if claimed_aggregate is not None
            else None
        ),
    )
    return run, claim


def render_summary(report: Report) -> str:
    lines = [
        (
            f"workload-realism verdict: {report.verdict.value} "
            f"claim_status: {report.claim_status.value}"
        ),
        (
            f"  RUN run_id={report.run_id} "
            f"claim_kind={report.claim_kind.value} "
            f"checks={report.checks} findings={len(report.findings)} "
            f"required_cells={list(report.required_cells)}"
        ),
    ]
    for system, cell_id, value in report.per_cell:
        lines.append(
            f"  CELL system={system} cell={cell_id} value={value:.6f}"
        )
    for aggregate in report.aggregates:
        agg_value = (
            f"{aggregate.value:.6f}"
            if aggregate.value is not None
            else "none"
        )
        lines.append(
            f"  AGGREGATE system={aggregate.system} value={agg_value} "
            f"coverage_weight={aggregate.coverage_weight:.4f} "
            f"missing_required={list(aggregate.missing_required_cells)}"
        )
    for finding in report.findings:
        lines.append(
            f"  FINDING kind={finding.kind.value} {finding.detail}"
        )
    return "\n".join(lines)
