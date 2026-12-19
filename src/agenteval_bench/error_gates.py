"""Error-class-level release gates and edge-case budgets (arena#75).

Aggregate scores hide where it hurts: average accuracy can improve
while a rare high-severity failure class regresses. This module
writes the release gate at the error-class level instead. A run
ships only when every declared error class stays inside its
severity-tiered threshold, every slice stays inside its edge-case
budget, no high-severity class regresses against the baseline, and
the regression pack is complete.

The pack is the release artifact for a fine-tuning (or any model)
run: confusion matrix, per-class and per-slice counts with the gate
each one was judged against, the top high-severity errors, and the
reviewed representative examples. Aggregate accuracy is recorded in
the pack as dashboard context only; it never decides the verdict.
A candidate that improves the average while regressing any
high-severity error class FAILS.

Honesty rules, enforced by construction or by verdict:

- Severity is declared, with a written definition, per error class
  and per slice budget. A gate without a severity definition is
  refused at construction.
- High-severity thresholds are capped near zero (HIGH at most 1%,
  CRITICAL at most 0.1% of the run). A lax high-severity gate
  cannot be declared.
- An error class observed in a run but absent from the taxonomy is
  UNKNOWN, never silently dropped and never a pass: the taxonomy
  drifted and the gate cannot judge what it does not name.
- A slice with no declared budget is UNKNOWN: unbudgeted is
  unmeasured, and unmeasured blocks exactly like FAIL.
- Every high-severity error in the candidate must appear in the
  reviewed-example set, or the pack is incomplete and the verdict
  is UNKNOWN. Review is an explicit input, never assumed.
- Empty baseline or candidate runs are UNKNOWN. Rates over zero
  observations prove nothing.

Evidence: adaptation. The mechanism (error-class gates, severity
budgets, per-run regression pack) is adapted from a training-time
evaluation chapter; the thresholds, caps, and verdict rules here
are this module's own and are pinned by its tests.
"""

from __future__ import annotations

import json
import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from enum import Enum

SCHEMA_VERSION = "1.0"

class ErrorGateError(ValueError):
    """Raised when gate inputs are malformed or unusable."""


class Severity(Enum):
    LOW = "low"
    MEDIUM = "medium"
    HIGH = "high"
    CRITICAL = "critical"

    @property
    def is_high(self) -> bool:
        return self in (Severity.HIGH, Severity.CRITICAL)


# Near-zero caps for high-severity classes, as a share of the run.
# Declaring a wider threshold for these severities is refused.
SEVERITY_RATE_CAPS: Mapping[Severity, float] = {
    Severity.LOW: 1.0,
    Severity.MEDIUM: 0.10,
    Severity.HIGH: 0.01,
    Severity.CRITICAL: 0.001,
}


class Verdict(Enum):
    PASS = "PASS"
    FAIL = "FAIL"
    UNKNOWN = "UNKNOWN"


def _check_rate(name: str, value: float) -> None:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ErrorGateError(f"{name} must be a number, got {value!r}")
    if not math.isfinite(value) or not 0.0 <= value <= 1.0:
        raise ErrorGateError(f"{name} must be in [0, 1], got {value!r}")


def _check_text(name: str, value: str) -> None:
    if not isinstance(value, str) or not value.strip():
        raise ErrorGateError(f"{name} must be a non-empty string")


@dataclass(frozen=True)
class ErrorClass:
    """One named failure class with its severity-tiered gate."""

    name: str
    severity: Severity
    severity_definition: str
    max_rate: float
    max_regression_delta: float = 0.0

    def __post_init__(self) -> None:
        _check_text("error class name", self.name)
        _check_text(
            f"severity definition for {self.name!r}", self.severity_definition
        )
        _check_rate(f"max_rate for {self.name!r}", self.max_rate)
        _check_rate(
            f"max_regression_delta for {self.name!r}",
            self.max_regression_delta,
        )
        cap = SEVERITY_RATE_CAPS[self.severity]
        if self.max_rate > cap:
            raise ErrorGateError(
                f"{self.severity.value} error class {self.name!r} declares "
                f"max_rate {self.max_rate}, above the near-zero cap {cap}; "
                "high-severity tolerance is not negotiable per class"
            )
        if self.severity.is_high and self.max_regression_delta > 0.0:
            raise ErrorGateError(
                f"{self.severity.value} error class {self.name!r} declares "
                "a positive regression tolerance; high-severity classes "
                "may not regress at all"
            )


@dataclass(frozen=True)
class SliceBudget:
    """Edge-case budget for one slice: tolerated error rate and count."""

    slice_name: str
    severity: Severity
    severity_definition: str
    max_error_rate: float
    max_error_count: int

    def __post_init__(self) -> None:
        _check_text("slice name", self.slice_name)
        _check_text(
            f"severity definition for slice {self.slice_name!r}",
            self.severity_definition,
        )
        _check_rate(
            f"max_error_rate for slice {self.slice_name!r}",
            self.max_error_rate,
        )
        if isinstance(self.max_error_count, bool) or not isinstance(
            self.max_error_count, int
        ):
            raise ErrorGateError("max_error_count must be an integer")
        if self.max_error_count < 0:
            raise ErrorGateError("max_error_count must be >= 0")
        cap = SEVERITY_RATE_CAPS[self.severity]
        if self.max_error_rate > cap:
            raise ErrorGateError(
                f"{self.severity.value} slice {self.slice_name!r} declares "
                f"max_error_rate {self.max_error_rate}, above the cap {cap}"
            )


@dataclass(frozen=True)
class Observation:
    """One scored example. Correct means labels agree and no class."""

    example_id: str
    slice_name: str
    expected_label: str
    predicted_label: str
    error_class: str | None = None

    def __post_init__(self) -> None:
        _check_text("example_id", self.example_id)
        _check_text("slice_name", self.slice_name)
        _check_text("expected_label", self.expected_label)
        _check_text("predicted_label", self.predicted_label)
        correct = self.expected_label == self.predicted_label
        if correct and self.error_class is not None:
            raise ErrorGateError(
                f"example {self.example_id!r} is correct but names error "
                f"class {self.error_class!r}; a correct example has no "
                "error class"
            )
        if not correct and not self.error_class:
            raise ErrorGateError(
                f"example {self.example_id!r} is wrong but names no error "
                "class; every error must be classified or the gate "
                "cannot see it"
            )

    @property
    def is_error(self) -> bool:
        return self.error_class is not None


@dataclass(frozen=True)
class RunRecord:
    run_id: str
    observations: tuple[Observation, ...]

    def __post_init__(self) -> None:
        _check_text("run_id", self.run_id)
        seen: set[str] = set()
        for obs in self.observations:
            if obs.example_id in seen:
                raise ErrorGateError(
                    f"run {self.run_id!r} repeats example_id "
                    f"{obs.example_id!r}; duplicates inflate denominators"
                )
            seen.add(obs.example_id)

    @property
    def accuracy(self) -> float | None:
        if not self.observations:
            return None
        correct = sum(1 for o in self.observations if not o.is_error)
        return correct / len(self.observations)


@dataclass(frozen=True)
class ClassFinding:
    error_class: str
    severity: Severity
    baseline_count: int
    candidate_count: int
    baseline_rate: float
    candidate_rate: float
    max_rate: float
    max_regression_delta: float
    severity_definition: str
    breached: bool
    regressed: bool

    def to_dict(self) -> dict[str, object]:
        return {
            "error_class": self.error_class,
            "severity": self.severity.value,
            "baseline_count": self.baseline_count,
            "candidate_count": self.candidate_count,
            "baseline_rate": self.baseline_rate,
            "candidate_rate": self.candidate_rate,
            "max_rate": self.max_rate,
            "max_regression_delta": self.max_regression_delta,
            "severity_definition": self.severity_definition,
            "breached": self.breached,
            "regressed": self.regressed,
        }


@dataclass(frozen=True)
class SliceFinding:
    slice_name: str
    severity: Severity
    total: int
    errors: int
    error_rate: float
    max_error_rate: float
    max_error_count: int
    severity_definition: str
    breached: bool

    def to_dict(self) -> dict[str, object]:
        return {
            "slice": self.slice_name,
            "severity": self.severity.value,
            "total": self.total,
            "errors": self.errors,
            "error_rate": self.error_rate,
            "max_error_rate": self.max_error_rate,
            "max_error_count": self.max_error_count,
            "severity_definition": self.severity_definition,
            "breached": self.breached,
        }


@dataclass(frozen=True)
class RegressionPack:
    """The per-run release artifact: gates, budgets, matrix, review."""

    verdict: Verdict
    baseline_run_id: str
    candidate_run_id: str
    baseline_accuracy: float | None
    candidate_accuracy: float | None
    class_findings: tuple[ClassFinding, ...]
    slice_findings: tuple[SliceFinding, ...]
    confusion_matrix: Mapping[str, Mapping[str, int]]
    top_high_severity_errors: tuple[str, ...]
    reviewed_examples: tuple[str, ...]
    reasons: tuple[str, ...]

    @property
    def high_severity_error_rate(self) -> float | None:
        """Share of candidate errors that are high severity, if any."""
        total_errors = sum(f.candidate_count for f in self.class_findings)
        if total_errors == 0:
            return None
        high = sum(
            f.candidate_count
            for f in self.class_findings
            if f.severity.is_high
        )
        return high / total_errors

    def to_dict(self) -> dict[str, object]:
        return {
            "schema_version": SCHEMA_VERSION,
            "verdict": self.verdict.value,
            "baseline_run_id": self.baseline_run_id,
            "candidate_run_id": self.candidate_run_id,
            "baseline_accuracy_dashboard_only": self.baseline_accuracy,
            "candidate_accuracy_dashboard_only": self.candidate_accuracy,
            "class_findings": [f.to_dict() for f in self.class_findings],
            "slice_findings": [f.to_dict() for f in self.slice_findings],
            "confusion_matrix": {
                expected: dict(sorted(row.items()))
                for expected, row in sorted(self.confusion_matrix.items())
            },
            "top_high_severity_errors": list(self.top_high_severity_errors),
            "reviewed_examples": list(self.reviewed_examples),
            "reasons": list(self.reasons),
        }


def _counts(run: RunRecord) -> dict[str, int]:
    out: dict[str, int] = {}
    for obs in run.observations:
        if obs.error_class is not None:
            out[obs.error_class] = out.get(obs.error_class, 0) + 1
    return out


def evaluate_run(
    *,
    taxonomy: Sequence[ErrorClass],
    budgets: Sequence[SliceBudget],
    baseline: RunRecord,
    candidate: RunRecord,
    reviewed_example_ids: Sequence[str],
) -> RegressionPack:
    """Judge a candidate run against error-class gates and budgets."""
    if not taxonomy:
        raise ErrorGateError("taxonomy must declare at least one error class")
    classes: dict[str, ErrorClass] = {}
    for entry in taxonomy:
        if entry.name in classes:
            raise ErrorGateError(f"duplicate error class {entry.name!r}")
        classes[entry.name] = entry
    budget_by_slice: dict[str, SliceBudget] = {}
    for budget in budgets:
        if budget.slice_name in budget_by_slice:
            raise ErrorGateError(
                f"duplicate slice budget {budget.slice_name!r}"
            )
        budget_by_slice[budget.slice_name] = budget

    reasons: list[str] = []
    unknown = False
    failed = False

    if not baseline.observations or not candidate.observations:
        unknown = True
        reasons.append(
            "empty baseline or candidate run; rates over zero "
            "observations prove nothing"
        )

    # Coverage comparability: the gate judges the same eval set in
    # both runs. A budgeted slice absent from either run is
    # unmeasured, and an example that vanishes, appears, moves
    # slice, or changes expected label between runs makes rates
    # incomparable. All of these are UNKNOWN, never a pass by
    # omission.
    baseline_by_id = {o.example_id: o for o in baseline.observations}
    candidate_by_id = {o.example_id: o for o in candidate.observations}
    if set(baseline_by_id) != set(candidate_by_id):
        unknown = True
        only_base = sorted(set(baseline_by_id) - set(candidate_by_id))
        only_cand = sorted(set(candidate_by_id) - set(baseline_by_id))
        reasons.append(
            "baseline and candidate do not cover the same examples "
            f"(only in baseline: {only_base[:5]}, only in candidate: "
            f"{only_cand[:5]}); rates over different eval sets are "
            "incomparable"
        )
    for example_id in sorted(set(baseline_by_id) & set(candidate_by_id)):
        before = baseline_by_id[example_id]
        after = candidate_by_id[example_id]
        if (before.slice_name, before.expected_label) != (
            after.slice_name,
            after.expected_label,
        ):
            unknown = True
            reasons.append(
                f"example {example_id!r} changed slice or expected "
                f"label between runs ({before.slice_name}/"
                f"{before.expected_label} -> {after.slice_name}/"
                f"{after.expected_label}); relabeling cannot move an "
                "error out of its budget"
            )
            break
    for slice_name in sorted(budget_by_slice):
        if slice_name not in {o.slice_name for o in candidate.observations}:
            unknown = True
            reasons.append(
                f"budgeted slice {slice_name!r} is absent from the "
                "candidate run; a budgeted slice that was not "
                "measured cannot pass"
            )
        if slice_name not in {o.slice_name for o in baseline.observations}:
            unknown = True
            reasons.append(
                f"budgeted slice {slice_name!r} is absent from the "
                "baseline run; regression against an unmeasured "
                "baseline is unknown"
            )

    baseline_counts = _counts(baseline)
    candidate_counts = _counts(candidate)
    for run, counts in (
        (baseline, baseline_counts),
        (candidate, candidate_counts),
    ):
        for name in sorted(counts):
            if name not in classes:
                unknown = True
                reasons.append(
                    f"run {run.run_id!r} contains error class {name!r} "
                    "absent from the taxonomy; the gate cannot judge "
                    "what it does not name"
                )

    n_base = len(baseline.observations)
    n_cand = len(candidate.observations)
    findings: list[ClassFinding] = []
    for name in sorted(classes):
        entry = classes[name]
        b_count = baseline_counts.get(name, 0)
        c_count = candidate_counts.get(name, 0)
        b_rate = b_count / n_base if n_base else 0.0
        c_rate = c_count / n_cand if n_cand else 0.0
        breached = c_rate > entry.max_rate
        regressed = (c_rate - b_rate) > entry.max_regression_delta
        if breached:
            failed = True
            reasons.append(
                f"error class {name!r} ({entry.severity.value}) rate "
                f"{c_rate:.4f} exceeds gate {entry.max_rate:.4f}"
            )
        if regressed:
            failed = True
            reasons.append(
                f"error class {name!r} ({entry.severity.value}) "
                f"regressed {b_rate:.4f} -> {c_rate:.4f}, tolerance "
                f"{entry.max_regression_delta:.4f}"
            )
        findings.append(
            ClassFinding(
                error_class=name,
                severity=entry.severity,
                baseline_count=b_count,
                candidate_count=c_count,
                baseline_rate=b_rate,
                candidate_rate=c_rate,
                max_rate=entry.max_rate,
                max_regression_delta=entry.max_regression_delta,
                severity_definition=entry.severity_definition,
                breached=breached,
                regressed=regressed,
            )
        )

    slice_totals: dict[str, int] = {}
    slice_errors: dict[str, int] = {}
    for obs in candidate.observations:
        slice_totals[obs.slice_name] = slice_totals.get(obs.slice_name, 0) + 1
        if obs.is_error:
            slice_errors[obs.slice_name] = (
                slice_errors.get(obs.slice_name, 0) + 1
            )
    slice_findings: list[SliceFinding] = []
    for slice_name in sorted(slice_totals):
        budget = budget_by_slice.get(slice_name)
        if budget is None:
            unknown = True
            reasons.append(
                f"slice {slice_name!r} has no declared edge-case "
                "budget; unbudgeted is unmeasured"
            )
            continue
        total = slice_totals[slice_name]
        errors = slice_errors.get(slice_name, 0)
        rate = errors / total if total else 0.0
        breached = rate > budget.max_error_rate or (
            errors > budget.max_error_count
        )
        if breached:
            failed = True
            reasons.append(
                f"slice {slice_name!r} ({budget.severity.value}) "
                f"errors {errors}/{total} (rate {rate:.4f}) exceed "
                f"budget rate {budget.max_error_rate:.4f} / count "
                f"{budget.max_error_count}"
            )
        slice_findings.append(
            SliceFinding(
                slice_name=slice_name,
                severity=budget.severity,
                total=total,
                errors=errors,
                error_rate=rate,
                max_error_rate=budget.max_error_rate,
                max_error_count=budget.max_error_count,
                severity_definition=budget.severity_definition,
                breached=breached,
            )
        )

    matrix: dict[str, dict[str, int]] = {}
    for obs in candidate.observations:
        row = matrix.setdefault(obs.expected_label, {})
        row[obs.predicted_label] = row.get(obs.predicted_label, 0) + 1

    high_errors = [
        obs.example_id
        for obs in candidate.observations
        if obs.error_class is not None
        and obs.error_class in classes
        and classes[obs.error_class].severity.is_high
    ]
    reviewed = tuple(sorted(set(reviewed_example_ids)))
    unreviewed = [e for e in high_errors if e not in set(reviewed)]
    if unreviewed:
        unknown = True
        reasons.append(
            "regression pack incomplete: high-severity examples "
            f"{sorted(unreviewed)} have no recorded review"
        )
    candidate_ids = {o.example_id for o in candidate.observations}
    phantom = [e for e in reviewed if e not in candidate_ids]
    if phantom:
        unknown = True
        reasons.append(
            f"reviewed examples {phantom} are not in the candidate "
            "run; review must name examples that exist"
        )

    if failed:
        verdict = Verdict.FAIL
    elif unknown:
        verdict = Verdict.UNKNOWN
    else:
        verdict = Verdict.PASS
        reasons.append(
            "every error class inside its gate, every slice inside "
            "its budget, no high-severity regression, pack complete"
        )

    return RegressionPack(
        verdict=verdict,
        baseline_run_id=baseline.run_id,
        candidate_run_id=candidate.run_id,
        baseline_accuracy=baseline.accuracy,
        candidate_accuracy=candidate.accuracy,
        class_findings=tuple(findings),
        slice_findings=tuple(slice_findings),
        confusion_matrix=matrix,
        top_high_severity_errors=tuple(sorted(high_errors)),
        reviewed_examples=reviewed,
        reasons=tuple(reasons),
    )


def _as_mapping(value: object, what: str) -> Mapping[str, object]:
    if not isinstance(value, Mapping):
        raise ErrorGateError(f"{what} must be an object")
    out: dict[str, object] = {}
    for key, item in value.items():
        if not isinstance(key, str):
            raise ErrorGateError(f"{what} keys must be strings")
        out[key] = item
    return out


def _as_list(value: object, what: str) -> list[object]:
    if not isinstance(value, list):
        raise ErrorGateError(f"{what} must be a list")
    return list(value)


def _as_str(value: object, what: str) -> str:
    if not isinstance(value, str):
        raise ErrorGateError(f"{what} must be a string")
    return value


def _as_float(value: object, what: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ErrorGateError(f"{what} must be a number")
    return float(value)


def _as_severity(value: object, what: str) -> Severity:
    text = _as_str(value, what)
    try:
        return Severity(text)
    except ValueError:
        raise ErrorGateError(
            f"{what} must be one of {[s.value for s in Severity]}, "
            f"got {text!r}"
        ) from None


def _parse_run(value: object, what: str) -> RunRecord:
    data = _as_mapping(value, what)
    observations: list[Observation] = []
    for raw in _as_list(data.get("observations"), f"{what}.observations"):
        item = _as_mapping(raw, f"{what} observation")
        error_class = item.get("error_class")
        observations.append(
            Observation(
                example_id=_as_str(item.get("example_id"), "example_id"),
                slice_name=_as_str(item.get("slice"), "slice"),
                expected_label=_as_str(
                    item.get("expected_label"), "expected_label"
                ),
                predicted_label=_as_str(
                    item.get("predicted_label"), "predicted_label"
                ),
                error_class=(
                    None
                    if error_class is None
                    else _as_str(error_class, "error_class")
                ),
            )
        )
    return RunRecord(
        run_id=_as_str(data.get("run_id"), f"{what}.run_id"),
        observations=tuple(observations),
    )


@dataclass(frozen=True)
class ErrorGateCase:
    taxonomy: tuple[ErrorClass, ...]
    budgets: tuple[SliceBudget, ...]
    baseline: RunRecord
    candidate: RunRecord
    reviewed_example_ids: tuple[str, ...]

    def run(self) -> RegressionPack:
        return evaluate_run(
            taxonomy=self.taxonomy,
            budgets=self.budgets,
            baseline=self.baseline,
            candidate=self.candidate,
            reviewed_example_ids=self.reviewed_example_ids,
        )


def case_from_json(text: str) -> ErrorGateCase:
    """Parse a recorded case file; malformed input is refused."""
    try:
        raw: object = json.loads(text)
    except json.JSONDecodeError as e:
        raise ErrorGateError(f"case is not valid JSON: {e}") from None
    data = _as_mapping(raw, "case")
    taxonomy: list[ErrorClass] = []
    for item_raw in _as_list(data.get("taxonomy"), "taxonomy"):
        item = _as_mapping(item_raw, "taxonomy entry")
        taxonomy.append(
            ErrorClass(
                name=_as_str(item.get("name"), "taxonomy name"),
                severity=_as_severity(item.get("severity"), "severity"),
                severity_definition=_as_str(
                    item.get("severity_definition"), "severity_definition"
                ),
                max_rate=_as_float(item.get("max_rate"), "max_rate"),
                max_regression_delta=_as_float(
                    item.get("max_regression_delta", 0.0),
                    "max_regression_delta",
                ),
            )
        )
    budgets: list[SliceBudget] = []
    for item_raw in _as_list(data.get("budgets"), "budgets"):
        item = _as_mapping(item_raw, "budget entry")
        count = item.get("max_error_count")
        if isinstance(count, bool) or not isinstance(count, int):
            raise ErrorGateError("max_error_count must be an integer")
        budgets.append(
            SliceBudget(
                slice_name=_as_str(item.get("slice"), "budget slice"),
                severity=_as_severity(item.get("severity"), "severity"),
                severity_definition=_as_str(
                    item.get("severity_definition"), "severity_definition"
                ),
                max_error_rate=_as_float(
                    item.get("max_error_rate"), "max_error_rate"
                ),
                max_error_count=count,
            )
        )
    reviewed = tuple(
        _as_str(v, "reviewed_example_ids entry")
        for v in _as_list(
            data.get("reviewed_example_ids", []), "reviewed_example_ids"
        )
    )
    return ErrorGateCase(
        taxonomy=tuple(taxonomy),
        budgets=tuple(budgets),
        baseline=_parse_run(data.get("baseline"), "baseline"),
        candidate=_parse_run(data.get("candidate"), "candidate"),
        reviewed_example_ids=reviewed,
    )


def render_pack_summary(pack: RegressionPack) -> str:
    lines = [
        (
            f"error-class gates: {pack.verdict.value} "
            f"({pack.baseline_run_id} -> {pack.candidate_run_id})"
        ),
        (
            "aggregate accuracy (dashboard only, never the gate): "
            f"{pack.baseline_accuracy} -> {pack.candidate_accuracy}"
        ),
    ]
    for finding in pack.class_findings:
        mark = "BREACH" if finding.breached or finding.regressed else "ok"
        lines.append(
            f"  [{mark}] {finding.error_class} "
            f"({finding.severity.value}): "
            f"{finding.baseline_count} -> {finding.candidate_count} "
            f"(rate {finding.candidate_rate:.4f} / gate "
            f"{finding.max_rate:.4f})"
        )
    for finding in pack.slice_findings:
        mark = "BREACH" if finding.breached else "ok"
        lines.append(
            f"  [{mark}] slice {finding.slice_name} "
            f"({finding.severity.value}): {finding.errors}/"
            f"{finding.total} errors (rate {finding.error_rate:.4f} / "
            f"budget {finding.max_error_rate:.4f}, count budget "
            f"{finding.max_error_count})"
        )
    lines.append(
        "top high-severity errors: "
        f"{list(pack.top_high_severity_errors)}"
    )
    for reason in pack.reasons:
        lines.append(f"  reason: {reason}")
    return "\n".join(lines)
