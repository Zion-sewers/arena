"""Boundary-error taxonomy and per-field robustness budgets.

Arena issue #81 (adaptation of eval_9 ch. 9, "Evaluating Information
Extraction and Document-Understanding LLMs"): exact-span F1 hides
*why* extraction failed and *where* it degrades. A missing currency
symbol and a truncated invoice number are both boundary errors with
opposite operational severity, and a model stable for seller names
can collapse on prices under scan noise while one blended
clean-to-noisy drop number shows nothing.

Three mechanisms, all deterministic over recorded spans:

1. Taxonomy. Every span failure is classified into a fixed set:
   left-boundary truncation, right-boundary truncation, overextended
   span, split entity, merged entities, wrong span with correct
   label. Missing (gold with no overlapping prediction) and spurious
   (prediction overlapping no gold) are reported beside the taxonomy
   as non-boundary outcomes, because F1 needs them and hiding them
   would flatter the distribution. Each failure carries its field,
   a severity, and a remediation action. The run output is a
   per-field error-type distribution, not just a score.

2. Severity is error-type x field. Gate budgets live at the
   (error-type, field) cell: a cell fails when its failure rate
   (failures per gold span of that field) exceeds its budget.
   Default budgets are severity-tiered, near zero for critical
   cells; explicit cell gates override them. A field that appears
   in spans but has no declared spec is UNKNOWN, never a pass.

3. Split robustness classes. Semantic-preserving perturbations
   (mild blur, skew, compression) must not degrade: per-field
   clean-to-noisy F1 drop is budgeted, tight for critical fields.
   Information-destroying degradations (severe blur, crop,
   unreadable regions) must degrade gracefully: F1 drop is
   reported but not gated, and a confident non-exact prediction
   is a hallucination failure. Abstaining is graceful.

Matching precedence is declared, not emergent: exact matches first,
then merged entities (one prediction overlapping several golds),
then split entities (several predictions overlapping one gold),
then one-to-one overlapping pairs by descending overlap with
deterministic tie-breaks, then missing/spurious. A span truncated
on both sides is classified by its dominant missing side, with
both missing counts recorded in the failure detail.

A rate or drop exactly at its budget passes; above it fails. A
field with no gold spans, or a case with no clean run, yields
UNKNOWN for the affected budget instead of a vacuous F1 of 1.
PASS requires all three conditions measured: a case with no
information-destroying run is UNKNOWN, because graceful
degradation was never tested. A cell gate naming an undeclared
field is refused, so a typo cannot silently drop a budget.
"""

from __future__ import annotations

import json
import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from enum import Enum
from typing import TypeVar

__all__ = [
    "BoundaryCase",
    "BoundaryError",
    "BoundaryReport",
    "CellGate",
    "CellResult",
    "Condition",
    "DegradationClass",
    "ErrorType",
    "Failure",
    "FieldDrop",
    "FieldSpec",
    "PredictedSpan",
    "Remediation",
    "Run",
    "Severity",
    "Span",
    "Verdict",
    "case_from_json",
    "classify_run",
    "evaluate_case",
    "field_f1",
    "render_summary",
    "severity_for",
]

DEFAULT_CONFIDENCE_THRESHOLD = 0.8
CRITICAL_DROP_BUDGET = 0.03
STANDARD_DROP_BUDGET = 0.10


class BoundaryError(ValueError):
    """Malformed span, run, field spec, gate, or case input."""


class ErrorType(Enum):
    LEFT_TRUNCATION = "left_truncation"
    RIGHT_TRUNCATION = "right_truncation"
    OVEREXTENDED = "overextended"
    SPLIT_ENTITY = "split_entity"
    MERGED_ENTITIES = "merged_entities"
    WRONG_SPAN_CORRECT_LABEL = "wrong_span_correct_label"
    MISSING = "missing"
    SPURIOUS = "spurious"


class Remediation(Enum):
    NORMALIZE = "normalize"
    VALIDATION_RULE = "validation_rule"
    PROMPT_FIX = "prompt_fix"
    SCHEMA_REDESIGN = "schema_redesign"
    HUMAN_REVIEW = "human_review"


class Severity(Enum):
    LOW = "low"
    MEDIUM = "medium"
    HIGH = "high"
    CRITICAL = "critical"


class Condition(Enum):
    CLEAN = "clean"
    SEMANTIC_PRESERVING = "semantic_preserving"
    INFORMATION_DESTROYING = "information_destroying"


# The robustness battery split: degradations that preserve the
# information (performance must hold) versus degradations that
# destroy it (the model must abstain, not invent).
DegradationClass = Condition

_SEVERITY_BUDGET: Mapping[Severity, float] = {
    Severity.LOW: 0.10,
    Severity.MEDIUM: 0.05,
    Severity.HIGH: 0.03,
    Severity.CRITICAL: 0.01,
}

_DEFAULT_REMEDIATION: Mapping[ErrorType, Remediation] = {
    ErrorType.LEFT_TRUNCATION: Remediation.PROMPT_FIX,
    ErrorType.RIGHT_TRUNCATION: Remediation.PROMPT_FIX,
    ErrorType.OVEREXTENDED: Remediation.NORMALIZE,
    ErrorType.SPLIT_ENTITY: Remediation.SCHEMA_REDESIGN,
    ErrorType.MERGED_ENTITIES: Remediation.SCHEMA_REDESIGN,
    ErrorType.WRONG_SPAN_CORRECT_LABEL: Remediation.PROMPT_FIX,
    ErrorType.MISSING: Remediation.VALIDATION_RULE,
    ErrorType.SPURIOUS: Remediation.VALIDATION_RULE,
}


class Verdict(Enum):
    PASS = "pass"
    FAIL = "fail"
    UNKNOWN = "unknown"


def _check_offset(name: str, value: object) -> int:
    if isinstance(value, bool) or not isinstance(value, int):
        raise BoundaryError(f"{name} must be an int offset, got {value!r}")
    if value < 0:
        raise BoundaryError(f"{name} must be >= 0, got {value}")
    return value


def _check_unit_interval(name: str, value: object) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise BoundaryError(f"{name} must be a number, got {value!r}")
    result = float(value)
    if not math.isfinite(result) or not 0.0 <= result <= 1.0:
        raise BoundaryError(f"{name} must be in [0, 1], got {value!r}")
    return result


@dataclass(frozen=True)
class Span:
    """A gold span: field label plus half-open character offsets."""

    field: str
    start: int
    end: int

    def __post_init__(self) -> None:
        if not isinstance(self.field, str) or not self.field:
            raise BoundaryError(f"span field must be a non-empty string, got {self.field!r}")
        _check_offset("span start", self.start)
        _check_offset("span end", self.end)
        if self.end <= self.start:
            raise BoundaryError(
                f"span end must exceed start, got [{self.start}, {self.end})"
            )

    def overlaps(self, other: Span) -> bool:
        return self.start < other.end and other.start < self.end

    def overlap_size(self, other: Span) -> int:
        return max(0, min(self.end, other.end) - max(self.start, other.start))

    def to_dict(self) -> dict[str, object]:
        return {"field": self.field, "start": self.start, "end": self.end}


@dataclass(frozen=True)
class PredictedSpan:
    """A predicted span with the model's stated confidence."""

    span: Span
    confidence: float = 1.0

    def __post_init__(self) -> None:
        if not isinstance(self.span, Span):
            raise BoundaryError(f"predicted span must wrap a Span, got {self.span!r}")
        _check_unit_interval("confidence", self.confidence)

    def to_dict(self) -> dict[str, object]:
        return {"span": self.span.to_dict(), "confidence": self.confidence}


@dataclass(frozen=True)
class FieldSpec:
    """One extraction field; critical fields get near-zero budgets."""

    name: str
    critical: bool = False
    drop_budget: float | None = None

    def __post_init__(self) -> None:
        if not isinstance(self.name, str) or not self.name:
            raise BoundaryError(f"field name must be a non-empty string, got {self.name!r}")
        if not isinstance(self.critical, bool):
            raise BoundaryError(f"critical must be a bool, got {self.critical!r}")
        if self.drop_budget is not None:
            _check_unit_interval("drop_budget", self.drop_budget)

    @property
    def effective_drop_budget(self) -> float:
        if self.drop_budget is not None:
            return float(self.drop_budget)
        return CRITICAL_DROP_BUDGET if self.critical else STANDARD_DROP_BUDGET


@dataclass(frozen=True)
class CellGate:
    """An explicit budget at one (error-type, field) cell."""

    field: str
    error_type: ErrorType
    max_rate: float
    severity: Severity | None = None
    remediation: Remediation | None = None

    def __post_init__(self) -> None:
        if not isinstance(self.field, str) or not self.field:
            raise BoundaryError(f"gate field must be a non-empty string, got {self.field!r}")
        if not isinstance(self.error_type, ErrorType):
            raise BoundaryError(f"gate error_type must be an ErrorType, got {self.error_type!r}")
        _check_unit_interval("max_rate", self.max_rate)
        if self.severity is not None and not isinstance(self.severity, Severity):
            raise BoundaryError(
                f"gate severity must be a Severity or None, got {self.severity!r}"
            )
        if self.remediation is not None and not isinstance(
            self.remediation, Remediation
        ):
            raise BoundaryError(
                "gate remediation must be a Remediation or None, "
                f"got {self.remediation!r}"
            )


def severity_for(spec: FieldSpec, error_type: ErrorType) -> Severity:
    """Default severity of an error type on a field.

    Critical fields (price, tax, order id, invoice number) treat
    truncation, merging, wrong span, and missing as critical:
    the value is wrong in a way reconciliation cannot absorb.
    Overextension and splitting on a critical field are high: the
    value is present but needs a rule to recover. On standard
    fields overextension is low (a stray currency symbol that
    normalization strips) and the rest scale down one tier.
    """
    if spec.critical:
        if error_type in (ErrorType.OVEREXTENDED, ErrorType.SPLIT_ENTITY):
            return Severity.HIGH
        if error_type is ErrorType.SPURIOUS:
            return Severity.MEDIUM
        return Severity.CRITICAL
    if error_type is ErrorType.OVEREXTENDED:
        return Severity.LOW
    if error_type in (ErrorType.SPLIT_ENTITY, ErrorType.SPURIOUS):
        return Severity.MEDIUM
    return Severity.HIGH


@dataclass(frozen=True)
class Failure:
    """One classified span failure in one run."""

    run_id: str
    field: str
    error_type: ErrorType
    severity: Severity
    remediation: Remediation
    gold: tuple[Span, ...]
    predicted: tuple[PredictedSpan, ...]
    detail: str

    def to_dict(self) -> dict[str, object]:
        return {
            "run_id": self.run_id,
            "field": self.field,
            "error_type": self.error_type.value,
            "severity": self.severity.value,
            "remediation": self.remediation.value,
            "gold": [span.to_dict() for span in self.gold],
            "predicted": [pred.to_dict() for pred in self.predicted],
            "detail": self.detail,
        }


@dataclass(frozen=True)
class Run:
    """One recorded extraction run under one condition."""

    run_id: str
    condition: Condition
    gold: tuple[Span, ...]
    predicted: tuple[PredictedSpan, ...]

    def __post_init__(self) -> None:
        if not isinstance(self.run_id, str) or not self.run_id:
            raise BoundaryError(f"run_id must be a non-empty string, got {self.run_id!r}")
        if not isinstance(self.condition, Condition):
            raise BoundaryError(f"condition must be a Condition, got {self.condition!r}")


@dataclass(frozen=True)
class BoundaryCase:
    fields: tuple[FieldSpec, ...]
    runs: tuple[Run, ...]
    cell_gates: tuple[CellGate, ...] = ()
    confidence_threshold: float = DEFAULT_CONFIDENCE_THRESHOLD

    def __post_init__(self) -> None:
        if not self.fields:
            raise BoundaryError("case must declare at least one field")
        names = [spec.name for spec in self.fields]
        if len(set(names)) != len(names):
            raise BoundaryError(f"duplicate field specs: {names}")
        if not self.runs:
            raise BoundaryError("case must contain at least one run")
        run_ids = [run.run_id for run in self.runs]
        if len(set(run_ids)) != len(run_ids):
            raise BoundaryError(f"duplicate run ids: {run_ids}")
        gate_cells = [(gate.field, gate.error_type) for gate in self.cell_gates]
        if len(set(gate_cells)) != len(gate_cells):
            raise BoundaryError(f"duplicate cell gates: {gate_cells}")
        undeclared_gates = sorted(
            {gate.field for gate in self.cell_gates} - set(names)
        )
        if undeclared_gates:
            raise BoundaryError(
                f"cell gates name undeclared fields: {undeclared_gates}; "
                "a typo here would silently drop the intended budget"
            )
        _check_unit_interval("confidence_threshold", self.confidence_threshold)


def _classify_pair(gold: Span, pred: Span) -> tuple[ErrorType, str]:
    missing_left = max(0, pred.start - gold.start)
    missing_right = max(0, gold.end - pred.end)
    extra_left = max(0, gold.start - pred.start)
    extra_right = max(0, pred.end - gold.end)
    if missing_left or missing_right:
        if extra_left or extra_right:
            return (
                ErrorType.WRONG_SPAN_CORRECT_LABEL,
                (
                    f"shifted span: missing left {missing_left}, "
                    f"right {missing_right}; extra left {extra_left}, "
                    f"right {extra_right}"
                ),
            )
        if missing_left >= missing_right:
            return (
                ErrorType.LEFT_TRUNCATION,
                f"missing left {missing_left}, right {missing_right}",
            )
        return (
            ErrorType.RIGHT_TRUNCATION,
            f"missing left {missing_left}, right {missing_right}",
        )
    return (
        ErrorType.OVEREXTENDED,
        f"extra left {extra_left}, right {extra_right}",
    )


def classify_run(
    run: Run, specs: Mapping[str, FieldSpec]
) -> tuple[list[Failure], dict[str, int]]:
    """Classify one run's failures; also return exact matches per field.

    Fields without a spec are classified with a standard spec so the
    distribution stays complete; the gate layer marks them UNKNOWN.
    """
    failures: list[Failure] = []
    exact: dict[str, int] = {}

    def spec_for(name: str) -> FieldSpec:
        return specs.get(name, FieldSpec(name))

    def record(
        error_type: ErrorType,
        gold: Sequence[Span],
        predicted: Sequence[PredictedSpan],
        detail: str,
    ) -> None:
        field_name = (gold[0] if gold else predicted[0].span).field
        spec = spec_for(field_name)
        severity = severity_for(spec, error_type)
        remediation = _DEFAULT_REMEDIATION[error_type]
        if severity is Severity.CRITICAL:
            remediation = Remediation.HUMAN_REVIEW
        failures.append(
            Failure(
                run_id=run.run_id,
                field=field_name,
                error_type=error_type,
                severity=severity,
                remediation=remediation,
                gold=tuple(gold),
                predicted=tuple(predicted),
                detail=detail,
            )
        )

    gold_left = list(run.gold)
    pred_left = list(run.predicted)

    # 1. Exact matches are true positives, never failures.
    for gold in list(gold_left):
        for pred in list(pred_left):
            if pred.span == gold:
                exact[gold.field] = exact.get(gold.field, 0) + 1
                gold_left.remove(gold)
                pred_left.remove(pred)
                break

    def same_field_overlaps() -> list[tuple[Span, PredictedSpan]]:
        return [
            (gold, pred)
            for gold in gold_left
            for pred in pred_left
            if gold.field == pred.span.field and gold.overlaps(pred.span)
        ]

    # 2. Merged entities: one prediction overlapping several golds.
    for pred in list(pred_left):
        merged = [
            gold
            for gold in gold_left
            if gold.field == pred.span.field and gold.overlaps(pred.span)
        ]
        if len(merged) >= 2:
            record(
                ErrorType.MERGED_ENTITIES,
                merged,
                [pred],
                f"one prediction overlaps {len(merged)} gold spans",
            )
            for gold in merged:
                gold_left.remove(gold)
            pred_left.remove(pred)

    # 3. Split entities: several predictions overlapping one gold.
    for gold in list(gold_left):
        parts = [
            pred
            for pred in pred_left
            if pred.span.field == gold.field and gold.overlaps(pred.span)
        ]
        if len(parts) >= 2:
            record(
                ErrorType.SPLIT_ENTITY,
                [gold],
                parts,
                f"{len(parts)} predictions overlap one gold span",
            )
            gold_left.remove(gold)
            for pred in parts:
                pred_left.remove(pred)

    # 4. One-to-one overlapping pairs, largest overlap first.
    while True:
        pairs = same_field_overlaps()
        if not pairs:
            break
        pairs.sort(
            key=lambda pair: (
                -pair[0].overlap_size(pair[1].span),
                pair[0].field,
                pair[0].start,
                pair[0].end,
                pair[1].span.start,
                pair[1].span.end,
            )
        )
        gold, pred = pairs[0]
        error_type, detail = _classify_pair(gold, pred.span)
        record(error_type, [gold], [pred], detail)
        gold_left.remove(gold)
        pred_left.remove(pred)

    # 5. Whatever remains never overlapped a same-field counterpart.
    for gold in gold_left:
        record(ErrorType.MISSING, [gold], [], "no overlapping prediction")
    for pred in pred_left:
        record(ErrorType.SPURIOUS, [], [pred], "overlaps no gold span")

    return failures, exact


def field_f1(gold_count: int, pred_count: int, exact_count: int) -> float | None:
    """Exact-span F1 for one field; None when there is no gold.

    No gold means the field was not measured, not that it scored
    perfectly. Predictions with no gold still surface as spurious
    failures in the distribution.
    """
    if gold_count == 0:
        return None
    if exact_count == 0:
        return 0.0
    precision = exact_count / pred_count if pred_count else 0.0
    recall = exact_count / gold_count
    return 2 * precision * recall / (precision + recall)


@dataclass(frozen=True)
class CellResult:
    field: str
    error_type: ErrorType
    severity: Severity
    remediation: Remediation
    failures: int
    gold_count: int
    rate: float | None
    budget: float
    verdict: Verdict

    def to_dict(self) -> dict[str, object]:
        return {
            "field": self.field,
            "error_type": self.error_type.value,
            "severity": self.severity.value,
            "remediation": self.remediation.value,
            "failures": self.failures,
            "gold_count": self.gold_count,
            "rate": self.rate,
            "budget": self.budget,
            "verdict": self.verdict.value,
        }


@dataclass(frozen=True)
class FieldDrop:
    field: str
    critical: bool
    clean_f1: float | None
    semantic_preserving_f1: float | None
    information_destroying_f1: float | None
    drop: float | None
    budget: float
    verdict: Verdict

    def to_dict(self) -> dict[str, object]:
        return {
            "field": self.field,
            "critical": self.critical,
            "clean_f1": self.clean_f1,
            "semantic_preserving_f1": self.semantic_preserving_f1,
            "information_destroying_f1": self.information_destroying_f1,
            "drop": self.drop,
            "budget": self.budget,
            "verdict": self.verdict.value,
        }


@dataclass(frozen=True)
class BoundaryReport:
    verdict: Verdict
    failures: tuple[Failure, ...]
    distribution: Mapping[str, Mapping[str, int]]
    run_distributions: Mapping[str, Mapping[str, Mapping[str, int]]]
    cells: tuple[CellResult, ...]
    drops: tuple[FieldDrop, ...]
    hallucinations: tuple[Failure, ...]
    unknown_fields: tuple[str, ...]
    destroying_measured: bool
    cell_pass_rate: float

    def to_dict(self) -> dict[str, object]:
        return {
            "verdict": self.verdict.value,
            "failures": [failure.to_dict() for failure in self.failures],
            "distribution": {
                field_name: dict(counts)
                for field_name, counts in sorted(self.distribution.items())
            },
            "run_distributions": {
                run_id: {
                    field_name: dict(counts)
                    for field_name, counts in sorted(per_run.items())
                }
                for run_id, per_run in sorted(self.run_distributions.items())
            },
            "cells": [cell.to_dict() for cell in self.cells],
            "drops": [drop.to_dict() for drop in self.drops],
            "hallucinations": [failure.to_dict() for failure in self.hallucinations],
            "unknown_fields": list(self.unknown_fields),
            "destroying_measured": self.destroying_measured,
            "cell_pass_rate": self.cell_pass_rate,
        }


def _pooled_f1(
    runs: Sequence[Run], specs: Mapping[str, FieldSpec], field_name: str
) -> float | None:
    gold_count = sum(1 for run in runs for span in run.gold if span.field == field_name)
    pred_count = sum(
        1 for run in runs for pred in run.predicted if pred.span.field == field_name
    )
    exact_count = 0
    for run in runs:
        _, exact = classify_run(run, specs)
        exact_count += exact.get(field_name, 0)
    return field_f1(gold_count, pred_count, exact_count)


def evaluate_case(case: BoundaryCase) -> BoundaryReport:
    specs = {spec.name: spec for spec in case.fields}
    gates = {(gate.field, gate.error_type): gate for gate in case.cell_gates}

    seen_fields: set[str] = set()
    for run in case.runs:
        seen_fields.update(span.field for span in run.gold)
        seen_fields.update(pred.span.field for pred in run.predicted)
    unknown_fields = tuple(sorted(seen_fields - set(specs)))

    all_failures: list[Failure] = []
    distribution: dict[str, dict[str, int]] = {}
    run_distributions: dict[str, dict[str, dict[str, int]]] = {}
    gold_counts: dict[str, int] = {}
    hallucinations: list[Failure] = []
    for run in case.runs:
        failures, _ = classify_run(run, specs)
        all_failures.extend(failures)
        per_run: dict[str, dict[str, int]] = {}
        # Cell budgets gate clean and semantic-preserving runs only.
        # On information-destroying input a missing span is graceful
        # abstention, not a budget violation; those runs are gated
        # on confident hallucination instead.
        gated = run.condition is not Condition.INFORMATION_DESTROYING
        if gated:
            for span in run.gold:
                gold_counts[span.field] = gold_counts.get(span.field, 0) + 1
        for failure in failures:
            key = failure.error_type.value
            run_counts = per_run.setdefault(failure.field, {})
            run_counts[key] = run_counts.get(key, 0) + 1
            if gated:
                counts = distribution.setdefault(failure.field, {})
                counts[key] = counts.get(key, 0) + 1
            if run.condition is Condition.INFORMATION_DESTROYING and any(
                pred.confidence >= case.confidence_threshold
                for pred in failure.predicted
            ):
                hallucinations.append(failure)
        run_distributions[run.run_id] = per_run

    cells: list[CellResult] = []
    for spec in case.fields:
        for error_type in ErrorType:
            count = distribution.get(spec.name, {}).get(error_type.value, 0)
            gold_count = gold_counts.get(spec.name, 0)
            gate = gates.get((spec.name, error_type))
            severity = (
                gate.severity
                if gate is not None and gate.severity is not None
                else severity_for(spec, error_type)
            )
            remediation = (
                gate.remediation
                if gate is not None and gate.remediation is not None
                else (
                    Remediation.HUMAN_REVIEW
                    if severity is Severity.CRITICAL
                    else _DEFAULT_REMEDIATION[error_type]
                )
            )
            budget = gate.max_rate if gate is not None else _SEVERITY_BUDGET[severity]
            if gold_count == 0:
                rate: float | None = None
                verdict = Verdict.UNKNOWN
            else:
                rate = count / gold_count
                verdict = Verdict.FAIL if rate > budget else Verdict.PASS
            cells.append(
                CellResult(
                    field=spec.name,
                    error_type=error_type,
                    severity=severity,
                    remediation=remediation,
                    failures=count,
                    gold_count=gold_count,
                    rate=rate,
                    budget=budget,
                    verdict=verdict,
                )
            )

    clean_runs = [run for run in case.runs if run.condition is Condition.CLEAN]
    preserving_runs = [
        run for run in case.runs if run.condition is Condition.SEMANTIC_PRESERVING
    ]
    destroying_runs = [
        run for run in case.runs if run.condition is Condition.INFORMATION_DESTROYING
    ]
    drops: list[FieldDrop] = []
    for spec in case.fields:
        clean_f1 = _pooled_f1(clean_runs, specs, spec.name) if clean_runs else None
        preserving_f1 = (
            _pooled_f1(preserving_runs, specs, spec.name) if preserving_runs else None
        )
        destroying_f1 = (
            _pooled_f1(destroying_runs, specs, spec.name) if destroying_runs else None
        )
        if clean_f1 is None or preserving_f1 is None:
            drop: float | None = None
            verdict = Verdict.UNKNOWN
        else:
            drop = clean_f1 - preserving_f1
            verdict = (
                Verdict.FAIL if drop > spec.effective_drop_budget else Verdict.PASS
            )
        drops.append(
            FieldDrop(
                field=spec.name,
                critical=spec.critical,
                clean_f1=clean_f1,
                semantic_preserving_f1=preserving_f1,
                information_destroying_f1=destroying_f1,
                drop=drop,
                budget=spec.effective_drop_budget,
                verdict=verdict,
            )
        )

    evaluated = [cell for cell in cells if cell.verdict is not Verdict.UNKNOWN]
    cell_pass_rate = (
        sum(1 for cell in evaluated if cell.verdict is Verdict.PASS) / len(evaluated)
        if evaluated
        else 0.0
    )

    if (
        hallucinations
        or any(cell.verdict is Verdict.FAIL for cell in cells)
        or any(drop.verdict is Verdict.FAIL for drop in drops)
    ):
        verdict = Verdict.FAIL
    elif (
        unknown_fields
        or not destroying_runs
        or any(cell.verdict is Verdict.UNKNOWN for cell in cells)
        or any(drop.verdict is Verdict.UNKNOWN for drop in drops)
    ):
        verdict = Verdict.UNKNOWN
    else:
        verdict = Verdict.PASS

    return BoundaryReport(
        verdict=verdict,
        failures=tuple(all_failures),
        distribution=distribution,
        run_distributions=run_distributions,
        cells=tuple(cells),
        drops=tuple(drops),
        hallucinations=tuple(hallucinations),
        unknown_fields=unknown_fields,
        destroying_measured=bool(destroying_runs),
        cell_pass_rate=cell_pass_rate,
    )


def render_summary(report: BoundaryReport) -> str:
    lines = [f"boundary-errors verdict: {report.verdict.value}"]
    for field_name in sorted(report.distribution):
        counts = report.distribution[field_name]
        rendered = ", ".join(
            f"{error_type}={counts[error_type]}" for error_type in sorted(counts)
        )
        lines.append(f"  {field_name}: {rendered}")
    for cell in report.cells:
        if cell.verdict is Verdict.FAIL:
            lines.append(
                f"  CELL FAIL {cell.field}/{cell.error_type.value} "
                f"rate={cell.rate:.4f} budget={cell.budget:.4f} "
                f"severity={cell.severity.value} "
                f"remediation={cell.remediation.value}"
            )
    for drop in report.drops:
        if drop.drop is None:
            lines.append(
                f"  DROP UNKNOWN {drop.field}: clean or noisy F1 unmeasured"
            )
        else:
            remediation = (
                Remediation.HUMAN_REVIEW if drop.critical else Remediation.PROMPT_FIX
            )
            lines.append(
                f"  DROP {drop.field}: clean={drop.clean_f1:.4f} "
                f"noisy={drop.semantic_preserving_f1:.4f} "
                f"drop={drop.drop:.4f} budget={drop.budget:.4f} "
                f"{drop.verdict.value} remediation={remediation.value}"
            )
    for failure in report.hallucinations:
        lines.append(
            f"  HALLUCINATION {failure.run_id} {failure.field} "
            f"{failure.error_type.value}: confident prediction on "
            f"information-destroying input "
            f"remediation={failure.remediation.value}"
        )
    if not report.destroying_measured:
        lines.append(
            "  UNKNOWN graceful degradation: no information-destroying "
            "run measured"
        )
    if report.unknown_fields:
        lines.append(
            f"  UNKNOWN fields without a spec: {', '.join(report.unknown_fields)}"
        )
    return "\n".join(lines)


# --- strict JSON boundary -------------------------------------------------


def _as_object(value: object, what: str) -> Mapping[str, object]:
    if not isinstance(value, dict):
        raise BoundaryError(f"{what} must be an object, got {value!r}")
    return value


def _as_list(value: object, what: str) -> list[object]:
    if not isinstance(value, list):
        raise BoundaryError(f"{what} must be a list, got {value!r}")
    return value


def _reject_unknown(obj: Mapping[str, object], allowed: set[str], what: str) -> None:
    unknown = sorted(set(obj) - allowed)
    if unknown:
        raise BoundaryError(f"{what} has unknown keys: {unknown}")


def _span_from_json(value: object, what: str) -> Span:
    obj = _as_object(value, what)
    _reject_unknown(obj, {"field", "start", "end"}, what)
    field_name = obj.get("field")
    if not isinstance(field_name, str):
        raise BoundaryError(f"{what}.field must be a string, got {field_name!r}")
    return Span(
        field=field_name,
        start=_check_offset(f"{what}.start", obj.get("start")),
        end=_check_offset(f"{what}.end", obj.get("end")),
    )


def _predicted_from_json(value: object, what: str) -> PredictedSpan:
    obj = _as_object(value, what)
    _reject_unknown(obj, {"field", "start", "end", "confidence"}, what)
    span = _span_from_json(
        {key: obj[key] for key in ("field", "start", "end") if key in obj}, what
    )
    confidence = obj.get("confidence", 1.0)
    return PredictedSpan(
        span=span, confidence=_check_unit_interval(f"{what}.confidence", confidence)
    )


_EnumT = TypeVar("_EnumT", bound=Enum)


def _enum_from_json(enum_type: type[_EnumT], value: object, what: str) -> _EnumT:
    if not isinstance(value, str):
        raise BoundaryError(f"{what} must be a string, got {value!r}")
    try:
        return enum_type(value)
    except ValueError:
        allowed = sorted(member.value for member in enum_type)
        raise BoundaryError(f"{what} must be one of {allowed}, got {value!r}") from None


def case_from_json(text: str) -> BoundaryCase:
    try:
        raw: object = json.loads(text)
    except json.JSONDecodeError as exc:
        raise BoundaryError(f"case is not valid JSON: {exc}") from exc
    obj = _as_object(raw, "case")
    _reject_unknown(
        obj, {"fields", "runs", "cell_gates", "confidence_threshold"}, "case"
    )

    fields: list[FieldSpec] = []
    for index, item in enumerate(_as_list(obj.get("fields"), "case.fields")):
        what = f"case.fields[{index}]"
        field_obj = _as_object(item, what)
        _reject_unknown(field_obj, {"name", "critical", "drop_budget"}, what)
        name = field_obj.get("name")
        if not isinstance(name, str):
            raise BoundaryError(f"{what}.name must be a string, got {name!r}")
        critical = field_obj.get("critical", False)
        if not isinstance(critical, bool):
            raise BoundaryError(f"{what}.critical must be a bool, got {critical!r}")
        drop_budget = field_obj.get("drop_budget")
        fields.append(
            FieldSpec(
                name=name,
                critical=critical,
                drop_budget=(
                    None
                    if drop_budget is None
                    else _check_unit_interval(f"{what}.drop_budget", drop_budget)
                ),
            )
        )

    runs: list[Run] = []
    for index, item in enumerate(_as_list(obj.get("runs"), "case.runs")):
        what = f"case.runs[{index}]"
        run_obj = _as_object(item, what)
        _reject_unknown(run_obj, {"run_id", "condition", "gold", "predicted"}, what)
        run_id = run_obj.get("run_id")
        if not isinstance(run_id, str):
            raise BoundaryError(f"{what}.run_id must be a string, got {run_id!r}")
        condition = _enum_from_json(Condition, run_obj.get("condition"), f"{what}.condition")
        gold = tuple(
            _span_from_json(span, f"{what}.gold[{i}]")
            for i, span in enumerate(_as_list(run_obj.get("gold"), f"{what}.gold"))
        )
        predicted = tuple(
            _predicted_from_json(pred, f"{what}.predicted[{i}]")
            for i, pred in enumerate(
                _as_list(run_obj.get("predicted"), f"{what}.predicted")
            )
        )
        runs.append(
            Run(run_id=run_id, condition=condition, gold=gold, predicted=predicted)
        )

    gates: list[CellGate] = []
    for index, item in enumerate(_as_list(obj.get("cell_gates", []), "case.cell_gates")):
        what = f"case.cell_gates[{index}]"
        gate_obj = _as_object(item, what)
        _reject_unknown(
            gate_obj, {"field", "error_type", "max_rate", "severity", "remediation"}, what
        )
        gate_field = gate_obj.get("field")
        if not isinstance(gate_field, str):
            raise BoundaryError(f"{what}.field must be a string, got {gate_field!r}")
        error_type = _enum_from_json(
            ErrorType, gate_obj.get("error_type"), f"{what}.error_type"
        )
        severity_raw = gate_obj.get("severity")
        severity = (
            None
            if severity_raw is None
            else _enum_from_json(Severity, severity_raw, f"{what}.severity")
        )
        remediation_raw = gate_obj.get("remediation")
        remediation = (
            None
            if remediation_raw is None
            else _enum_from_json(Remediation, remediation_raw, f"{what}.remediation")
        )
        gates.append(
            CellGate(
                field=gate_field,
                error_type=error_type,
                max_rate=_check_unit_interval(f"{what}.max_rate", gate_obj.get("max_rate")),
                severity=severity,
                remediation=remediation,
            )
        )

    threshold = obj.get("confidence_threshold", DEFAULT_CONFIDENCE_THRESHOLD)
    return BoundaryCase(
        fields=tuple(fields),
        runs=tuple(runs),
        cell_gates=tuple(gates),
        confidence_threshold=_check_unit_interval(
            "case.confidence_threshold", threshold
        ),
    )

