"""Evaluator-to-failure-mode selection matrix (arena#69).

The cheapest-first evaluator ladder, wired into the harness as a running
check rather than advice:

1. ``deterministic``: structural / contract / trace-based validators.
2. ``reference``: reference-based metrics against labeled targets.
3. ``llm_judge``: LLM-as-a-judge with a fixed rubric.
4. ``human``: human review, for high-risk or policy-nuance cases only.

Every benchmark case declares its ``failure_mode``: YAML suites require
the declaration, with no opt-out. The
registry (``evaluator_matrix.yaml``, shipped beside this module; a suite
may point at its own registry with ``evaluator_matrix: <path>``) maps
each failure mode to the cheapest evaluator class that can reliably
detect it, plus explicit escalation conditions.

Validation rule, enforced at suite load and again before a run scores
anything:

- A lighter evaluator than the matrix prescribes is refused outright,
  justification or not: it cannot reliably detect the declared failure
  (exact-match on an open-ended answer is the canonical misuse).
- A heavier evaluator is refused unless the case records a non-empty
  ``evaluator_justification``: judge budget spent where deterministic
  code would have caught the failure is waste plus judge variance.
- An evaluator declared without a failure mode is refused: the choice
  has no anchor to check against.

Escalation conditions are evaluated per case at run time from caller
supplied signals and recorded in the per-case result, together with
which evaluator produced the score (provenance), so the evaluator mix
of a run is visible per benchmark version.

Evidence level: adaptation. The ladder and the failure-mode table are a
published pattern (evaluator types in the eval literature); the
harness-wired enforcement is this repo's design. Judge calibration and
evaluator versioning policy are separate concerns and are not decided
here.
"""

from __future__ import annotations

import math
from collections.abc import Mapping
from dataclasses import dataclass, field
from enum import StrEnum
from functools import lru_cache
from pathlib import Path
from types import MappingProxyType
from typing import TypeVar


class EvaluatorMatrixError(ValueError):
    """A case spec or registry violates the evaluator matrix."""


class EvaluatorClass(StrEnum):
    """Evaluator classes, cheapest first. ``rank`` is the ladder order."""

    DETERMINISTIC = "deterministic"
    REFERENCE = "reference"
    LLM_JUDGE = "llm_judge"
    HUMAN = "human"

    @property
    def rank(self) -> int:
        return _EVALUATOR_RANK[self]


_EVALUATOR_RANK: Mapping[EvaluatorClass, int] = MappingProxyType(
    {
        EvaluatorClass.DETERMINISTIC: 1,
        EvaluatorClass.REFERENCE: 2,
        EvaluatorClass.LLM_JUDGE: 3,
        EvaluatorClass.HUMAN: 4,
    }
)


class FailureMode(StrEnum):
    """Failure modes a benchmark case can declare."""

    STRUCTURAL_CONTRACT = "structural_contract"
    TRACE_ACTION_CLAIM = "trace_action_claim"
    LABELED_TARGET = "labeled_target"
    OPEN_ENDED_QUALITY = "open_ended_quality"
    POLICY_AMBIGUITY = "policy_ambiguity"


class EscalationCondition(StrEnum):
    """Run-time signals that can escalate a case to a heavier evaluator."""

    JUDGE_SCORE_VARIANCE_ABOVE_BAND = "judge_score_variance_above_band"
    POLICY_AMBIGUITY_DETECTED = "policy_ambiguity_detected"
    JUDGE_VALIDATOR_DISAGREEMENT = "judge_validator_disagreement"
    HIGH_RISK_SLICE = "high_risk_slice"


@dataclass(frozen=True)
class EscalationSignals:
    """Per-case run-time signals an escalation rule can read.

    ``judge_score_variance`` is None when no judge ran or variance was
    not measured; an unmeasured signal never triggers an escalation,
    and the evaluated condition is still recorded in the result.
    """

    judge_score_variance: float | None = None
    policy_ambiguity: bool = False
    judge_validator_disagreement: bool = False
    high_risk: bool = False

    def __post_init__(self) -> None:
        variance = self.judge_score_variance
        if variance is not None:
            if isinstance(variance, bool) or not isinstance(variance, (int, float)):
                raise TypeError(
                    f"Invalid judge_score_variance {variance!r}: expected a number"
                )
            if not math.isfinite(variance) or variance < 0:
                raise ValueError(
                    f"Invalid judge_score_variance {variance!r}: "
                    "expected a finite number >= 0"
                )


@dataclass(frozen=True)
class EscalationRule:
    """One escalation condition and the evaluator it escalates to."""

    condition: EscalationCondition
    escalate_to: EvaluatorClass
    threshold: float | None = None


@dataclass(frozen=True)
class MatrixEntry:
    """The matrix row for one failure mode."""

    failure_mode: FailureMode
    evaluator: EvaluatorClass
    escalations: tuple[EscalationRule, ...] = ()


@dataclass(frozen=True)
class CaseEvaluatorVerdict:
    """How one case's declared evaluator stands against the matrix."""

    failure_mode: FailureMode
    prescribed: EvaluatorClass
    assigned: EvaluatorClass
    justified_override: bool


@dataclass(frozen=True)
class EscalationOutcome:
    """Escalation conditions evaluated for one case, and what fired."""

    evaluated: tuple[EscalationCondition, ...]
    triggered: tuple[EscalationRule, ...]
    escalate_to: EvaluatorClass | None


@dataclass(frozen=True)
class EvaluatorMatrix:
    """A complete failure-mode registry: every mode, exactly one row."""

    version: int
    entries: Mapping[FailureMode, MatrixEntry] = field(default_factory=dict)

    def __post_init__(self) -> None:
        missing = [mode.value for mode in FailureMode if mode not in self.entries]
        if missing:
            raise EvaluatorMatrixError(
                f"Evaluator matrix is incomplete: no entry for {missing}"
            )
        for mode, entry in self.entries.items():
            if entry.failure_mode is not mode:
                raise EvaluatorMatrixError(
                    f"Evaluator matrix entry keyed {mode.value!r} carries "
                    f"failure_mode {entry.failure_mode.value!r}"
                )
            seen: set[EscalationCondition] = set()
            for rule in entry.escalations:
                if rule.condition in seen:
                    raise EvaluatorMatrixError(
                        f"Duplicate escalation condition {rule.condition.value!r} "
                        f"for failure mode {mode.value!r}"
                    )
                seen.add(rule.condition)
                if rule.escalate_to.rank <= entry.evaluator.rank:
                    raise EvaluatorMatrixError(
                        f"Escalation for {mode.value!r} on "
                        f"{rule.condition.value!r} goes to "
                        f"{rule.escalate_to.value!r}, which is not heavier "
                        f"than the prescribed {entry.evaluator.value!r}"
                    )
                needs_threshold = (
                    rule.condition
                    is EscalationCondition.JUDGE_SCORE_VARIANCE_ABOVE_BAND
                )
                if needs_threshold and rule.threshold is None:
                    raise EvaluatorMatrixError(
                        f"Escalation {rule.condition.value!r} for "
                        f"{mode.value!r} needs a threshold band"
                    )
                if not needs_threshold and rule.threshold is not None:
                    raise EvaluatorMatrixError(
                        f"Escalation {rule.condition.value!r} for "
                        f"{mode.value!r} takes no threshold"
                    )
                if rule.threshold is not None and (
                    not math.isfinite(rule.threshold) or rule.threshold < 0
                ):
                    raise EvaluatorMatrixError(
                        f"Invalid escalation threshold {rule.threshold!r} "
                        f"for {mode.value!r}: expected a finite number >= 0"
                    )

    def entry_for(self, failure_mode: FailureMode) -> MatrixEntry:
        return self.entries[failure_mode]

    def validate_not_weaker_than(self, floor: EvaluatorMatrix) -> None:
        """Refuse a registry that weakens the shipped matrix in any way.

        A suite may carry its own registry only to be stricter:
        prescribed evaluators must match the shipped matrix exactly
        (a heavier prescription would legitimize a heavier evaluator
        without the justification the gate exists to demand, and a
        lighter one cannot reliably detect the failure), every shipped
        escalation condition must still be present, escalating to at
        least as heavy an evaluator, with a variance band no wider
        than shipped. Added conditions and heavier targets are
        allowed; removed or softened ones are not.
        """
        for mode in FailureMode:
            mine = self.entry_for(mode)
            shipped = floor.entry_for(mode)
            if mine.evaluator is not shipped.evaluator:
                raise EvaluatorMatrixError(
                    f"Evaluator matrix prescribes {mine.evaluator.value!r} "
                    f"for failure mode {mode.value!r}, but the shipped "
                    f"matrix prescribes {shipped.evaluator.value!r}: a "
                    "local registry may not redefine the cheapest "
                    "reliable evaluator"
                )
            my_rules = {rule.condition: rule for rule in mine.escalations}
            for shipped_rule in shipped.escalations:
                my_rule = my_rules.get(shipped_rule.condition)
                if my_rule is None:
                    raise EvaluatorMatrixError(
                        f"Evaluator matrix drops the shipped escalation "
                        f"{shipped_rule.condition.value!r} for failure "
                        f"mode {mode.value!r}: a local registry may add "
                        "escalations, never remove them"
                    )
                if my_rule.escalate_to.rank < shipped_rule.escalate_to.rank:
                    raise EvaluatorMatrixError(
                        f"Evaluator matrix escalates {mode.value!r} on "
                        f"{shipped_rule.condition.value!r} to "
                        f"{my_rule.escalate_to.value!r}, lighter than "
                        f"the shipped {shipped_rule.escalate_to.value!r}"
                    )
                if (
                    shipped_rule.threshold is not None
                    and my_rule.threshold is not None
                    and my_rule.threshold > shipped_rule.threshold
                ):
                    raise EvaluatorMatrixError(
                        f"Evaluator matrix widens the "
                        f"{shipped_rule.condition.value!r} band for "
                        f"{mode.value!r} to {my_rule.threshold}, above "
                        f"the shipped {shipped_rule.threshold}: a wider "
                        "band escalates less often"
                    )

    def validate_case(
        self,
        case_id: str,
        failure_mode: FailureMode | None,
        evaluator: EvaluatorClass | None,
        justification: str | None,
    ) -> CaseEvaluatorVerdict | None:
        """Check one case spec against the matrix.

        Returns None for a case that declares neither field (legacy
        suites); the caller decides whether that is allowed. Raises
        EvaluatorMatrixError on any violation.
        """
        if failure_mode is None:
            if evaluator is not None:
                raise EvaluatorMatrixError(
                    f"Case {case_id!r} declares evaluator "
                    f"{evaluator.value!r} without a failure_mode: the "
                    "choice has no matrix row to check against"
                )
            return None
        entry = self.entry_for(failure_mode)
        assigned = evaluator if evaluator is not None else entry.evaluator
        if assigned.rank < entry.evaluator.rank:
            raise EvaluatorMatrixError(
                f"Case {case_id!r} assigns evaluator {assigned.value!r} "
                f"to failure mode {failure_mode.value!r}, but the matrix "
                f"prescribes {entry.evaluator.value!r}: a lighter "
                "evaluator cannot reliably detect this failure"
            )
        justified = False
        if assigned.rank > entry.evaluator.rank:
            if justification is None or not justification.strip():
                raise EvaluatorMatrixError(
                    f"Case {case_id!r} assigns evaluator "
                    f"{assigned.value!r} to failure mode "
                    f"{failure_mode.value!r}, heavier than the prescribed "
                    f"{entry.evaluator.value!r}, without an "
                    "evaluator_justification"
                )
            justified = True
        return CaseEvaluatorVerdict(
            failure_mode=failure_mode,
            prescribed=entry.evaluator,
            assigned=assigned,
            justified_override=justified,
        )

    def evaluate_escalations(
        self, failure_mode: FailureMode, signals: EscalationSignals
    ) -> EscalationOutcome:
        """Evaluate one case's escalation conditions against signals."""
        entry = self.entry_for(failure_mode)
        triggered = tuple(
            rule for rule in entry.escalations if _condition_fires(rule, signals)
        )
        escalate_to: EvaluatorClass | None = None
        for rule in triggered:
            if escalate_to is None or rule.escalate_to.rank > escalate_to.rank:
                escalate_to = rule.escalate_to
        return EscalationOutcome(
            evaluated=tuple(rule.condition for rule in entry.escalations),
            triggered=triggered,
            escalate_to=escalate_to,
        )


def _condition_fires(rule: EscalationRule, signals: EscalationSignals) -> bool:
    if rule.condition is EscalationCondition.JUDGE_SCORE_VARIANCE_ABOVE_BAND:
        variance = signals.judge_score_variance
        threshold = rule.threshold
        if variance is None or threshold is None:
            return False
        return variance > threshold
    if rule.condition is EscalationCondition.POLICY_AMBIGUITY_DETECTED:
        return signals.policy_ambiguity
    if rule.condition is EscalationCondition.JUDGE_VALIDATOR_DISAGREEMENT:
        return signals.judge_validator_disagreement
    return signals.high_risk


# --- Registry parsing: parse into typed values at the boundary. ---


def _as_mapping(value: object, what: str) -> dict[str, object]:
    if not isinstance(value, dict):
        raise EvaluatorMatrixError(
            f"Invalid {what}: expected a mapping, got {type(value).__name__}"
        )
    result: dict[str, object] = {}
    for key, item in value.items():
        if not isinstance(key, str):
            raise EvaluatorMatrixError(f"Invalid {what}: key {key!r} is not a string")
        result[key] = item
    return result


def _reject_unknown_keys(
    mapping: Mapping[str, object], allowed: frozenset[str], what: str
) -> None:
    unknown = sorted(set(mapping) - allowed)
    if unknown:
        raise EvaluatorMatrixError(
            f"Invalid {what}: unknown key(s) {unknown}, "
            f"expected only {sorted(allowed)}"
        )


_EnumT = TypeVar("_EnumT", bound=StrEnum)


def _parse_enum(
    value: object, enum_type: type[_EnumT], what: str
) -> _EnumT:
    if not isinstance(value, str):
        raise EvaluatorMatrixError(
            f"Invalid {what} {value!r}: expected one of "
            f"{[member.value for member in enum_type]}"
        )
    try:
        return enum_type(value)
    except ValueError:
        raise EvaluatorMatrixError(
            f"Invalid {what} {value!r}: expected one of "
            f"{[member.value for member in enum_type]}"
        ) from None


def _parse_threshold(value: object, what: str) -> float | None:
    if value is None:
        return None
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise EvaluatorMatrixError(
            f"Invalid threshold {value!r} in {what}: expected a number"
        )
    return float(value)


def _parse_rule(value: object, what: str) -> EscalationRule:
    mapping = _as_mapping(value, what)
    _reject_unknown_keys(
        mapping, frozenset({"condition", "escalate_to", "threshold"}), what
    )
    return EscalationRule(
        condition=_parse_enum(
            mapping.get("condition"), EscalationCondition, f"{what} condition"
        ),
        escalate_to=_parse_enum(
            mapping.get("escalate_to"), EvaluatorClass, f"{what} escalate_to"
        ),
        threshold=_parse_threshold(mapping.get("threshold"), what),
    )


def matrix_from_mapping(data: object) -> EvaluatorMatrix:
    """Parse a registry document (already-loaded YAML) into a matrix."""
    mapping = _as_mapping(data, "evaluator matrix")
    _reject_unknown_keys(mapping, frozenset({"version", "entries"}), "evaluator matrix")
    version = mapping.get("version")
    if isinstance(version, bool) or not isinstance(version, int) or version < 1:
        raise EvaluatorMatrixError(
            f"Invalid evaluator matrix version {version!r}: expected an integer >= 1"
        )
    raw_entries = mapping.get("entries")
    if not isinstance(raw_entries, list):
        raise EvaluatorMatrixError(
            "Invalid evaluator matrix: entries must be a list of rows"
        )
    entries: dict[FailureMode, MatrixEntry] = {}
    for index, raw_entry in enumerate(raw_entries):
        what = f"evaluator matrix entry {index}"
        entry_mapping = _as_mapping(raw_entry, what)
        _reject_unknown_keys(
            entry_mapping,
            frozenset({"failure_mode", "evaluator", "escalations"}),
            what,
        )
        failure_mode = _parse_enum(
            entry_mapping.get("failure_mode"), FailureMode, f"{what} failure_mode"
        )
        if failure_mode in entries:
            raise EvaluatorMatrixError(
                f"Duplicate evaluator matrix entry for "
                f"failure mode {failure_mode.value!r}"
            )
        raw_rules = entry_mapping.get("escalations", [])
        if not isinstance(raw_rules, list):
            raise EvaluatorMatrixError(
                f"Invalid {what}: escalations must be a list"
            )
        entries[failure_mode] = MatrixEntry(
            failure_mode=failure_mode,
            evaluator=_parse_enum(
                entry_mapping.get("evaluator"), EvaluatorClass, f"{what} evaluator"
            ),
            escalations=tuple(
                _parse_rule(rule, f"{what} escalation {rule_index}")
                for rule_index, rule in enumerate(raw_rules)
            ),
        )
    return EvaluatorMatrix(version=version, entries=MappingProxyType(entries))


def load_evaluator_matrix(path: str | Path) -> EvaluatorMatrix:
    """Load a registry YAML file into a typed matrix."""
    import yaml

    with open(path, encoding="utf-8") as handle:
        data: object = yaml.safe_load(handle)
    return matrix_from_mapping(data)


@lru_cache(maxsize=1)
def default_evaluator_matrix() -> EvaluatorMatrix:
    """The registry shipped with the harness (evaluator_matrix.yaml)."""
    return load_evaluator_matrix(Path(__file__).with_name("evaluator_matrix.yaml"))
