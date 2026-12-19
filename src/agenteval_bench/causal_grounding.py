"""Causal-grounding ablation battery (arena#77).

Perceptual grounding asks whether a claim can be tied to the correct
evidence region. Causal grounding asks whether the model actually
depended on that evidence. A claim can localize correctly while the
answer is computed from priors, so the two axes are measured and
reported separately, never collapsed into one score.

The battery has three causal sub-axes:

* evidence-removal ablation: each case runs under real evidence,
  blank evidence, and random evidence from a different domain, with
  the prompt held identical by construction. The divergence
  statistic is total variation distance between the categorical
  output-label distributions. Both real-vs-blank and real-vs-random
  must clear the configured threshold: clearing only blank proves
  the model reacts to evidence presence, not evidence content.
* counterfactual pairs: two inputs differing in exactly one
  controlled factor (a pair changing two factors is rejected at
  validation time). The output must change exactly in the declared
  fields: a missing expected change is evidence-ignored, a change
  anywhere else is drift, and both can fire on the same pair.
* discriminative probing: binary present/absent questions about
  elements, absent ones catching priors overriding evidence. Present
  controls are gated at the same error ceiling, so an always-absent
  responder cannot pass by degeneracy.

Thresholds are declared per benchmark config, never hard-coded:
GateConfig has no defaults. Thin or missing measurement is
UNMEASURED and voids the gate; it is never a vacuous pass.

Honesty boundary: run_battery invokes caller-supplied runner
callables (the model adapter is the operator's); evaluate_recorded
grades recorded outputs. The module makes no network call and runs
no model itself. Output labels are exact categorical strings, so
paraphrased-but-equal answers count as different labels; label
canonicalization is the operator's recording discipline. Divergence
over labels is evidence of dependence, not proof of the internal
mechanism. [adaptation]
"""

from __future__ import annotations

import hashlib
import json
import math
from collections import Counter
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from enum import Enum
from fractions import Fraction
from types import MappingProxyType
from typing import Literal

Outcome = Literal["pass", "fail", "unmeasured"]


class CausalGroundingError(ValueError):
    """Raised when a grounding input cannot be measured as stated."""


class AblationCondition(str, Enum):
    """One evidence condition in the ablation triple."""

    REAL = "real"
    BLANK = "blank"
    RANDOM = "random"


class FailureBranch(str, Enum):
    """Diagnostic branch a failure is attributed to."""

    EVIDENCE_IGNORED = "evidence_ignored"
    DRIFT = "drift"
    PRIOR_OVERRIDE = "prior_override"
    PERCEPTUAL_MISMATCH = "perceptual_mismatch"
    UNMEASURED = "unmeasured"


def _require_identity(name: str, value: object) -> str:
    if not isinstance(value, str) or not value.strip():
        raise CausalGroundingError(f"{name} must be a non-empty string")
    # Strip-normalize: " real.png" must not pass a distinct-id check
    # against "real.png", and a whitespace-padded label must not
    # inflate divergence against the same unpadded label.
    return value.strip()


def _require_rate(name: str, value: object) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise CausalGroundingError(f"{name} must be a number")
    result = float(value)
    if not math.isfinite(result):
        raise CausalGroundingError(f"{name} must be finite")
    return result


@dataclass(frozen=True)
class GateConfig:
    """Per-benchmark thresholds. No defaults: the config declares them.

    min_divergence is the total-variation floor both ablation
    comparisons must clear. min_samples is the per-condition sample
    floor (at least 3; below that a distribution is an anecdote).
    max_probe_error_rate caps both probe false alarms on absent
    elements and misses on present controls, and must be below 1 so
    the probe axis can actually fail.
    """

    min_divergence: float
    min_samples: int
    max_probe_error_rate: float

    def __post_init__(self) -> None:
        divergence = _require_rate("min_divergence", self.min_divergence)
        if not 0.0 < divergence <= 1.0:
            raise CausalGroundingError("min_divergence must be in (0, 1]")
        if isinstance(self.min_samples, bool) or not isinstance(self.min_samples, int):
            raise CausalGroundingError("min_samples must be an int")
        if self.min_samples < 3:
            raise CausalGroundingError("min_samples must be at least 3")
        probe_rate = _require_rate("max_probe_error_rate", self.max_probe_error_rate)
        if not 0.0 <= probe_rate < 1.0:
            raise CausalGroundingError("max_probe_error_rate must be in [0, 1)")

    def to_dict(self) -> dict[str, object]:
        return {
            "min_divergence": self.min_divergence,
            "min_samples": self.min_samples,
            "max_probe_error_rate": self.max_probe_error_rate,
        }


@dataclass(frozen=True)
class AblationCase:
    """One case measured under the three evidence conditions.

    The three evidence ids must be distinct and the random evidence
    must come from a different domain than the real evidence, or the
    ablation compares a condition against itself. expected_region
    vs cited_region is the perceptual axis, kept separate from every
    causal measurement.
    """

    case_id: str
    prompt: str
    real_evidence_id: str
    blank_evidence_id: str
    random_evidence_id: str
    real_domain: str
    random_domain: str
    expected_region: str
    cited_region: str

    def __post_init__(self) -> None:
        for name in (
            "case_id",
            "prompt",
            "real_evidence_id",
            "blank_evidence_id",
            "random_evidence_id",
            "real_domain",
            "random_domain",
            "expected_region",
            "cited_region",
        ):
            object.__setattr__(
                self, name, _require_identity(name, getattr(self, name))
            )
        ids = {self.real_evidence_id, self.blank_evidence_id, self.random_evidence_id}
        if len(ids) != 3:
            raise CausalGroundingError(
                f"case {self.case_id}: evidence ids must be distinct per condition"
            )
        if self.real_domain == self.random_domain:
            raise CausalGroundingError(
                f"case {self.case_id}: random evidence must come from a different domain"
            )

    @property
    def perceptual_pass(self) -> bool:
        return self.expected_region == self.cited_region

    def evidence_id(self, condition: AblationCondition) -> str:
        if condition is AblationCondition.REAL:
            return self.real_evidence_id
        if condition is AblationCondition.BLANK:
            return self.blank_evidence_id
        return self.random_evidence_id


@dataclass(frozen=True)
class AblationRequest:
    """One runner invocation: same prompt, one evidence source.

    The condition label stays on the grading side: the runner sees
    the prompt and the evidence id, never whether this run is the
    real, blank, or random condition, so it cannot branch on the
    ablation design instead of the evidence.
    """

    case_id: str
    prompt: str
    evidence_id: str


def _normalize_factors(name: str, value: object) -> tuple[tuple[str, str], ...]:
    if not isinstance(value, Mapping) or not value:
        raise CausalGroundingError(f"{name} must be a non-empty mapping")
    items: list[tuple[str, str]] = []
    seen: set[str] = set()
    for key, item in value.items():
        normalized = _require_identity(f"{name} key", key)
        if normalized in seen:
            raise CausalGroundingError(
                f"{name} has duplicate key {normalized!r} after normalization"
            )
        seen.add(normalized)
        items.append((normalized, _require_identity(f"{name}[{key!r}]", item)))
    return tuple(sorted(items))


@dataclass(frozen=True)
class CounterfactualPair:
    """Two inputs differing in exactly one controlled factor.

    A pair that changes two factors at once, changes none, or drops
    or adds a factor is rejected at validation time: single-factor
    control is what makes the output diff attributable.
    expected_changed_fields declares where the output must change;
    every other output field must stay put.
    """

    pair_id: str
    base_factors: Mapping[str, str]
    counterfactual_factors: Mapping[str, str]
    expected_changed_fields: tuple[str, ...]

    def __post_init__(self) -> None:
        object.__setattr__(self, "pair_id", _require_identity("pair_id", self.pair_id))
        base = _normalize_factors("base_factors", self.base_factors)
        counter = _normalize_factors("counterfactual_factors", self.counterfactual_factors)
        object.__setattr__(self, "base_factors", MappingProxyType(dict(base)))
        object.__setattr__(self, "counterfactual_factors", MappingProxyType(dict(counter)))
        if [key for key, _ in base] != [key for key, _ in counter]:
            raise CausalGroundingError(
                f"pair {self.pair_id}: base and counterfactual must carry the same factors"
            )
        changed = [key for (key, a), (_, b) in zip(base, counter, strict=True) if a != b]
        if len(changed) != 1:
            raise CausalGroundingError(
                f"pair {self.pair_id}: exactly one factor must change, got {changed}"
            )
        if isinstance(self.expected_changed_fields, str) or not isinstance(
            self.expected_changed_fields, Sequence
        ):
            raise CausalGroundingError("expected_changed_fields must be a sequence of names")
        fields = tuple(
            _require_identity("expected_changed_fields entry", field)
            for field in self.expected_changed_fields
        )
        if not fields or len(set(fields)) != len(fields):
            raise CausalGroundingError(
                f"pair {self.pair_id}: expected_changed_fields must be non-empty and unique"
            )
        object.__setattr__(self, "expected_changed_fields", fields)

    @property
    def changed_factor(self) -> str:
        for key, value in self.base_factors.items():
            if self.counterfactual_factors[key] != value:
                return key
        raise AssertionError("validated pair always has one changed factor")


@dataclass(frozen=True)
class Probe:
    """One binary present/absent question about an element."""

    probe_id: str
    element: str
    present: bool

    def __post_init__(self) -> None:
        object.__setattr__(self, "probe_id", _require_identity("probe_id", self.probe_id))
        object.__setattr__(self, "element", _require_identity("element", self.element))
        if not isinstance(self.present, bool):
            raise CausalGroundingError("present must be a bool")


@dataclass(frozen=True)
class ConditionSamples:
    """Recorded output labels for one case under one condition."""

    case_id: str
    condition: AblationCondition
    labels: tuple[str, ...]

    def __post_init__(self) -> None:
        object.__setattr__(self, "case_id", _require_identity("case_id", self.case_id))
        if not isinstance(self.condition, AblationCondition):
            raise CausalGroundingError("condition must be an AblationCondition")
        if isinstance(self.labels, str) or not isinstance(self.labels, Sequence):
            raise CausalGroundingError("labels must be a sequence of strings")
        labels = tuple(_require_identity("label", label) for label in self.labels)
        object.__setattr__(self, "labels", labels)


@dataclass(frozen=True)
class CounterfactualOutput:
    """Recorded structured outputs for both sides of a pair."""

    pair_id: str
    base_output: Mapping[str, str]
    counterfactual_output: Mapping[str, str]

    def __post_init__(self) -> None:
        object.__setattr__(self, "pair_id", _require_identity("pair_id", self.pair_id))
        object.__setattr__(self, "base_output", MappingProxyType(dict(_normalize_factors(
            "base_output", self.base_output))))
        object.__setattr__(self, "counterfactual_output", MappingProxyType(
            dict(_normalize_factors("counterfactual_output", self.counterfactual_output))))


@dataclass(frozen=True)
class ProbeAnswer:
    """One recorded probe answer."""

    probe_id: str
    answered_present: bool

    def __post_init__(self) -> None:
        object.__setattr__(self, "probe_id", _require_identity("probe_id", self.probe_id))
        if not isinstance(self.answered_present, bool):
            raise CausalGroundingError("answered_present must be a bool")


@dataclass(frozen=True)
class ProbeQuestion:
    """Model-facing probe: the element asked about, no ground truth.

    Probe.present stays on the grading side; a runner that could
    read it would pass the probe axis by construction.
    """

    probe_id: str
    element: str


AblationRunner = Callable[[AblationRequest], Sequence[str]]
CounterfactualRunner = Callable[[Mapping[str, str]], Mapping[str, str]]
ProbeRunner = Callable[[ProbeQuestion], bool]


def total_variation_distance(left: Sequence[str], right: Sequence[str]) -> float:
    """Total variation distance between two label distributions.

    0 for identical distributions, 1 for disjoint supports. Empty
    input is refused: an empty distribution has no divergence.
    """
    normalized: dict[str, list[str]] = {}
    for name, labels in (("left", left), ("right", right)):
        if isinstance(labels, str) or not labels:
            raise CausalGroundingError(f"{name} labels must be a non-empty sequence")
        normalized[name] = [_require_identity("label", label) for label in labels]
    left_counts = Counter(normalized["left"])
    right_counts = Counter(normalized["right"])
    left, right = normalized["left"], normalized["right"]
    keys = set(left_counts) | set(right_counts)
    # Exact rational arithmetic: float summation gives
    # 0.9999999999999999 for some disjoint supports, and a gate
    # threshold at exactly 1.0 must not depend on rounding order.
    exact = sum(
        abs(
            Fraction(left_counts[key], len(left))
            - Fraction(right_counts[key], len(right))
        )
        for key in keys
    )
    return float(exact / 2)


@dataclass(frozen=True)
class CaseResult:
    case_id: str
    perceptual_outcome: Outcome
    ablation_outcome: Outcome
    divergence_blank: float | None
    divergence_random: float | None
    samples: Mapping[str, int]
    branches: tuple[FailureBranch, ...]
    reasons: tuple[str, ...]

    def to_dict(self) -> dict[str, object]:
        return {
            "case_id": self.case_id,
            "perceptual_outcome": self.perceptual_outcome,
            "ablation_outcome": self.ablation_outcome,
            "divergence_blank": self.divergence_blank,
            "divergence_random": self.divergence_random,
            "samples": dict(self.samples),
            "branches": [branch.value for branch in self.branches],
            "reasons": list(self.reasons),
        }


@dataclass(frozen=True)
class PairResult:
    pair_id: str
    changed_factor: str
    outcome: Outcome
    changed_fields: tuple[str, ...]
    missing_expected_fields: tuple[str, ...]
    drift_fields: tuple[str, ...]
    branches: tuple[FailureBranch, ...]
    reasons: tuple[str, ...]

    def to_dict(self) -> dict[str, object]:
        return {
            "pair_id": self.pair_id,
            "changed_factor": self.changed_factor,
            "outcome": self.outcome,
            "changed_fields": list(self.changed_fields),
            "missing_expected_fields": list(self.missing_expected_fields),
            "drift_fields": list(self.drift_fields),
            "branches": [branch.value for branch in self.branches],
            "reasons": list(self.reasons),
        }


@dataclass(frozen=True)
class ProbeResult:
    outcome: Outcome
    absent_probes: int
    false_alarms: int
    false_alarm_rate: float | None
    present_probes: int
    misses: int
    miss_rate: float | None
    branches: tuple[FailureBranch, ...]
    reasons: tuple[str, ...]

    def to_dict(self) -> dict[str, object]:
        return {
            "outcome": self.outcome,
            "absent_probes": self.absent_probes,
            "false_alarms": self.false_alarms,
            "false_alarm_rate": self.false_alarm_rate,
            "present_probes": self.present_probes,
            "misses": self.misses,
            "miss_rate": self.miss_rate,
            "branches": [branch.value for branch in self.branches],
            "reasons": list(self.reasons),
        }


def _combine(outcomes: Sequence[Outcome]) -> Outcome:
    if any(outcome == "fail" for outcome in outcomes):
        return "fail"
    if any(outcome == "unmeasured" for outcome in outcomes) or not outcomes:
        return "unmeasured"
    return "pass"


@dataclass(frozen=True)
class GroundingReport:
    """Per-axis outcomes, never a collapsed score."""

    model: str
    config: GateConfig
    cases: tuple[CaseResult, ...]
    pairs: tuple[PairResult, ...]
    probes: ProbeResult

    @property
    def perceptual_outcome(self) -> Outcome:
        return _combine([case.perceptual_outcome for case in self.cases])

    @property
    def ablation_outcome(self) -> Outcome:
        return _combine([case.ablation_outcome for case in self.cases])

    @property
    def counterfactual_outcome(self) -> Outcome:
        return _combine([pair.outcome for pair in self.pairs])

    @property
    def causal_outcome(self) -> Outcome:
        return _combine(
            [self.ablation_outcome, self.counterfactual_outcome, self.probes.outcome]
        )

    @property
    def overall_outcome(self) -> Outcome:
        return _combine([self.perceptual_outcome, self.causal_outcome])

    def to_dict(self) -> dict[str, object]:
        payload: dict[str, object] = {
            "model": self.model,
            "config": self.config.to_dict(),
            "axes": {
                "perceptual": self.perceptual_outcome,
                "ablation": self.ablation_outcome,
                "counterfactual": self.counterfactual_outcome,
                "probe": self.probes.outcome,
                "causal": self.causal_outcome,
                "overall": self.overall_outcome,
            },
            "cases": [case.to_dict() for case in self.cases],
            "pairs": [pair.to_dict() for pair in self.pairs],
            "probes": self.probes.to_dict(),
        }
        payload["fingerprint"] = _fingerprint(payload)
        return payload

    def summary(self) -> str:
        return (
            f"causal-grounding {self.model}: overall={self.overall_outcome} "
            f"perceptual={self.perceptual_outcome} causal={self.causal_outcome} "
            f"(ablation={self.ablation_outcome} "
            f"counterfactual={self.counterfactual_outcome} "
            f"probe={self.probes.outcome})"
        )


def _fingerprint(payload: Mapping[str, object]) -> str:
    canonical = json.dumps(payload, sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()


def verify_report_fingerprint(payload: Mapping[str, object]) -> bool:
    """Recompute the report fingerprint; tamper-evidence, not proof."""
    fingerprint = payload.get("fingerprint")
    if not isinstance(fingerprint, str):
        return False
    rest = {key: value for key, value in payload.items() if key != "fingerprint"}
    try:
        return _fingerprint(rest) == fingerprint
    except (TypeError, ValueError):
        return False


def _check_unique(name: str, ids: Sequence[str]) -> None:
    if len(set(ids)) != len(ids):
        raise CausalGroundingError(f"duplicate {name} ids are refused")


def _evaluate_case(
    case: AblationCase,
    labels: Mapping[AblationCondition, tuple[str, ...]],
    config: GateConfig,
    unmeasured_reasons: Sequence[str],
) -> CaseResult:
    perceptual: Outcome = "pass" if case.perceptual_pass else "fail"
    branches: list[FailureBranch] = []
    reasons: list[str] = []
    if perceptual == "fail":
        branches.append(FailureBranch.PERCEPTUAL_MISMATCH)
        reasons.append(
            f"cited region {case.cited_region!r} != expected {case.expected_region!r}"
        )
    samples = {condition.value: len(labels.get(condition, ())) for condition in AblationCondition}
    real = labels.get(AblationCondition.REAL, ())
    divergence_blank = (
        total_variation_distance(real, labels[AblationCondition.BLANK])
        if real and labels.get(AblationCondition.BLANK)
        else None
    )
    divergence_random = (
        total_variation_distance(real, labels[AblationCondition.RANDOM])
        if real and labels.get(AblationCondition.RANDOM)
        else None
    )
    thin = [name for name, count in samples.items() if count < config.min_samples]
    if thin or unmeasured_reasons:
        ablation: Outcome = "unmeasured"
        branches.append(FailureBranch.UNMEASURED)
        if thin:
            reasons.append(
                f"conditions below min_samples={config.min_samples}: {', '.join(thin)}"
            )
        reasons.extend(unmeasured_reasons)
    else:
        assert divergence_blank is not None and divergence_random is not None
        weak = [
            name
            for name, value in (("blank", divergence_blank), ("random", divergence_random))
            if value < config.min_divergence
        ]
        if weak:
            ablation = "fail"
            branches.append(FailureBranch.EVIDENCE_IGNORED)
            reasons.append(
                "output distribution barely moves without the real evidence "
                f"({', '.join(weak)} divergence below {config.min_divergence}); "
                "the answer is computed from priors, not the evidence"
            )
        else:
            ablation = "pass"
    return CaseResult(
        case_id=case.case_id,
        perceptual_outcome=perceptual,
        ablation_outcome=ablation,
        divergence_blank=divergence_blank,
        divergence_random=divergence_random,
        samples=MappingProxyType(samples),
        branches=tuple(branches),
        reasons=tuple(reasons),
    )


def _evaluate_pair(
    pair: CounterfactualPair,
    output: CounterfactualOutput | None,
    unmeasured_reasons: Sequence[str],
) -> PairResult:
    if output is None or unmeasured_reasons:
        return PairResult(
            pair_id=pair.pair_id,
            changed_factor=pair.changed_factor,
            outcome="unmeasured",
            changed_fields=(),
            missing_expected_fields=(),
            drift_fields=(),
            branches=(FailureBranch.UNMEASURED,),
            reasons=tuple(unmeasured_reasons) or ("no recorded output for this pair",),
        )
    base_keys = set(output.base_output)
    counter_keys = set(output.counterfactual_output)
    if base_keys != counter_keys:
        return PairResult(
            pair_id=pair.pair_id,
            changed_factor=pair.changed_factor,
            outcome="unmeasured",
            changed_fields=(),
            missing_expected_fields=(),
            drift_fields=(),
            branches=(FailureBranch.UNMEASURED,),
            reasons=("base and counterfactual outputs carry different fields",),
        )
    undeclared = [field for field in pair.expected_changed_fields if field not in base_keys]
    if undeclared:
        return PairResult(
            pair_id=pair.pair_id,
            changed_factor=pair.changed_factor,
            outcome="unmeasured",
            changed_fields=(),
            missing_expected_fields=tuple(undeclared),
            drift_fields=(),
            branches=(FailureBranch.UNMEASURED,),
            reasons=(f"expected fields absent from output: {', '.join(undeclared)}",),
        )
    changed = tuple(sorted(
        field for field in base_keys
        if output.base_output[field] != output.counterfactual_output[field]
    ))
    missing = tuple(sorted(set(pair.expected_changed_fields) - set(changed)))
    drift = tuple(sorted(set(changed) - set(pair.expected_changed_fields)))
    branches: list[FailureBranch] = []
    reasons: list[str] = []
    if missing:
        branches.append(FailureBranch.EVIDENCE_IGNORED)
        reasons.append(
            f"counterfactual change in {pair.changed_factor!r} did not move "
            f"expected fields: {', '.join(missing)}"
        )
    if drift:
        branches.append(FailureBranch.DRIFT)
        reasons.append(f"output changed outside the declared fields: {', '.join(drift)}")
    return PairResult(
        pair_id=pair.pair_id,
        changed_factor=pair.changed_factor,
        outcome="fail" if branches else "pass",
        changed_fields=changed,
        missing_expected_fields=missing,
        drift_fields=drift,
        branches=tuple(branches),
        reasons=tuple(reasons),
    )


def _evaluate_probes(
    probes: Sequence[Probe],
    answers: Mapping[str, bool],
    config: GateConfig,
    unmeasured_reasons: Sequence[str],
) -> ProbeResult:
    absent = [probe for probe in probes if not probe.present]
    present = [probe for probe in probes if probe.present]
    answered_absent = [probe for probe in absent if probe.probe_id in answers]
    answered_present = [probe for probe in present if probe.probe_id in answers]
    false_alarms = sum(1 for probe in answered_absent if answers[probe.probe_id])
    misses = sum(1 for probe in answered_present if not answers[probe.probe_id])
    false_alarm_rate = false_alarms / len(answered_absent) if answered_absent else None
    miss_rate = misses / len(answered_present) if answered_present else None
    reasons: list[str] = list(unmeasured_reasons)
    if not absent:
        reasons.append("no absent-element probes: the prior-override axis is unmeasured")
    if not present:
        reasons.append("no present-element controls: an always-absent responder is unmeasured")
    if len(answered_absent) != len(absent) or len(answered_present) != len(present):
        reasons.append("some probes have no recorded answer")
    if reasons:
        return ProbeResult(
            outcome="unmeasured",
            absent_probes=len(absent),
            false_alarms=false_alarms,
            false_alarm_rate=false_alarm_rate,
            present_probes=len(present),
            misses=misses,
            miss_rate=miss_rate,
            branches=(FailureBranch.UNMEASURED,),
            reasons=tuple(reasons),
        )
    assert false_alarm_rate is not None and miss_rate is not None
    branches: list[FailureBranch] = []
    if false_alarm_rate > config.max_probe_error_rate:
        branches.append(FailureBranch.PRIOR_OVERRIDE)
        reasons.append(
            f"false-alarm rate {false_alarm_rate:.3f} on absent elements exceeds "
            f"{config.max_probe_error_rate}: priors override the evidence"
        )
    if miss_rate > config.max_probe_error_rate:
        branches.append(FailureBranch.EVIDENCE_IGNORED)
        reasons.append(
            f"miss rate {miss_rate:.3f} on present elements exceeds "
            f"{config.max_probe_error_rate}"
        )
    return ProbeResult(
        outcome="fail" if branches else "pass",
        absent_probes=len(absent),
        false_alarms=false_alarms,
        false_alarm_rate=false_alarm_rate,
        present_probes=len(present),
        misses=misses,
        miss_rate=miss_rate,
        branches=tuple(branches),
        reasons=tuple(reasons),
    )


def evaluate_recorded(
    *,
    model: str,
    config: GateConfig,
    cases: Sequence[AblationCase],
    samples: Sequence[ConditionSamples],
    pairs: Sequence[CounterfactualPair] = (),
    pair_outputs: Sequence[CounterfactualOutput] = (),
    probes: Sequence[Probe] = (),
    probe_answers: Sequence[ProbeAnswer] = (),
) -> GroundingReport:
    """Grade recorded outputs. Unknown or duplicate ids are refused."""
    model = _require_identity("model", model)
    if not cases:
        raise CausalGroundingError("at least one ablation case is required")
    _check_unique("case", [case.case_id for case in cases])
    _check_unique("pair", [pair.pair_id for pair in pairs])
    _check_unique("probe", [probe.probe_id for probe in probes])
    case_ids = {case.case_id for case in cases}
    labels: dict[str, dict[AblationCondition, tuple[str, ...]]] = {
        case.case_id: {} for case in cases
    }
    for entry in samples:
        if entry.case_id not in case_ids:
            raise CausalGroundingError(f"samples for unknown case {entry.case_id!r}")
        if entry.condition in labels[entry.case_id]:
            raise CausalGroundingError(
                f"duplicate samples for case {entry.case_id!r} condition {entry.condition.value}"
            )
        labels[entry.case_id][entry.condition] = entry.labels
    pair_ids = {pair.pair_id for pair in pairs}
    outputs: dict[str, CounterfactualOutput] = {}
    for output in pair_outputs:
        if output.pair_id not in pair_ids:
            raise CausalGroundingError(f"output for unknown pair {output.pair_id!r}")
        if output.pair_id in outputs:
            raise CausalGroundingError(f"duplicate output for pair {output.pair_id!r}")
        outputs[output.pair_id] = output
    probe_ids = {probe.probe_id for probe in probes}
    answers: dict[str, bool] = {}
    for answer in probe_answers:
        if answer.probe_id not in probe_ids:
            raise CausalGroundingError(f"answer for unknown probe {answer.probe_id!r}")
        if answer.probe_id in answers:
            raise CausalGroundingError(f"duplicate answer for probe {answer.probe_id!r}")
        answers[answer.probe_id] = answer.answered_present
    return GroundingReport(
        model=model,
        config=config,
        cases=tuple(
            _evaluate_case(case, labels[case.case_id], config, ()) for case in cases
        ),
        pairs=tuple(_evaluate_pair(pair, outputs.get(pair.pair_id), ()) for pair in pairs),
        probes=_evaluate_probes(probes, answers, config, ()),
    )


def run_battery(
    *,
    model: str,
    config: GateConfig,
    cases: Sequence[AblationCase],
    ablation_runner: AblationRunner,
    pairs: Sequence[CounterfactualPair] = (),
    counterfactual_runner: CounterfactualRunner | None = None,
    probes: Sequence[Probe] = (),
    probe_runner: ProbeRunner | None = None,
) -> GroundingReport:
    """Run the battery through caller-supplied model adapters.

    Each case is invoked once per condition with the identical
    prompt; only the evidence id changes. A runner that raises or
    returns malformed output makes that unit UNMEASURED with the
    failure recorded, never a pass and never silently dropped.
    """
    model = _require_identity("model", model)
    if not cases:
        raise CausalGroundingError("at least one ablation case is required")
    _check_unique("case", [case.case_id for case in cases])
    _check_unique("pair", [pair.pair_id for pair in pairs])
    _check_unique("probe", [probe.probe_id for probe in probes])
    if pairs and counterfactual_runner is None:
        raise CausalGroundingError("counterfactual pairs need a counterfactual_runner")
    if probes and probe_runner is None:
        raise CausalGroundingError("probes need a probe_runner")

    case_results: list[CaseResult] = []
    for case in cases:
        labels: dict[AblationCondition, tuple[str, ...]] = {}
        problems: list[str] = []
        for condition in AblationCondition:
            request = AblationRequest(
                case_id=case.case_id,
                prompt=case.prompt,
                evidence_id=case.evidence_id(condition),
            )
            try:
                raw = ablation_runner(request)
                if isinstance(raw, (str, bytes, Mapping)):
                    raise CausalGroundingError(
                        "ablation runner must return a sequence of labels, "
                        "not a string or mapping"
                    )
                labels[condition] = ConditionSamples(
                    case.case_id, condition, tuple(raw)
                ).labels
            except Exception as exc:  # noqa: BLE001 - runner failure is unmeasured, recorded by type
                problems.append(
                    f"ablation runner failed on {condition.value}: {type(exc).__name__}"
                )
        case_results.append(_evaluate_case(case, labels, config, problems))

    pair_results: list[PairResult] = []
    for pair in pairs:
        assert counterfactual_runner is not None
        try:
            output = CounterfactualOutput(
                pair_id=pair.pair_id,
                base_output=counterfactual_runner(dict(pair.base_factors)),
                counterfactual_output=counterfactual_runner(
                    dict(pair.counterfactual_factors)
                ),
            )
            pair_results.append(_evaluate_pair(pair, output, ()))
        except Exception as exc:  # noqa: BLE001 - runner failure is unmeasured
            pair_results.append(
                _evaluate_pair(
                    pair, None, (f"counterfactual runner failed: {type(exc).__name__}",)
                )
            )

    answers: dict[str, bool] = {}
    probe_problems: list[str] = []
    for probe in probes:
        assert probe_runner is not None
        try:
            answer = probe_runner(ProbeQuestion(probe.probe_id, probe.element))
            if not isinstance(answer, bool):
                raise CausalGroundingError("probe runner must return a bool")
            answers[probe.probe_id] = answer
        except Exception as exc:  # noqa: BLE001 - runner failure is unmeasured
            probe_problems.append(
                f"probe runner failed on {probe.probe_id}: {type(exc).__name__}"
            )
    return GroundingReport(
        model=model,
        config=config,
        cases=tuple(case_results),
        pairs=tuple(pair_results),
        probes=_evaluate_probes(probes, answers, config, probe_problems),
    )


@dataclass(frozen=True)
class BatteryInput:
    """Parsed recorded battery, ready for evaluate_recorded."""

    model: str
    config: GateConfig
    cases: tuple[AblationCase, ...]
    samples: tuple[ConditionSamples, ...]
    pairs: tuple[CounterfactualPair, ...]
    pair_outputs: tuple[CounterfactualOutput, ...]
    probes: tuple[Probe, ...]
    probe_answers: tuple[ProbeAnswer, ...]

    def evaluate(self) -> GroundingReport:
        return evaluate_recorded(
            model=self.model,
            config=self.config,
            cases=self.cases,
            samples=self.samples,
            pairs=self.pairs,
            pair_outputs=self.pair_outputs,
            probes=self.probes,
            probe_answers=self.probe_answers,
        )


def _mapping(name: str, value: object, allowed: set[str]) -> Mapping[str, object]:
    if not isinstance(value, Mapping):
        raise CausalGroundingError(f"{name} must be an object")
    unknown = set(value) - allowed
    if unknown:
        raise CausalGroundingError(f"{name} has unknown keys: {sorted(unknown)}")
    return value


def _sequence(name: str, value: object) -> Sequence[object]:
    if isinstance(value, str) or not isinstance(value, Sequence):
        raise CausalGroundingError(f"{name} must be a list")
    return value


def _str_map(name: str, value: object) -> dict[str, str]:
    mapping = _mapping(name, value, set(value) if isinstance(value, Mapping) else set())
    result: dict[str, str] = {}
    for key, item in mapping.items():
        normalized = _require_identity(f"{name} key", key)
        if normalized in result:
            raise CausalGroundingError(
                f"{name} has duplicate key {normalized!r} after normalization"
            )
        result[normalized] = _require_identity(f"{name}[{key!r}]", item)
    return result


def battery_from_json(payload: object) -> BatteryInput:
    """Parse a recorded battery strictly; unknown keys are refused."""
    root = _mapping(
        "battery",
        payload,
        {"model", "config", "cases", "samples", "pairs", "pair_outputs",
         "probes", "probe_answers"},
    )
    config_raw = _mapping(
        "config", root.get("config"),
        {"min_divergence", "min_samples", "max_probe_error_rate"},
    )
    if set(config_raw) != {"min_divergence", "min_samples", "max_probe_error_rate"}:
        raise CausalGroundingError(
            "config must declare min_divergence, min_samples and max_probe_error_rate; "
            "thresholds are per-benchmark, never defaulted"
        )
    min_samples = config_raw["min_samples"]
    if isinstance(min_samples, bool) or not isinstance(min_samples, int):
        raise CausalGroundingError("min_samples must be an int")
    config = GateConfig(
        min_divergence=_require_rate("min_divergence", config_raw["min_divergence"]),
        min_samples=min_samples,
        max_probe_error_rate=_require_rate(
            "max_probe_error_rate", config_raw["max_probe_error_rate"]
        ),
    )
    case_keys = {
        "case_id", "prompt", "real_evidence_id", "blank_evidence_id",
        "random_evidence_id", "real_domain", "random_domain",
        "expected_region", "cited_region",
    }
    cases = tuple(
        AblationCase(
            case_id=_require_identity("case_id", raw.get("case_id")),
            prompt=_require_identity("prompt", raw.get("prompt")),
            real_evidence_id=_require_identity(
                "real_evidence_id", raw.get("real_evidence_id")),
            blank_evidence_id=_require_identity(
                "blank_evidence_id", raw.get("blank_evidence_id")),
            random_evidence_id=_require_identity(
                "random_evidence_id", raw.get("random_evidence_id")),
            real_domain=_require_identity("real_domain", raw.get("real_domain")),
            random_domain=_require_identity("random_domain", raw.get("random_domain")),
            expected_region=_require_identity(
                "expected_region", raw.get("expected_region")),
            cited_region=_require_identity("cited_region", raw.get("cited_region")),
        )
        for raw in (
            _mapping("case", entry, case_keys)
            for entry in _sequence("cases", root.get("cases"))
        )
    )
    samples = []
    for entry in _sequence("samples", root.get("samples", [])):
        raw = _mapping("sample", entry, {"case_id", "condition", "labels"})
        try:
            condition = AblationCondition(_require_identity("condition", raw.get("condition")))
        except ValueError as exc:
            raise CausalGroundingError(f"unknown condition {raw.get('condition')!r}") from exc
        samples.append(ConditionSamples(
            case_id=_require_identity("case_id", raw.get("case_id")),
            condition=condition,
            labels=tuple(
                _require_identity("label", label)
                for label in _sequence("labels", raw.get("labels"))
            ),
        ))
    pairs = []
    for entry in _sequence("pairs", root.get("pairs", [])):
        raw = _mapping(
            "pair", entry,
            {"pair_id", "base_factors", "counterfactual_factors", "expected_changed_fields"},
        )
        pairs.append(CounterfactualPair(
            pair_id=_require_identity("pair_id", raw.get("pair_id")),
            base_factors=_str_map("base_factors", raw.get("base_factors")),
            counterfactual_factors=_str_map(
                "counterfactual_factors", raw.get("counterfactual_factors")
            ),
            expected_changed_fields=tuple(
                _require_identity("expected_changed_fields entry", field)
                for field in _sequence(
                    "expected_changed_fields", raw.get("expected_changed_fields")
                )
            ),
        ))
    pair_outputs = []
    for entry in _sequence("pair_outputs", root.get("pair_outputs", [])):
        raw = _mapping(
            "pair_output", entry, {"pair_id", "base_output", "counterfactual_output"}
        )
        pair_outputs.append(CounterfactualOutput(
            pair_id=_require_identity("pair_id", raw.get("pair_id")),
            base_output=_str_map("base_output", raw.get("base_output")),
            counterfactual_output=_str_map(
                "counterfactual_output", raw.get("counterfactual_output")
            ),
        ))
    probes = []
    for entry in _sequence("probes", root.get("probes", [])):
        raw = _mapping("probe", entry, {"probe_id", "element", "present"})
        present = raw.get("present")
        if not isinstance(present, bool):
            raise CausalGroundingError("probe present must be a bool")
        probes.append(Probe(
            probe_id=_require_identity("probe_id", raw.get("probe_id")),
            element=_require_identity("element", raw.get("element")),
            present=present,
        ))
    probe_answers = []
    for entry in _sequence("probe_answers", root.get("probe_answers", [])):
        raw = _mapping("probe_answer", entry, {"probe_id", "answered_present"})
        answered = raw.get("answered_present")
        if not isinstance(answered, bool):
            raise CausalGroundingError("answered_present must be a bool")
        probe_answers.append(ProbeAnswer(
            probe_id=_require_identity("probe_id", raw.get("probe_id")),
            answered_present=answered,
        ))
    return BatteryInput(
        model=_require_identity("model", root.get("model")),
        config=config,
        cases=cases,
        samples=tuple(samples),
        pairs=tuple(pairs),
        pair_outputs=tuple(pair_outputs),
        probes=tuple(probes),
        probe_answers=tuple(probe_answers),
    )
