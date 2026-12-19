"""Proxy-validity suite: false-pass rates per sensor (arena#70).

Every verifier sensor (transcription check, silence detector, MOS
predictor, forced aligner, any proxy) is a candidate, never proof,
until it has been tested against human-labeled failure cases and its
false-pass rate measured: how often the sensor says PASS on a case a
human labeled FAIL. The documented failure mode is a green proxy
reported as verification, e.g. a trailing-silence detector that cannot
see a clipped final phoneme, or a transcription check that cannot
measure emphasis, warmth, or breathiness.

Precedence: when a sensor gates a verdict, this false-pass gate
governs. validity.py agreement is a reporting grade; a sensor can be
a validated proxy by agreement and still be refused here, and the
refusal wins at the gate.

Why this is not validity.py: agreement is symmetric and hides the
dangerous direction. A sensor on 950 human-pass cases and 50
human-failure cases that passes everything agrees 95% of the time and
false-passes 100% of failures. ``validate_proxy`` grades agreement;
this suite grades the asymmetric rates a gate actually depends on:

* false-pass rate: PASS verdicts over human-labeled failure cases,
  overall and per failure mode (an aggregate can hide one collapsed
  mode behind many clean ones, the Simpson direction);
* abstain-on-failure rate: abstaining on every failure gives a
  false-pass rate of zero and detects nothing;
* false-fail rate: failing everything also gives a false-pass rate of
  zero and gates nothing usefully.

Rules, executable form:

* a sensor ships with a false-pass rate measured on human-labeled
  failure cases, reported with a Wilson 95% interval; the compared
  quantity is the interval UPPER bound, never the point estimate
  (0 false passes in 5 failure cases is a point estimate of 0.0 with
  an upper bound near 0.43, and proves almost nothing);
* a sensor whose false-pass rate is unknown (too few human-labeled
  failure cases, an unmeasured failure mode, labels that are not
  human) cannot gate a verdict: :func:`sensor_may_gate` is False and
  :func:`require_sensor_may_gate` raises. Unknown is a distinct
  status from measured-and-bad, and both refuse the gate;
* MOS predictors and similar perceptual proxies are never accepted as
  replacements for human perceptual labels: ``may_replace_human_labels``
  is False for every sensor, gateable or not. A gateable sensor may
  gate a verdict under a recorded policy; it does not become the
  human label. A perceptual proxy must also declare its blind spots
  (what it cannot measure) before it can even be evaluated;
* the report record enforces status/evidence consistency at
  construction, recomputing the status from its counts and its
  policy, and the policy itself has a canonical floor (stricter
  allowed, laxer refused), so GATEABLE cannot be minted by choosing
  a lax policy or by claiming a status the counts do not earn (same
  discipline as calibration.py). What this cannot do is verify
  provenance: counts, labels, and sensor kind are caller-asserted
  records. Annotator identity, dataset version, and sensor version
  are the caller's audit responsibility; a caller who invents counts
  gets a consistent record of invented counts, which is why the
  serialized report carries the policy, phenomenon, measures, and
  blind spots alongside the rates.

Everything is stdlib-only and deterministic; readings are recorded
sensor verdicts supplied by the caller. The module invents no labels
and no readings: a sensor with no supplied human-labeled failure
cases has an unknown false-pass rate by definition.
"""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from enum import Enum

from agenteval_bench.decision import wilson_interval


class SensorKind(str, Enum):
    """The closed set of proxy sensor kinds the suite knows."""

    TRANSCRIPTION_CHECK = "transcription_check"
    SILENCE_DETECTOR = "silence_detector"
    MOS_PREDICTOR = "mos_predictor"
    FORCED_ALIGNER = "forced_aligner"
    GENERIC_PROXY = "generic_proxy"

    @property
    def is_perceptual_proxy(self) -> bool:
        """Whether this kind predicts a human perceptual judgment.

        A perceptual proxy (an MOS predictor) stands in for what a
        human listener would say. It must declare what it cannot
        measure, and it never replaces the human label itself.
        """
        return self is SensorKind.MOS_PREDICTOR


class LabelOrigin(str, Enum):
    """Who produced a case label. Only HUMAN labels measure anything."""

    HUMAN = "human"
    SYNTHETIC = "synthetic"
    MODEL = "model"


class HumanLabel(str, Enum):
    """The human verdict on one case."""

    PASS = "pass"
    FAIL = "fail"


class SensorVerdict(str, Enum):
    """What the sensor said about one case."""

    PASS = "pass"
    FAIL = "fail"
    ABSTAIN = "abstain"


class SensorStatus(str, Enum):
    """The closed set of gate statuses for one sensor.

    UNKNOWN means the false-pass rate is not measured well enough to
    judge; NOT_GATEABLE means it was measured and the measurement
    refutes gating. Both refuse the gate, for different reasons, and
    the report says which.
    """

    GATEABLE = "gateable"
    NOT_GATEABLE = "not_gateable"
    UNKNOWN = "unknown"


class SensorNotGateableError(ValueError):
    """A sensor was asked to gate a verdict without earning it.

    Raised by :func:`require_sensor_may_gate` for UNKNOWN and
    NOT_GATEABLE sensors alike. A ValueError subclass so callers that
    already guard on value errors fail closed the same way.
    """


def _require_non_empty(value: object, what: str) -> str:
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"{what} must be a non-empty string, got {value!r}")
    return value


def _require_count(value: object, what: str) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or value < 0:
        raise ValueError(f"{what} must be a non-negative int, got {value!r}")
    return value


def _normalize_mode(name: str) -> str:
    return name.strip().lower().replace(" ", "_").replace("-", "_")


@dataclass(frozen=True)
class SensorSpec:
    """One candidate sensor: what it claims, what it actually measures.

    ``phenomenon`` is the thing a verdict would be about (the final
    phoneme survived); ``measures`` is what the sensor really looks at
    (trailing silence duration). Naming both is what makes a proxy
    auditable. ``blind_spots`` names what the sensor cannot measure
    (emphasis, warmth, breathiness for a transcription check); a
    perceptual proxy must declare at least one.
    """

    name: str
    kind: SensorKind
    phenomenon: str
    measures: str
    blind_spots: tuple[str, ...] = ()

    def __post_init__(self) -> None:
        _require_non_empty(self.name, "sensor name")
        if not isinstance(self.kind, SensorKind):
            raise TypeError(f"sensor {self.name!r}: kind must be a SensorKind")
        _require_non_empty(self.phenomenon, f"sensor {self.name!r} phenomenon")
        _require_non_empty(self.measures, f"sensor {self.name!r} measures")
        if not isinstance(self.blind_spots, tuple):
            raise TypeError(
                f"sensor {self.name!r}: blind_spots must be a tuple of strings"
            )
        for spot in self.blind_spots:
            _require_non_empty(spot, f"sensor {self.name!r} blind spot")
        if len(set(self.blind_spots)) != len(self.blind_spots):
            raise ValueError(f"sensor {self.name!r}: duplicate blind spots")
        if self.kind.is_perceptual_proxy and not self.blind_spots:
            raise ValueError(
                f"sensor {self.name!r}: a perceptual proxy must declare "
                "its blind spots before it can be evaluated"
            )


@dataclass(frozen=True)
class LabeledCase:
    """One case with a label and the label's provenance.

    A FAIL case must name its ``failure_mode`` (clipped_final_phoneme),
    because false-pass rates are reported per mode; a PASS case must
    not carry one. ``label_reason`` records why the human labeled it
    so, inspectable and disputable. Only ``LabelOrigin.HUMAN`` cases
    count toward any rate; synthetic or model labels are recorded as
    excluded, never silently treated as ground truth.
    """

    case_id: str
    human_label: HumanLabel
    label_reason: str
    failure_mode: str | None = None
    label_origin: LabelOrigin = LabelOrigin.HUMAN

    def __post_init__(self) -> None:
        _require_non_empty(self.case_id, "case_id")
        if not isinstance(self.human_label, HumanLabel):
            raise TypeError(f"case {self.case_id!r}: human_label must be a HumanLabel")
        _require_non_empty(self.label_reason, f"case {self.case_id!r} label_reason")
        if not isinstance(self.label_origin, LabelOrigin):
            raise TypeError(f"case {self.case_id!r}: label_origin must be a LabelOrigin")
        if self.human_label is HumanLabel.FAIL:
            _require_non_empty(
                self.failure_mode, f"case {self.case_id!r} failure_mode"
            )
        elif self.failure_mode is not None:
            raise ValueError(
                f"case {self.case_id!r}: a PASS case carries no failure_mode"
            )


@dataclass(frozen=True)
class SensorReading:
    """One recorded sensor verdict on one case."""

    case_id: str
    verdict: SensorVerdict

    def __post_init__(self) -> None:
        _require_non_empty(self.case_id, "reading case_id")
        if not isinstance(self.verdict, SensorVerdict):
            raise TypeError(
                f"reading for {self.case_id!r}: verdict must be a SensorVerdict, "
                f"got {self.verdict!r}"
            )


@dataclass(frozen=True)
class ProxyValidityPolicy:
    """Policy for when a measured sensor may gate a verdict.

    Every bound compares against a Wilson 95% interval UPPER bound,
    never a point estimate. The defaults are policy choices, recorded
    in every report: at most 10% false passes (upper bound) overall
    and per failure mode, at most 20% abstention on failures, at most
    20% false fails, at least 35 human-labeled failure cases (0 false
    passes in 35 is the smallest clean run whose upper bound clears
    0.10), at least 20 human-labeled pass cases, and at least 35
    failure cases in every observed failure mode before that mode
    counts as measured at all.
    """

    max_false_pass_upper: float = 0.10
    max_abstain_on_failure_upper: float = 0.20
    max_false_fail_upper: float = 0.20
    max_abstain_on_pass_upper: float = 0.20
    min_failure_cases: int = 35
    min_pass_cases: int = 20
    min_cases_per_failure_mode: int = 35

    def __post_init__(self) -> None:
        for name in (
            "max_false_pass_upper",
            "max_abstain_on_failure_upper",
            "max_false_fail_upper",
            "max_abstain_on_pass_upper",
        ):
            value = getattr(self, name)
            if isinstance(value, bool) or not isinstance(value, (int, float)):
                raise TypeError(f"{name} must be a number, got {value!r}")
            if not math.isfinite(value) or not 0.0 < value <= 1.0:
                raise ValueError(f"{name} must be in (0, 1], got {value}")
        for name in (
            "min_failure_cases",
            "min_pass_cases",
            "min_cases_per_failure_mode",
        ):
            value = getattr(self, name)
            if isinstance(value, bool) or not isinstance(value, int) or value < 1:
                raise ValueError(f"{name} must be an int >= 1, got {value!r}")
        floors = (
            ("max_false_pass_upper", self.max_false_pass_upper, 0.10, "at most"),
            ("max_abstain_on_failure_upper",
             self.max_abstain_on_failure_upper, 0.20, "at most"),
            ("max_false_fail_upper", self.max_false_fail_upper, 0.20, "at most"),
            ("max_abstain_on_pass_upper",
             self.max_abstain_on_pass_upper, 0.20, "at most"),
            ("min_failure_cases", self.min_failure_cases, 35, "at least"),
            ("min_pass_cases", self.min_pass_cases, 20, "at least"),
            ("min_cases_per_failure_mode",
             self.min_cases_per_failure_mode, 35, "at least"),
        )
        for name, value, floor, direction in floors:
            violated = value > floor if direction == "at most" else value < floor
            if violated:
                raise ValueError(
                    f"{name}={value} is laxer than the canonical floor "
                    f"({direction} {floor}); a policy may be stricter, "
                    "never laxer"
                )

    def to_dict(self) -> dict[str, object]:
        return {
            "max_false_pass_upper": self.max_false_pass_upper,
            "max_abstain_on_failure_upper": self.max_abstain_on_failure_upper,
            "max_false_fail_upper": self.max_false_fail_upper,
            "max_abstain_on_pass_upper": self.max_abstain_on_pass_upper,
            "min_failure_cases": self.min_failure_cases,
            "min_pass_cases": self.min_pass_cases,
            "min_cases_per_failure_mode": self.min_cases_per_failure_mode,
        }


def default_proxy_validity_policy() -> ProxyValidityPolicy:
    """A ProxyValidityPolicy built from the defaults."""
    return ProxyValidityPolicy()


@dataclass(frozen=True)
class FailureModeReport:
    """False-pass measurement for one failure mode."""

    failure_mode: str
    failure_cases: int
    false_passes: int

    def __post_init__(self) -> None:
        _require_non_empty(self.failure_mode, "failure_mode")
        _require_count(self.failure_cases, "failure_cases")
        _require_count(self.false_passes, "false_passes")
        if self.false_passes > self.failure_cases:
            raise ValueError(
                f"mode {self.failure_mode!r}: false_passes exceeds failure_cases"
            )

    @property
    def false_pass_rate(self) -> float | None:
        if self.failure_cases == 0:
            return None
        return self.false_passes / self.failure_cases

    @property
    def false_pass_interval(self) -> tuple[float, float] | None:
        if self.failure_cases == 0:
            return None
        return wilson_interval(self.false_passes, self.failure_cases)

    def to_dict(self) -> dict[str, object]:
        interval = self.false_pass_interval
        return {
            "failure_mode": self.failure_mode,
            "failure_cases": self.failure_cases,
            "false_passes": self.false_passes,
            "false_pass_rate": self.false_pass_rate,
            "false_pass_lower": interval[0] if interval else None,
            "false_pass_upper": interval[1] if interval else None,
        }


def _interval(k: int, n: int) -> tuple[float, float] | None:
    return wilson_interval(k, n) if n > 0 else None


def _upper(k: int, n: int) -> float | None:
    interval = _interval(k, n)
    return interval[1] if interval else None


@dataclass(frozen=True)
class SensorReport:
    """The measured false-pass record of one sensor, and its status.

    Construction recomputes the status from the counts and the policy
    bounds carried in the record: a report whose claimed status does
    not match its own evidence raises instead of reaching the gate.
    """

    sensor: str
    kind: SensorKind
    phenomenon: str
    measures: str
    blind_spots: tuple[str, ...]
    status: SensorStatus
    failure_cases: int
    false_passes: int
    abstains_on_failure: int
    pass_cases: int
    false_fails: int
    abstains_on_pass: int
    excluded_non_human_cases: int
    modes: tuple[FailureModeReport, ...]
    reasons: tuple[str, ...]
    policy: ProxyValidityPolicy

    def __post_init__(self) -> None:
        _require_non_empty(self.sensor, "sensor")
        if not isinstance(self.kind, SensorKind):
            raise TypeError(f"sensor {self.sensor!r}: kind must be a SensorKind")
        if not isinstance(self.status, SensorStatus):
            raise TypeError(f"sensor {self.sensor!r}: status must be a SensorStatus")
        if not isinstance(self.policy, ProxyValidityPolicy):
            raise TypeError(f"sensor {self.sensor!r}: policy must be a policy record")
        _require_non_empty(self.phenomenon, f"sensor {self.sensor!r} phenomenon")
        _require_non_empty(self.measures, f"sensor {self.sensor!r} measures")
        if not isinstance(self.blind_spots, tuple) or not all(
            isinstance(spot, str) and spot.strip() for spot in self.blind_spots
        ):
            raise TypeError(
                f"sensor {self.sensor!r}: blind_spots must be a tuple of strings"
            )
        if self.kind.is_perceptual_proxy and not self.blind_spots:
            raise ValueError(
                f"sensor {self.sensor!r}: a perceptual proxy report must "
                "carry its declared blind spots"
            )
        if not isinstance(self.modes, tuple) or not all(
            isinstance(mode, FailureModeReport) for mode in self.modes
        ):
            raise TypeError(f"sensor {self.sensor!r}: modes must be a tuple")
        if not isinstance(self.reasons, tuple) or not all(
            isinstance(reason, str) and reason.strip() for reason in self.reasons
        ):
            raise TypeError(f"sensor {self.sensor!r}: reasons must be a tuple")
        for name in (
            "failure_cases",
            "false_passes",
            "abstains_on_failure",
            "pass_cases",
            "false_fails",
            "abstains_on_pass",
            "excluded_non_human_cases",
        ):
            _require_count(getattr(self, name), name)
        if self.false_passes + self.abstains_on_failure > self.failure_cases:
            raise ValueError(
                f"sensor {self.sensor!r}: false passes plus abstains "
                "exceed failure cases"
            )
        if self.false_fails + self.abstains_on_pass > self.pass_cases:
            raise ValueError(
                f"sensor {self.sensor!r}: false fails plus abstains "
                "exceed pass cases"
            )
        mode_names = [mode.failure_mode for mode in self.modes]
        if len(set(mode_names)) != len(mode_names):
            raise ValueError(f"sensor {self.sensor!r}: duplicate failure modes")
        if sum(mode.failure_cases for mode in self.modes) != self.failure_cases:
            raise ValueError(
                f"sensor {self.sensor!r}: per-mode failure cases do not "
                "sum to the total"
            )
        if sum(mode.false_passes for mode in self.modes) != self.false_passes:
            raise ValueError(
                f"sensor {self.sensor!r}: per-mode false passes do not "
                "sum to the total"
            )
        if not self.reasons:
            raise ValueError(f"sensor {self.sensor!r}: a report needs reasons")
        expected = _status_for(
            failure_cases=self.failure_cases,
            false_passes=self.false_passes,
            abstains_on_failure=self.abstains_on_failure,
            pass_cases=self.pass_cases,
            false_fails=self.false_fails,
            modes=self.modes,
            blind_spots=self.blind_spots,
            abstains_on_pass=self.abstains_on_pass,
            policy=self.policy,
        )
        if self.status is not expected:
            raise ValueError(
                f"sensor {self.sensor!r}: claimed status "
                f"{self.status.value} does not match its evidence "
                f"({expected.value}); a status is earned by measurement, "
                "not asserted"
            )

    @property
    def false_pass_rate(self) -> float | None:
        """PASS verdicts over human-labeled failure cases, or None.

        None means unknown: no human-labeled failure case was measured.
        Unknown is reported as unknown, never as 0.0.
        """
        if self.failure_cases == 0:
            return None
        return self.false_passes / self.failure_cases

    @property
    def false_pass_interval(self) -> tuple[float, float] | None:
        return _interval(self.false_passes, self.failure_cases)

    @property
    def false_fail_rate(self) -> float | None:
        if self.pass_cases == 0:
            return None
        return self.false_fails / self.pass_cases

    @property
    def may_gate(self) -> bool:
        return self.status is SensorStatus.GATEABLE

    @property
    def may_replace_human_labels(self) -> bool:
        """Always False, for every sensor, gateable or not.

        Gating a verdict under a recorded policy is not becoming the
        human perceptual label. MOS predictors and similar proxies
        stay candidates next to human labels, never substitutes.
        """
        return False

    def to_dict(self) -> dict[str, object]:
        interval = self.false_pass_interval
        return {
            "sensor": self.sensor,
            "kind": self.kind.value,
            "phenomenon": self.phenomenon,
            "measures": self.measures,
            "blind_spots": list(self.blind_spots),
            "status": self.status.value,
            "failure_cases": self.failure_cases,
            "false_passes": self.false_passes,
            "false_pass_rate": self.false_pass_rate,
            "false_pass_lower": interval[0] if interval else None,
            "false_pass_upper": interval[1] if interval else None,
            "abstains_on_failure": self.abstains_on_failure,
            "pass_cases": self.pass_cases,
            "false_fails": self.false_fails,
            "false_fail_rate": self.false_fail_rate,
            "abstains_on_pass": self.abstains_on_pass,
            "excluded_non_human_cases": self.excluded_non_human_cases,
            "modes": [mode.to_dict() for mode in self.modes],
            "reasons": list(self.reasons),
            "policy": self.policy.to_dict(),
            "may_gate": self.may_gate,
            "may_replace_human_labels": self.may_replace_human_labels,
        }


def _status_for(
    *,
    failure_cases: int,
    false_passes: int,
    abstains_on_failure: int,
    pass_cases: int,
    false_fails: int,
    modes: tuple[FailureModeReport, ...],
    blind_spots: tuple[str, ...],
    abstains_on_pass: int,
    policy: ProxyValidityPolicy,
) -> SensorStatus:
    """The status the counts earn under the policy. One definition,
    used by evaluation and by the report's own construction check."""
    if (
        failure_cases < policy.min_failure_cases
        or pass_cases < policy.min_pass_cases
        or any(
            mode.failure_cases < policy.min_cases_per_failure_mode
            for mode in modes
        )
        or (failure_cases > 0 and not modes)
        or any(
            _normalize_mode(spot)
            not in {_normalize_mode(mode.failure_mode) for mode in modes}
            for spot in blind_spots
        )
    ):
        return SensorStatus.UNKNOWN
    bounds = (
        (_upper(false_passes, failure_cases), policy.max_false_pass_upper),
        (
            _upper(abstains_on_failure, failure_cases),
            policy.max_abstain_on_failure_upper,
        ),
        (_upper(false_fails, pass_cases), policy.max_false_fail_upper),
        (
            _upper(abstains_on_pass, pass_cases),
            policy.max_abstain_on_pass_upper,
        ),
    )
    if any(upper is None or upper > bound for upper, bound in bounds):
        return SensorStatus.NOT_GATEABLE
    for mode in modes:
        upper = _upper(mode.false_passes, mode.failure_cases)
        if upper is None or upper > policy.max_false_pass_upper:
            return SensorStatus.NOT_GATEABLE
    return SensorStatus.GATEABLE


def _reasons_for(
    *,
    failure_cases: int,
    false_passes: int,
    abstains_on_failure: int,
    pass_cases: int,
    false_fails: int,
    excluded: int,
    modes: tuple[FailureModeReport, ...],
    blind_spots: tuple[str, ...],
    abstains_on_pass: int,
    status: SensorStatus,
    policy: ProxyValidityPolicy,
) -> tuple[str, ...]:
    reasons: list[str] = []
    if excluded:
        reasons.append(
            f"{excluded} non-human-labeled case(s) excluded: only human "
            "labels measure a false-pass rate"
        )
    if failure_cases == 0:
        reasons.append(
            "false-pass rate unknown: no human-labeled failure cases"
        )
    elif failure_cases < policy.min_failure_cases:
        reasons.append(
            f"false-pass rate unknown: {failure_cases} human-labeled "
            f"failure case(s), policy needs {policy.min_failure_cases}"
        )
    else:
        upper = _upper(false_passes, failure_cases)
        reasons.append(
            f"false-pass {false_passes}/{failure_cases} "
            f"= {false_passes / failure_cases:.3f}, Wilson upper "
            f"{upper:.3f} vs bound {policy.max_false_pass_upper:.3f}"
        )
    for mode in modes:
        if mode.failure_cases < policy.min_cases_per_failure_mode:
            reasons.append(
                f"failure mode {mode.failure_mode!r} unmeasured: "
                f"{mode.failure_cases} case(s), policy needs "
                f"{policy.min_cases_per_failure_mode}"
            )
        else:
            upper = _upper(mode.false_passes, mode.failure_cases)
            if upper is not None and upper > policy.max_false_pass_upper:
                reasons.append(
                    f"failure mode {mode.failure_mode!r} false-pass "
                    f"{mode.false_passes}/{mode.failure_cases}, Wilson "
                    f"upper {upper:.3f} above bound "
                    f"{policy.max_false_pass_upper:.3f}"
                )
    measured_modes = {_normalize_mode(mode.failure_mode) for mode in modes}
    for spot in blind_spots:
        if _normalize_mode(spot) not in measured_modes:
            reasons.append(
                f"declared blind spot {spot!r} has no human-labeled "
                "failure cases: unmeasured where the sensor is blind"
            )
    if pass_cases < policy.min_pass_cases:
        reasons.append(
            f"false-fail rate unknown: {pass_cases} human-labeled pass "
            f"case(s), policy needs {policy.min_pass_cases}"
        )
    else:
        upper = _upper(false_fails, pass_cases)
        if upper is not None and upper > policy.max_false_fail_upper:
            reasons.append(
                f"false-fail {false_fails}/{pass_cases}, Wilson upper "
                f"{upper:.3f} above bound {policy.max_false_fail_upper:.3f}"
            )
    if pass_cases >= policy.min_pass_cases:
        upper = _upper(abstains_on_pass, pass_cases)
        if upper is not None and upper > policy.max_abstain_on_pass_upper:
            reasons.append(
                f"abstain-on-pass {abstains_on_pass}/{pass_cases}, "
                f"Wilson upper {upper:.3f} above bound "
                f"{policy.max_abstain_on_pass_upper:.3f}"
            )
    if failure_cases >= policy.min_failure_cases:
        upper = _upper(abstains_on_failure, failure_cases)
        if upper is not None and upper > policy.max_abstain_on_failure_upper:
            reasons.append(
                f"abstain-on-failure {abstains_on_failure}/{failure_cases}, "
                f"Wilson upper {upper:.3f} above bound "
                f"{policy.max_abstain_on_failure_upper:.3f}"
            )
    if status is SensorStatus.GATEABLE:
        reasons.append("measured within every policy bound: may gate")
    elif status is SensorStatus.UNKNOWN:
        reasons.append("unknown false-pass rate cannot gate a verdict")
    else:
        reasons.append("measured outside a policy bound: cannot gate")
    return tuple(reasons)


def evaluate_sensor(
    spec: SensorSpec,
    cases: Sequence[LabeledCase],
    readings: Sequence[SensorReading],
    policy: ProxyValidityPolicy | None = None,
) -> SensorReport:
    """Measure one sensor against human-labeled cases.

    The sensor must have a reading for every case exactly once: a
    sensor tested on a cherry-picked subset has an unknown rate on
    the rest, and this function refuses to guess it. Rates count
    human-labeled cases only.
    """
    policy = policy or default_proxy_validity_policy()
    if not isinstance(spec, SensorSpec):
        raise TypeError("spec must be a SensorSpec")
    case_by_id: dict[str, LabeledCase] = {}
    for case in cases:
        if not isinstance(case, LabeledCase):
            raise TypeError("cases must be LabeledCase records")
        if case.case_id in case_by_id:
            raise ValueError(f"duplicate case_id {case.case_id!r}")
        case_by_id[case.case_id] = case
    verdict_by_id: dict[str, SensorVerdict] = {}
    for reading in readings:
        if not isinstance(reading, SensorReading):
            raise TypeError("readings must be SensorReading records")
        if reading.case_id in verdict_by_id:
            raise ValueError(
                f"sensor {spec.name!r}: duplicate reading for {reading.case_id!r}"
            )
        verdict_by_id[reading.case_id] = reading.verdict
    missing = sorted(set(case_by_id) - set(verdict_by_id))
    extra = sorted(set(verdict_by_id) - set(case_by_id))
    if missing or extra:
        raise ValueError(
            f"sensor {spec.name!r}: readings must cover every case "
            f"exactly once (missing {missing}, unknown {extra})"
        )

    failure_cases = false_passes = abstains_on_failure = 0
    pass_cases = false_fails = abstains_on_pass = 0
    excluded = 0
    mode_counts: dict[str, list[int]] = {}
    for case in cases:
        if case.label_origin is not LabelOrigin.HUMAN:
            excluded += 1
            continue
        verdict = verdict_by_id[case.case_id]
        if case.human_label is HumanLabel.FAIL:
            failure_cases += 1
            mode = case.failure_mode
            assert mode is not None  # LabeledCase enforces it for FAIL
            counts = mode_counts.setdefault(mode, [0, 0])
            counts[0] += 1
            if verdict is SensorVerdict.PASS:
                false_passes += 1
                counts[1] += 1
            elif verdict is SensorVerdict.ABSTAIN:
                abstains_on_failure += 1
        else:
            pass_cases += 1
            if verdict is SensorVerdict.FAIL:
                false_fails += 1
            elif verdict is SensorVerdict.ABSTAIN:
                abstains_on_pass += 1
    modes = tuple(
        FailureModeReport(mode, counts[0], counts[1])
        for mode, counts in sorted(mode_counts.items())
    )
    status = _status_for(
        failure_cases=failure_cases,
        false_passes=false_passes,
        abstains_on_failure=abstains_on_failure,
        pass_cases=pass_cases,
        false_fails=false_fails,
        modes=modes,
        blind_spots=spec.blind_spots,
        abstains_on_pass=abstains_on_pass,
        policy=policy,
    )
    reasons = _reasons_for(
        failure_cases=failure_cases,
        false_passes=false_passes,
        abstains_on_failure=abstains_on_failure,
        pass_cases=pass_cases,
        false_fails=false_fails,
        excluded=excluded,
        modes=modes,
        blind_spots=spec.blind_spots,
        abstains_on_pass=abstains_on_pass,
        status=status,
        policy=policy,
    )
    return SensorReport(
        sensor=spec.name,
        kind=spec.kind,
        phenomenon=spec.phenomenon,
        measures=spec.measures,
        blind_spots=spec.blind_spots,
        status=status,
        failure_cases=failure_cases,
        false_passes=false_passes,
        abstains_on_failure=abstains_on_failure,
        pass_cases=pass_cases,
        false_fails=false_fails,
        abstains_on_pass=abstains_on_pass,
        excluded_non_human_cases=excluded,
        modes=modes,
        reasons=reasons,
        policy=policy,
    )


@dataclass(frozen=True)
class SuiteReport:
    """Every sensor in the suite, each with its own measured record."""

    reports: tuple[SensorReport, ...]

    def __post_init__(self) -> None:
        names = [report.sensor for report in self.reports]
        if len(set(names)) != len(names):
            raise ValueError("suite reports must name each sensor once")

    @property
    def gateable_sensors(self) -> tuple[str, ...]:
        return tuple(r.sensor for r in self.reports if r.may_gate)

    @property
    def unknown_sensors(self) -> tuple[str, ...]:
        return tuple(
            r.sensor for r in self.reports if r.status is SensorStatus.UNKNOWN
        )

    def to_dict(self) -> dict[str, object]:
        return {"sensors": [report.to_dict() for report in self.reports]}


def evaluate_suite(
    specs: Sequence[SensorSpec],
    cases: Sequence[LabeledCase],
    readings_by_sensor: Mapping[str, Sequence[SensorReading]],
    policy: ProxyValidityPolicy | None = None,
) -> SuiteReport:
    """Measure every sensor in the suite against the same cases.

    Every declared sensor must supply readings, and readings for an
    undeclared sensor are refused: a sensor silently missing from the
    suite is exactly how an unmeasured proxy reaches a gate.
    """
    policy = policy or default_proxy_validity_policy()
    names: list[str] = []
    for spec in specs:
        if not isinstance(spec, SensorSpec):
            raise TypeError("specs must be SensorSpec records")
        if spec.name in names:
            raise ValueError(f"duplicate sensor {spec.name!r}")
        names.append(spec.name)
    if not names:
        raise ValueError("a proxy-validity suite needs at least one sensor")
    missing = sorted(set(names) - set(readings_by_sensor))
    extra = sorted(set(readings_by_sensor) - set(names))
    if missing or extra:
        raise ValueError(
            "readings must cover every declared sensor exactly "
            f"(missing {missing}, undeclared {extra})"
        )
    return SuiteReport(
        reports=tuple(
            evaluate_sensor(spec, cases, readings_by_sensor[spec.name], policy)
            for spec in specs
        )
    )


def sensor_may_gate(report: SensorReport) -> bool:
    """Whether this sensor may gate a verdict.

    Only a GATEABLE report says yes. An unknown false-pass rate is a
    no, and so is a measured rate outside the policy bounds. The gate
    takes only the measurement record: no confidence number, vendor
    claim, or agreement score is even an argument here.
    """
    if not isinstance(report, SensorReport):
        raise TypeError("report must be a SensorReport")
    return report.may_gate


def require_sensor_may_gate(report: SensorReport) -> SensorReport:
    """Return the report if the sensor may gate, else raise.

    The error names the status and the recorded reasons, so a refused
    gate is an auditable event, not a silent skip.
    """
    if not sensor_may_gate(report):
        raise SensorNotGateableError(
            f"sensor {report.sensor!r} cannot gate a verdict "
            f"({report.status.value}): " + "; ".join(report.reasons)
        )
    return report


def render_suite_summary(suite: SuiteReport) -> str:
    """One line per sensor: status, false-pass rate, gate answer."""
    lines = []
    for report in suite.reports:
        rate = report.false_pass_rate
        rate_text = "unknown" if rate is None else f"{rate:.3f}"
        interval = report.false_pass_interval
        upper_text = "unknown" if interval is None else f"{interval[1]:.3f}"
        lines.append(
            f"{report.sensor} [{report.kind.value}] "
            f"status={report.status.value} "
            f"false_pass={report.false_passes}/{report.failure_cases} "
            f"rate={rate_text} upper={upper_text} "
            f"may_gate={report.may_gate} "
            f"may_replace_human_labels={report.may_replace_human_labels}"
        )
    return "\n".join(lines)
