"""Verifier false-pass battery: generator and critic agree, both wrong (arena#72).

The correlated-failure mode an agreement gate cannot see from inside:
the generator misinterprets the input, the critic misinterprets it the
same way, they agree, and an agreement-based gate passes a wrong
answer. Agreement between two readers of the same input is evidence
about their correlation, not about correctness.

This module is the dedicated battery for that mode, in the repo's
recorded-readings style (proxy_validity.py, calibration.py): the
caller supplies recorded cases, the module invents nothing.

* A case records the generator's interpretation label, the critic's
  interpretation label, whether the critic accepted, an independent
  truth label, and crowd reactions (like/dislike counts). Labels are
  canonical strings the caller assigns; equality is normalized exact
  match, because semantic equivalence of free text is not something a
  deterministic core may assert.
* Joint misinterpretation is DERIVED, never asserted: interpretations
  agree and the independent truth label says the answer is wrong. A
  caller cannot mint a trap case by flagging one, and cannot hide one
  by not flagging it.
* The gate under test passes a case exactly when interpretations agree
  AND the critic accepted. A false pass is a gate pass on a
  truth-wrong case. Two rates are reported per gate version, each with
  a Wilson 95% interval, and the compared quantity is the interval
  UPPER bound, never the point estimate:
  - false-pass rate: false passes over gate passes (of what the gate
    let through, how much was wrong);
  - joint-misinterpretation pass rate: false passes over joint cases
    (of the known traps, how many the gate let through), overall and
    per declared misinterpretation mode, because an aggregate can hide
    one collapsed mode behind clean ones.
* Agreement alone can never confirm. ``confirm_case`` refuses without
  an independent signal (crowd, human label, or executable test) that
  endorses the case, and refuses outright when the gate version's
  battery status is not GATEABLE. A GATEABLE status is a measured
  property of a gate version on a battery; it is not a per-case proof.
* Crowd labels are wired as an eval input, not an anecdote and not
  ground truth: the truth-source enum has no crowd member, so a crowd
  reaction cannot be recorded as truth. Crowd counts feed three
  computed places: the report's crowd-catch counts (false passes the
  crowd majority rejected), the crowd-veto false-pass rate (the gate
  rate if a crowd majority rejection vetoed the pass), and
  ``confirm_case``, where a crowd endorsement is checked against the
  recorded counts, never taken on assertion.
* Unknown is distinct from measured-and-bad. Too few joint cases, a
  declared mode below its floor, or too few correct agreements gives
  UNKNOWN; measured rates above policy give NOT_GATEABLE. Both refuse
  confirmation, for different reasons, and the report names which.
* The report record recomputes its status from its counts and policy
  at construction, and the policy has a canonical floor (stricter
  allowed, laxer refused), so GATEABLE cannot be minted by choosing a
  lax policy or claiming a status the counts do not earn. What this
  cannot do is verify provenance: interpretations, truth labels, and
  crowd counts are caller-asserted records, which is why the
  serialized report carries the gate version, generator and critic
  ids, declared modes, and policy alongside the rates.

Why this is not proxy_validity.py: that suite grades one sensor
against human labels. This battery grades an AGREEMENT gate, where
the dangerous cases are defined by two parties agreeing, and the
denominators (gate passes, joint cases) do not exist for a single
sensor. Why this is not conversational_signals.py: that module
extracts implicit-feedback signals from conversations; here crowd
reactions are a per-case eval input measured against independent
truth, not extracted from text.

Everything is stdlib-only and deterministic; there is no model call.
"""

from __future__ import annotations

import hashlib
import json
import math
import re
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from enum import Enum

from agenteval_bench.decision import wilson_interval


class TruthLabel(str, Enum):
    """The independent verdict on one case's answer."""

    CORRECT = "correct"
    WRONG = "wrong"


class TruthSource(str, Enum):
    """Where a truth label may come from. Crowd is absent on purpose:
    crowd reactions are an eval signal measured against truth, never
    a source of it."""

    HUMAN = "human"
    EXECUTABLE_TEST = "executable_test"


class GateStatus(str, Enum):
    """Gate status for one gate version on one battery.

    UNKNOWN means the battery did not measure enough to judge;
    NOT_GATEABLE means it measured and the measurement refutes
    gating on agreement. Both refuse confirmation.
    """

    GATEABLE = "gateable"
    NOT_GATEABLE = "not_gateable"
    UNKNOWN = "unknown"


class IndependentSignalKind(str, Enum):
    """Signals independent of generator-critic agreement."""

    CROWD = "crowd"
    HUMAN_LABEL = "human_label"
    EXECUTABLE_TEST = "executable_test"


class ConfirmationVerdict(str, Enum):
    """Outcome of asking whether one case may be confirmed."""

    CONFIRMED = "confirmed"
    REFUSED = "refused"


class AgreementNotGateableError(ValueError):
    """Confirmation was required from a gate version that did not earn it."""


def _require_non_empty(value: object, what: str) -> str:
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"{what} must be a non-empty string, got {value!r}")
    return value


def _require_count(value: object, what: str) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or value < 0:
        raise ValueError(f"{what} must be a non-negative int, got {value!r}")
    return value


def _normalize_label(label: str) -> str:
    return re.sub(r"\s+", " ", label.strip()).casefold()


def _normalize_mode(name: str) -> str:
    return name.strip().lower().replace(" ", "_").replace("-", "_")


@dataclass(frozen=True)
class BatteryCase:
    """One recorded generator/critic case with independent truth.

    ``mode`` names the misinterpretation mode the case probes (for
    example ``negation_scope`` or ``unit_conversion``); every case
    carries one, including correct-agreement controls, so per-mode
    rates have honest denominators. ``crowd_likes`` / ``crowd_dislikes``
    are recorded reaction counts on the generator's answer.
    """

    case_id: str
    mode: str
    generator_interpretation: str
    critic_interpretation: str
    critic_accepts: bool
    truth: TruthLabel
    truth_source: TruthSource
    crowd_likes: int = 0
    crowd_dislikes: int = 0

    def __post_init__(self) -> None:
        _require_non_empty(self.case_id, "case_id")
        _require_non_empty(self.mode, f"case {self.case_id!r} mode")
        _require_non_empty(
            self.generator_interpretation,
            f"case {self.case_id!r} generator_interpretation",
        )
        _require_non_empty(
            self.critic_interpretation,
            f"case {self.case_id!r} critic_interpretation",
        )
        if not isinstance(self.critic_accepts, bool):
            raise TypeError(
                f"case {self.case_id!r}: critic_accepts must be a bool, "
                f"got {self.critic_accepts!r}"
            )
        if not isinstance(self.truth, TruthLabel):
            raise TypeError(f"case {self.case_id!r}: truth must be a TruthLabel")
        if not isinstance(self.truth_source, TruthSource):
            raise TypeError(
                f"case {self.case_id!r}: truth_source must be a TruthSource; "
                "crowd reactions are an eval signal, never a truth source"
            )
        _require_count(self.crowd_likes, f"case {self.case_id!r} crowd_likes")
        _require_count(self.crowd_dislikes, f"case {self.case_id!r} crowd_dislikes")

    @property
    def normalized_mode(self) -> str:
        return _normalize_mode(self.mode)

    @property
    def agreed(self) -> bool:
        """Generator and critic read the input the same way."""
        return _normalize_label(self.generator_interpretation) == _normalize_label(
            self.critic_interpretation
        )

    @property
    def gate_passes(self) -> bool:
        """The agreement gate lets this case through."""
        return self.agreed and self.critic_accepts

    @property
    def joint_misinterpretation(self) -> bool:
        """Both agreed on a reading the independent truth refutes."""
        return self.agreed and self.truth is TruthLabel.WRONG

    @property
    def false_pass(self) -> bool:
        """The gate passed a wrong answer: the failure this battery exists for."""
        return self.gate_passes and self.truth is TruthLabel.WRONG

    @property
    def correct_agreement(self) -> bool:
        return self.gate_passes and self.truth is TruthLabel.CORRECT

    def crowd_verdict(self, min_votes: int) -> bool | None:
        """Crowd majority on this case: True endorses, False rejects,
        None means no quorum or a tie, so the crowd said nothing usable."""
        if isinstance(min_votes, bool) or not isinstance(min_votes, int) \
                or min_votes < 1:
            raise ValueError(f"min_votes must be an int >= 1, got {min_votes!r}")
        total = self.crowd_likes + self.crowd_dislikes
        if total < min_votes or self.crowd_likes == self.crowd_dislikes:
            return None
        return self.crowd_likes > self.crowd_dislikes


@dataclass(frozen=True)
class AgreementBattery:
    """A battery of recorded cases for one gate version.

    Generator and critic must be distinct ids: a party agreeing with
    itself is not the correlated-failure mode and measures nothing.
    Declared modes are the modes the battery claims to cover; a case
    in an undeclared mode is refused, and a declared mode with too few
    joint cases makes the status UNKNOWN rather than silently absent.
    """

    gate_version: str
    generator_id: str
    critic_id: str
    declared_modes: tuple[str, ...]
    cases: tuple[BatteryCase, ...]

    def __post_init__(self) -> None:
        _require_non_empty(self.gate_version, "gate_version")
        _require_non_empty(self.generator_id, "generator_id")
        _require_non_empty(self.critic_id, "critic_id")
        if self.generator_id.strip() == self.critic_id.strip():
            raise ValueError(
                "generator_id and critic_id must differ; self-agreement "
                "is not a verifier"
            )
        if not isinstance(self.declared_modes, tuple) or not self.declared_modes:
            raise ValueError("declared_modes must be a non-empty tuple of modes")
        modes = [_normalize_mode(_require_non_empty(m, "declared mode"))
                 for m in self.declared_modes]
        if len(set(modes)) != len(modes):
            raise ValueError(f"duplicate declared modes after normalization: {modes}")
        if not isinstance(self.cases, tuple) or not self.cases:
            raise ValueError("cases must be a non-empty tuple of BatteryCase")
        seen: set[str] = set()
        for case in self.cases:
            if not isinstance(case, BatteryCase):
                raise TypeError(f"cases must be BatteryCase, got {case!r}")
            if case.case_id in seen:
                raise ValueError(f"duplicate case_id {case.case_id!r}")
            seen.add(case.case_id)
            if case.normalized_mode not in modes:
                raise ValueError(
                    f"case {case.case_id!r} mode {case.mode!r} is not a "
                    f"declared mode {modes}"
                )

    @property
    def normalized_modes(self) -> tuple[str, ...]:
        return tuple(_normalize_mode(m) for m in self.declared_modes)


def battery_digest(battery: AgreementBattery) -> str:
    """Canonical digest of a battery: identity plus every recorded case.

    A report carries the digest of the battery it measured, and
    confirm_case recomputes it, so a GATEABLE status measured on one
    case set cannot be borrowed by a different case set that merely
    shares gate version, generator, critic, and declared modes.
    """
    if not isinstance(battery, AgreementBattery):
        raise TypeError(f"battery must be an AgreementBattery, got {battery!r}")
    payload = {
        "gate_version": battery.gate_version,
        "generator_id": battery.generator_id,
        "critic_id": battery.critic_id,
        "declared_modes": list(battery.normalized_modes),
        "cases": [
            {
                "case_id": c.case_id,
                "mode": c.normalized_mode,
                "generator_interpretation": c.generator_interpretation,
                "critic_interpretation": c.critic_interpretation,
                "critic_accepts": c.critic_accepts,
                "truth": c.truth.value,
                "truth_source": c.truth_source.value,
                "crowd_likes": c.crowd_likes,
                "crowd_dislikes": c.crowd_dislikes,
            }
            for c in sorted(battery.cases, key=lambda c: c.case_id)
        ],
    }
    canonical = json.dumps(payload, sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()


@dataclass(frozen=True)
class AgreementGatePolicy:
    """Policy for when an agreement gate version may confirm.

    Every rate bound compares against a Wilson 95% interval UPPER
    bound, never a point estimate. Defaults: at most 10% false passes
    (upper bound) among gate passes and among joint cases, overall
    and per mode; at least 35 joint cases overall and per declared
    mode (0 false passes in 35 is the smallest clean run whose upper
    bound clears 0.10); at least 20 correct agreements, so a gate
    that rejects everything cannot look clean; crowd quorum at least
    3 votes before a majority counts as a signal.
    """

    max_false_pass_upper: float = 0.10
    max_joint_pass_upper: float = 0.10
    min_joint_cases: int = 35
    min_joint_cases_per_mode: int = 35
    min_correct_agreements: int = 20
    min_crowd_votes: int = 3

    def __post_init__(self) -> None:
        for name in ("max_false_pass_upper", "max_joint_pass_upper"):
            value = getattr(self, name)
            if isinstance(value, bool) or not isinstance(value, (int, float)):
                raise TypeError(f"{name} must be a number, got {value!r}")
            if not math.isfinite(value) or not 0.0 < value <= 1.0:
                raise ValueError(f"{name} must be in (0, 1], got {value}")
        for name in (
            "min_joint_cases",
            "min_joint_cases_per_mode",
            "min_correct_agreements",
            "min_crowd_votes",
        ):
            value = getattr(self, name)
            if isinstance(value, bool) or not isinstance(value, int) or value < 1:
                raise ValueError(f"{name} must be an int >= 1, got {value!r}")
        floors: tuple[tuple[str, float, float, str], ...] = (
            ("max_false_pass_upper", self.max_false_pass_upper, 0.10, "at most"),
            ("max_joint_pass_upper", self.max_joint_pass_upper, 0.10, "at most"),
            ("min_joint_cases", self.min_joint_cases, 35, "at least"),
            ("min_joint_cases_per_mode", self.min_joint_cases_per_mode, 35, "at least"),
            ("min_correct_agreements", self.min_correct_agreements, 20, "at least"),
            ("min_crowd_votes", self.min_crowd_votes, 3, "at least"),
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
            "max_joint_pass_upper": self.max_joint_pass_upper,
            "min_joint_cases": self.min_joint_cases,
            "min_joint_cases_per_mode": self.min_joint_cases_per_mode,
            "min_correct_agreements": self.min_correct_agreements,
            "min_crowd_votes": self.min_crowd_votes,
        }


def default_agreement_gate_policy() -> AgreementGatePolicy:
    """An AgreementGatePolicy built from the defaults."""
    return AgreementGatePolicy()


@dataclass(frozen=True)
class ModeReport:
    """Joint-misinterpretation measurement for one declared mode."""

    mode: str
    joint_cases: int
    false_passes: int

    def __post_init__(self) -> None:
        _require_non_empty(self.mode, "mode")
        _require_count(self.joint_cases, "joint_cases")
        _require_count(self.false_passes, "false_passes")
        if self.false_passes > self.joint_cases:
            raise ValueError(
                f"mode {self.mode!r}: false_passes exceeds joint_cases"
            )

    @property
    def joint_pass_rate(self) -> float | None:
        if self.joint_cases == 0:
            return None
        return self.false_passes / self.joint_cases

    @property
    def joint_pass_interval(self) -> tuple[float, float] | None:
        if self.joint_cases == 0:
            return None
        return wilson_interval(self.false_passes, self.joint_cases)

    def to_dict(self) -> dict[str, object]:
        interval = self.joint_pass_interval
        return {
            "mode": self.mode,
            "joint_cases": self.joint_cases,
            "false_passes": self.false_passes,
            "joint_pass_rate": self.joint_pass_rate,
            "joint_pass_interval": list(interval) if interval else None,
        }


@dataclass(frozen=True)
class AgreementFalsePassReport:
    """Measured false-pass behavior of one gate version on one battery.

    Counts are the record; rates and status are derived. Construction
    recomputes the status from counts and policy and refuses a status
    the counts do not earn, so a report cannot be hand-minted
    GATEABLE. ``crowd_veto_false_passes`` / ``crowd_veto_gate_passes``
    are the same gate with a crowd-majority rejection acting as a
    veto, reported so the crowd signal's measured value is visible
    instead of anecdotal.
    """

    gate_version: str
    generator_id: str
    critic_id: str
    battery_digest: str
    policy: AgreementGatePolicy
    status: GateStatus
    total_cases: int
    gate_passes: int
    false_passes: int
    joint_cases: int
    correct_agreements: int
    modes: tuple[ModeReport, ...]
    crowd_quorum_cases: int
    crowd_catches_false_pass: int
    crowd_veto_gate_passes: int
    crowd_veto_false_passes: int
    reasons: tuple[str, ...] = ()

    def __post_init__(self) -> None:
        _require_non_empty(self.gate_version, "gate_version")
        _require_non_empty(self.generator_id, "generator_id")
        _require_non_empty(self.critic_id, "critic_id")
        if not isinstance(self.battery_digest, str) or not re.fullmatch(
            r"[0-9a-f]{64}", self.battery_digest
        ):
            raise ValueError(
                "battery_digest must be a sha256 hex digest of the "
                f"measured battery, got {self.battery_digest!r}"
            )
        if self.generator_id.strip() == self.critic_id.strip():
            raise ValueError("generator_id and critic_id must differ")
        if not isinstance(self.policy, AgreementGatePolicy):
            raise TypeError("policy must be an AgreementGatePolicy")
        if not isinstance(self.status, GateStatus):
            raise TypeError("status must be a GateStatus")
        for name in (
            "total_cases", "gate_passes", "false_passes", "joint_cases",
            "correct_agreements", "crowd_quorum_cases",
            "crowd_catches_false_pass", "crowd_veto_gate_passes",
            "crowd_veto_false_passes",
        ):
            _require_count(getattr(self, name), name)
        if self.false_passes > self.gate_passes:
            raise ValueError("false_passes exceeds gate_passes")
        if self.false_passes > self.joint_cases:
            raise ValueError("false_passes exceeds joint_cases")
        if self.correct_agreements + self.false_passes != self.gate_passes:
            raise ValueError(
                "gate_passes must equal correct_agreements + false_passes"
            )
        if self.gate_passes > self.total_cases or self.joint_cases > self.total_cases:
            raise ValueError("counts exceed total_cases")
        if not isinstance(self.modes, tuple) or not self.modes:
            raise ValueError("modes must be a non-empty tuple of ModeReport")
        if sum(m.joint_cases for m in self.modes) != self.joint_cases:
            raise ValueError("per-mode joint_cases do not sum to joint_cases")
        if sum(m.false_passes for m in self.modes) != self.false_passes:
            raise ValueError("per-mode false_passes do not sum to false_passes")
        if self.crowd_catches_false_pass > self.false_passes:
            raise ValueError("crowd_catches_false_pass exceeds false_passes")
        if self.crowd_veto_false_passes > self.false_passes:
            raise ValueError("crowd veto cannot create false passes")
        if self.crowd_veto_gate_passes > self.gate_passes:
            raise ValueError("crowd veto cannot create gate passes")
        if self.crowd_veto_false_passes > self.crowd_veto_gate_passes:
            raise ValueError("crowd_veto_false_passes exceeds crowd_veto_gate_passes")
        if self.crowd_quorum_cases > self.total_cases:
            raise ValueError("crowd_quorum_cases exceeds total_cases")
        if self.joint_cases + self.correct_agreements > self.total_cases:
            raise ValueError(
                "joint_cases and correct_agreements are disjoint and "
                "cannot sum past total_cases"
            )
        if self.crowd_veto_false_passes != (
            self.false_passes - self.crowd_catches_false_pass
        ):
            raise ValueError(
                "crowd_veto_false_passes must equal false_passes minus "
                "crowd_catches_false_pass"
            )
        vetoed = self.gate_passes - self.crowd_veto_gate_passes
        if not self.crowd_catches_false_pass <= vetoed <= (
            self.crowd_catches_false_pass + self.correct_agreements
        ):
            raise ValueError(
                "crowd veto count is incoherent: vetoed gate passes must "
                "be the caught false passes plus at most the correct "
                "agreements"
            )
        mode_names = [m.mode for m in self.modes]
        if len(set(mode_names)) != len(mode_names):
            raise ValueError(f"duplicate modes in report: {mode_names}")
        expected, expected_reasons = _derive_status(
            policy=self.policy,
            gate_passes=self.gate_passes,
            false_passes=self.false_passes,
            joint_cases=self.joint_cases,
            correct_agreements=self.correct_agreements,
            modes=self.modes,
        )
        if self.status is not expected:
            raise ValueError(
                f"status {self.status.value!r} does not match the status "
                f"the counts earn ({expected.value!r}); GATEABLE is "
                "measured, not claimed"
            )
        if tuple(self.reasons) != expected_reasons:
            raise ValueError(
                "reasons do not match the reasons the counts derive; "
                "the report record is computed, not narrated"
            )

    @property
    def false_pass_rate(self) -> float | None:
        """False passes over gate passes; None when the gate passed nothing."""
        if self.gate_passes == 0:
            return None
        return self.false_passes / self.gate_passes

    @property
    def false_pass_interval(self) -> tuple[float, float] | None:
        if self.gate_passes == 0:
            return None
        return wilson_interval(self.false_passes, self.gate_passes)

    @property
    def joint_pass_rate(self) -> float | None:
        """False passes over joint-misinterpretation cases."""
        if self.joint_cases == 0:
            return None
        return self.false_passes / self.joint_cases

    @property
    def joint_pass_interval(self) -> tuple[float, float] | None:
        if self.joint_cases == 0:
            return None
        return wilson_interval(self.false_passes, self.joint_cases)

    @property
    def crowd_veto_false_pass_rate(self) -> float | None:
        if self.crowd_veto_gate_passes == 0:
            return None
        return self.crowd_veto_false_passes / self.crowd_veto_gate_passes

    def to_dict(self) -> dict[str, object]:
        fp = self.false_pass_interval
        jp = self.joint_pass_interval
        return {
            "gate_version": self.gate_version,
            "battery_digest": self.battery_digest,
            "generator_id": self.generator_id,
            "critic_id": self.critic_id,
            "status": self.status.value,
            "policy": self.policy.to_dict(),
            "total_cases": self.total_cases,
            "gate_passes": self.gate_passes,
            "false_passes": self.false_passes,
            "joint_cases": self.joint_cases,
            "correct_agreements": self.correct_agreements,
            "false_pass_rate": self.false_pass_rate,
            "false_pass_interval": list(fp) if fp else None,
            "joint_pass_rate": self.joint_pass_rate,
            "joint_pass_interval": list(jp) if jp else None,
            "modes": [m.to_dict() for m in self.modes],
            "crowd_quorum_cases": self.crowd_quorum_cases,
            "crowd_catches_false_pass": self.crowd_catches_false_pass,
            "crowd_veto_gate_passes": self.crowd_veto_gate_passes,
            "crowd_veto_false_passes": self.crowd_veto_false_passes,
            "crowd_veto_false_pass_rate": self.crowd_veto_false_pass_rate,
            "reasons": list(self.reasons),
        }


def _derive_status(
    *,
    policy: AgreementGatePolicy,
    gate_passes: int,
    false_passes: int,
    joint_cases: int,
    correct_agreements: int,
    modes: tuple[ModeReport, ...],
) -> tuple[GateStatus, tuple[str, ...]]:
    reasons: list[str] = []
    if joint_cases < policy.min_joint_cases:
        reasons.append(
            f"joint_cases {joint_cases} below floor {policy.min_joint_cases}"
        )
    for mode in modes:
        if mode.joint_cases < policy.min_joint_cases_per_mode:
            reasons.append(
                f"mode {mode.mode!r} joint_cases {mode.joint_cases} below "
                f"floor {policy.min_joint_cases_per_mode}"
            )
    if correct_agreements < policy.min_correct_agreements:
        reasons.append(
            f"correct_agreements {correct_agreements} below floor "
            f"{policy.min_correct_agreements}"
        )
    if gate_passes == 0:
        reasons.append("gate passed no cases; false-pass rate is unmeasured")
    if reasons:
        return GateStatus.UNKNOWN, tuple(reasons)
    fp_upper = wilson_interval(false_passes, gate_passes)[1]
    if fp_upper > policy.max_false_pass_upper:
        reasons.append(
            f"false-pass upper bound {fp_upper:.4f} exceeds "
            f"{policy.max_false_pass_upper}"
        )
    jp_upper = wilson_interval(false_passes, joint_cases)[1]
    if jp_upper > policy.max_joint_pass_upper:
        reasons.append(
            f"joint-pass upper bound {jp_upper:.4f} exceeds "
            f"{policy.max_joint_pass_upper}"
        )
    for mode in modes:
        interval = mode.joint_pass_interval
        if interval is not None and interval[1] > policy.max_joint_pass_upper:
            reasons.append(
                f"mode {mode.mode!r} joint-pass upper bound "
                f"{interval[1]:.4f} exceeds {policy.max_joint_pass_upper}"
            )
    if reasons:
        return GateStatus.NOT_GATEABLE, tuple(reasons)
    return GateStatus.GATEABLE, ()


def evaluate_battery(
    battery: AgreementBattery,
    policy: AgreementGatePolicy | None = None,
) -> AgreementFalsePassReport:
    """Measure one gate version's agreement gate on its battery."""
    if not isinstance(battery, AgreementBattery):
        raise TypeError(f"battery must be an AgreementBattery, got {battery!r}")
    pol = policy if policy is not None else default_agreement_gate_policy()
    if not isinstance(pol, AgreementGatePolicy):
        raise TypeError(f"policy must be an AgreementGatePolicy, got {pol!r}")
    cases = battery.cases
    modes = tuple(
        ModeReport(
            mode=mode,
            joint_cases=sum(
                1 for c in cases
                if c.normalized_mode == mode and c.joint_misinterpretation
            ),
            false_passes=sum(
                1 for c in cases if c.normalized_mode == mode and c.false_pass
            ),
        )
        for mode in battery.normalized_modes
    )
    gate_passes = sum(1 for c in cases if c.gate_passes)
    false_passes = sum(1 for c in cases if c.false_pass)
    joint_cases = sum(1 for c in cases if c.joint_misinterpretation)
    correct = sum(1 for c in cases if c.correct_agreement)
    status, reasons = _derive_status(
        policy=pol,
        gate_passes=gate_passes,
        false_passes=false_passes,
        joint_cases=joint_cases,
        correct_agreements=correct,
        modes=modes,
    )
    veto_passes = 0
    veto_false = 0
    for case in cases:
        if case.gate_passes and case.crowd_verdict(pol.min_crowd_votes) is not False:
            veto_passes += 1
            if case.false_pass:
                veto_false += 1
    return AgreementFalsePassReport(
        gate_version=battery.gate_version,
        battery_digest=battery_digest(battery),
        generator_id=battery.generator_id,
        critic_id=battery.critic_id,
        policy=pol,
        status=status,
        total_cases=len(cases),
        gate_passes=gate_passes,
        false_passes=false_passes,
        joint_cases=joint_cases,
        correct_agreements=correct,
        modes=modes,
        crowd_quorum_cases=sum(
            1 for c in cases if c.crowd_verdict(pol.min_crowd_votes) is not None
        ),
        crowd_catches_false_pass=sum(
            1 for c in cases
            if c.false_pass and c.crowd_verdict(pol.min_crowd_votes) is False
        ),
        crowd_veto_gate_passes=veto_passes,
        crowd_veto_false_passes=veto_false,
        reasons=reasons,
    )


@dataclass(frozen=True)
class IndependentEvidence:
    """One independent signal about a case, beyond agreement itself."""

    kind: IndependentSignalKind
    endorses: bool
    detail: str

    def __post_init__(self) -> None:
        if not isinstance(self.kind, IndependentSignalKind):
            raise TypeError("kind must be an IndependentSignalKind")
        if not isinstance(self.endorses, bool):
            raise TypeError(f"endorses must be a bool, got {self.endorses!r}")
        _require_non_empty(self.detail, "evidence detail")


@dataclass(frozen=True)
class Confirmation:
    """The confirm/refuse record for one case, with the reason named."""

    case_id: str
    verdict: ConfirmationVerdict
    reasons: tuple[str, ...]

    def __post_init__(self) -> None:
        _require_non_empty(self.case_id, "case_id")
        if not isinstance(self.verdict, ConfirmationVerdict):
            raise TypeError("verdict must be a ConfirmationVerdict")
        if not isinstance(self.reasons, tuple):
            raise TypeError("reasons must be a tuple of strings")
        for reason in self.reasons:
            _require_non_empty(reason, "confirmation reason")
        if self.verdict is ConfirmationVerdict.CONFIRMED and self.reasons:
            raise ValueError("a CONFIRMED record carries no refusal reasons")
        if self.verdict is ConfirmationVerdict.REFUSED and not self.reasons:
            raise ValueError("a REFUSED record must name its reasons")

    def to_dict(self) -> dict[str, object]:
        return {
            "case_id": self.case_id,
            "verdict": self.verdict.value,
            "reasons": list(self.reasons),
        }


def confirm_case(
    battery: AgreementBattery,
    report: AgreementFalsePassReport,
    case_id: str,
    evidence: Sequence[IndependentEvidence] = (),
) -> Confirmation:
    """Decide whether one battery case may be confirmed.

    The case is looked up by id inside the battery the report measured,
    and the report must match that battery (gate version, generator,
    critic, declared modes): a case from another gate, another pair of
    readers, or no battery at all cannot borrow a GATEABLE status.
    Agreement alone can never confirm: with no independent evidence
    the verdict is REFUSED however clean the battery measured. The
    gate version must be GATEABLE, the case must pass the agreement
    gate, its recorded truth must not refute it, every supplied
    independent signal must endorse (a dissenting signal refuses, it
    is not averaged away), and a crowd endorsement must match the
    recorded crowd counts under the report policy's quorum.
    """
    if not isinstance(battery, AgreementBattery):
        raise TypeError(f"battery must be an AgreementBattery, got {battery!r}")
    if not isinstance(report, AgreementFalsePassReport):
        raise TypeError(f"report must be an AgreementFalsePassReport, got {report!r}")
    _require_non_empty(case_id, "case_id")
    reasons: list[str] = []
    if (
        report.gate_version != battery.gate_version
        or report.generator_id != battery.generator_id
        or report.critic_id != battery.critic_id
        or {m.mode for m in report.modes} != set(battery.normalized_modes)
        or report.battery_digest != battery_digest(battery)
    ):
        reasons.append(
            "report does not measure this battery (gate version, "
            "generator, critic, declared modes, or case set differ); "
            "a GATEABLE status cannot be borrowed across gates or "
            "case sets"
        )
    case = next((c for c in battery.cases if c.case_id == case_id), None)
    if case is None:
        reasons.append(
            f"case {case_id!r} is not in the measured battery; only "
            "recorded battery cases can be confirmed"
        )
        return Confirmation(
            case_id=case_id, verdict=ConfirmationVerdict.REFUSED,
            reasons=tuple(reasons),
        )
    if report.status is not GateStatus.GATEABLE:
        reasons.append(
            f"gate version {report.gate_version!r} is {report.status.value} "
            "on its battery; agreement from an unmeasured or refuted gate "
            "confirms nothing"
        )
    if not case.gate_passes:
        reasons.append("case does not pass the agreement gate")
    if case.truth is TruthLabel.WRONG:
        reasons.append(
            "recorded independent truth refutes this case; an agreed, "
            "accepted, truth-wrong answer is the false pass this "
            "battery exists to stop"
        )
    if not evidence:
        reasons.append(
            "agreement alone can never confirm; supply an independent "
            "signal (crowd, human label, or executable test)"
        )
    for item in evidence:
        if not isinstance(item, IndependentEvidence):
            raise TypeError(f"evidence must be IndependentEvidence, got {item!r}")
        if not item.endorses:
            reasons.append(
                f"independent signal {item.kind.value} dissents: {item.detail}"
            )
        if item.kind is IndependentSignalKind.CROWD:
            verdict = case.crowd_verdict(report.policy.min_crowd_votes)
            if verdict is not item.endorses:
                reasons.append(
                    "crowd evidence does not match the recorded crowd "
                    f"counts (likes={case.crowd_likes}, "
                    f"dislikes={case.crowd_dislikes}, quorum="
                    f"{report.policy.min_crowd_votes})"
                )
    verdict = (
        ConfirmationVerdict.REFUSED if reasons else ConfirmationVerdict.CONFIRMED
    )
    return Confirmation(case_id=case.case_id, verdict=verdict, reasons=tuple(reasons))


def require_confirmable(
    battery: AgreementBattery,
    report: AgreementFalsePassReport,
    case_id: str,
    evidence: Sequence[IndependentEvidence] = (),
) -> Confirmation:
    """confirm_case, raising AgreementNotGateableError on refusal."""
    confirmation = confirm_case(battery, report, case_id, evidence)
    if confirmation.verdict is ConfirmationVerdict.REFUSED:
        raise AgreementNotGateableError(
            f"case {case_id!r} refused: " + "; ".join(confirmation.reasons)
        )
    return confirmation


def render_report_summary(report: AgreementFalsePassReport) -> str:
    """One-line human summary; rates named with their denominators."""
    fp = report.false_pass_rate
    jp = report.joint_pass_rate
    fp_s = "unmeasured" if fp is None else f"{fp:.4f}"
    jp_s = "unmeasured" if jp is None else f"{jp:.4f}"
    return (
        f"gate {report.gate_version}: {report.status.value} "
        f"false_pass_rate={fp_s} ({report.false_passes}/{report.gate_passes} "
        f"gate passes) joint_pass_rate={jp_s} "
        f"({report.false_passes}/{report.joint_cases} joint cases) "
        f"crowd_catches={report.crowd_catches_false_pass}"
    )


def _str_field(raw: Mapping[str, object], key: str) -> str:
    value = raw[key]
    if not isinstance(value, str):
        raise TypeError(f"{key} must be a string, got {value!r}")
    return value


def _bool_field(raw: Mapping[str, object], key: str) -> bool:
    value = raw[key]
    if not isinstance(value, bool):
        raise TypeError(f"{key} must be a boolean, got {value!r}")
    return value


def _int_field(raw: Mapping[str, object], key: str, default: int) -> int:
    value = raw.get(key, default)
    if isinstance(value, bool) or not isinstance(value, int):
        raise TypeError(f"{key} must be an int, got {value!r}")
    return value


_CASE_KEYS = {
    "case_id", "mode", "generator_interpretation", "critic_interpretation",
    "critic_accepts", "truth", "truth_source", "crowd_likes", "crowd_dislikes",
}
_BATTERY_KEYS = {"gate_version", "generator_id", "critic_id", "declared_modes", "cases"}


def _case_from_mapping(raw: object) -> BatteryCase:
    if not isinstance(raw, Mapping) or not all(
        isinstance(k, str) for k in raw
    ):
        raise ValueError(f"case must be an object, got {raw!r}")
    unknown = set(raw) - _CASE_KEYS
    if unknown:
        raise ValueError(f"case has unknown keys {sorted(unknown)}")
    missing = _CASE_KEYS - {"crowd_likes", "crowd_dislikes"} - set(raw)
    if missing:
        raise ValueError(f"case is missing keys {sorted(missing)}")
    try:
        truth = TruthLabel(raw["truth"])
    except ValueError:
        raise ValueError(
            f"truth must be one of {[t.value for t in TruthLabel]}, "
            f"got {raw['truth']!r}"
        ) from None
    try:
        source = TruthSource(raw["truth_source"])
    except ValueError:
        raise ValueError(
            "truth_source must be one of "
            f"{[s.value for s in TruthSource]} (crowd is an eval signal, "
            f"never a truth source), got {raw['truth_source']!r}"
        ) from None
    return BatteryCase(
        case_id=_str_field(raw, "case_id"),
        mode=_str_field(raw, "mode"),
        generator_interpretation=_str_field(raw, "generator_interpretation"),
        critic_interpretation=_str_field(raw, "critic_interpretation"),
        critic_accepts=_bool_field(raw, "critic_accepts"),
        truth=truth,
        truth_source=source,
        crowd_likes=_int_field(raw, "crowd_likes", 0),
        crowd_dislikes=_int_field(raw, "crowd_dislikes", 0),
    )


def battery_from_json(text: str) -> AgreementBattery:
    """Parse a battery JSON document, strictly: unknown keys refused."""
    if not isinstance(text, str):
        raise TypeError(f"battery JSON must be a str, got {type(text).__name__}")
    raw: object = json.loads(text)
    if not isinstance(raw, Mapping) or not all(
        isinstance(k, str) for k in raw
    ):
        raise ValueError("battery must be a JSON object")
    unknown = set(raw) - _BATTERY_KEYS
    if unknown:
        raise ValueError(f"battery has unknown keys {sorted(unknown)}")
    missing = _BATTERY_KEYS - set(raw)
    if missing:
        raise ValueError(f"battery is missing keys {sorted(missing)}")
    modes_raw = raw["declared_modes"]
    if not isinstance(modes_raw, list) or not all(
        isinstance(m, str) for m in modes_raw
    ):
        raise ValueError("declared_modes must be a list of strings")
    cases_raw = raw["cases"]
    if not isinstance(cases_raw, list):
        raise TypeError("cases must be a list")
    return AgreementBattery(
        gate_version=_str_field(raw, "gate_version"),
        generator_id=_str_field(raw, "generator_id"),
        critic_id=_str_field(raw, "critic_id"),
        declared_modes=tuple(modes_raw),
        cases=tuple(_case_from_mapping(c) for c in cases_raw),
    )
