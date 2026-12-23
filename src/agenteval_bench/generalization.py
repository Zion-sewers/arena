"""Generalization guarantee gate for learned components (arena#54).

A learned component (router, judge, scorer) is a claim that behavior
measured on training data transfers to unseen data. Empirical risk
converges uniformly only with a capacity bound: sample size alone, and
test accuracy alone, are not a guarantee. This module makes that rule
executable:

* every learned component declares its sample size, its empirical risk,
  and a capacity statement (VC dimension, empirical Rademacher
  complexity, or a margin/radius pair);
* the generalization gap epsilon is COMPUTED here from those inputs,
  never accepted from the caller, so a component cannot declare its
  own bound into existence;
* a component with no capacity statement is UNVERIFIED, whatever its
  test accuracy says. Test accuracy is carried as a diagnostic field
  and is structurally unread by the gate;
* a computed bound that is vacuous (epsilon above the policy ceiling,
  or empirical risk + epsilon reaching 1) is UNVERIFIED, not a pass
  with a large number attached;
* judges must additionally declare a training margin. A judge trained
  without margin is UNVERIFIED even with a capacity bound, because
  margin is what keeps its decision boundary off the data it grades;
* only a VERIFIED record may gate anything (:func:`may_gate`,
  :func:`require_verified`), and the record enforces status/evidence
  consistency at construction, so a hand-built VERIFIED record without
  the computed bound behind it is refused before it can reach a gate.

Bound formulas (loss in [0, 1], confidence 1 - delta):
* VC [established]: epsilon = sqrt((d * (ln(2n/d) + 1) + ln(4/delta)) / n),
  the Vapnik-Chervonenkis uniform-convergence form. Requires n > d;
  at n <= d the capacity term swallows the sample and the statement
  is vacuous by construction.
* Rademacher [established]: epsilon = 2 * R_n + sqrt(ln(2/delta) / (2n)),
  symmetrization plus McDiarmid concentration.
* Margin [adaptation]: epsilon = sqrt(((R/gamma)^2 + ln(1/delta)) / n),
  the standard margin-bound shape with capacity proxy (R/gamma)^2 for
  data radius R and margin gamma. Constants are absorbed; the shape
  (capacity grows as margin shrinks, gap shrinks as sqrt(n)) is the
  part the gate relies on, and the policy ceiling is where a caller
  states how much gap it tolerates.

Everything is stdlib-only and deterministic. No network, no training:
declarations are supplied by the caller, the arithmetic and the
verdict are not.
"""

from __future__ import annotations

import json
import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Literal

ComponentKind = Literal["router", "judge", "scorer"]
BoundKind = Literal["vc_dimension", "rademacher", "margin"]
GeneralizationStatus = Literal["verified", "unverified"]

_COMPONENT_KINDS: tuple[ComponentKind, ...] = ("router", "judge", "scorer")
_BOUND_KINDS: tuple[BoundKind, ...] = ("vc_dimension", "rademacher", "margin")


class UnverifiedComponentError(ValueError):
    """A learned component asked to gate something without a bound.

    Raised by :func:`require_verified` for any status other than
    VERIFIED. A ValueError subclass so callers that already guard on
    value errors fail closed the same way.
    """


def _require_number(name: str, value: object) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise TypeError(f"{name} must be a number, got {value!r}")
    result = float(value)
    if not math.isfinite(result):
        raise ValueError(f"{name} must be finite, got {value!r}")
    return result


def _require_int(name: str, value: object) -> int:
    if isinstance(value, bool) or not isinstance(value, int):
        raise TypeError(f"{name} must be an int, got {value!r}")
    return value


@dataclass(frozen=True)
class BoundSpec:
    """One capacity statement, exactly one kind, no mixed fields.

    ``vc_dimension`` needs ``dimension``; ``rademacher`` needs
    ``rademacher_complexity``; ``margin`` needs ``radius`` and
    ``margin_gamma``. Fields belonging to another kind must stay
    None: a spec carrying two capacity stories at once is refused,
    because the gate would have to guess which one bounds the class.
    """

    kind: BoundKind
    dimension: int | None = None
    rademacher_complexity: float | None = None
    radius: float | None = None
    margin_gamma: float | None = None

    def __post_init__(self) -> None:
        if self.kind not in _BOUND_KINDS:
            raise ValueError(f"bound kind must be one of {_BOUND_KINDS}, got {self.kind!r}")
        supplied = {
            "dimension": self.dimension,
            "rademacher_complexity": self.rademacher_complexity,
            "radius": self.radius,
            "margin_gamma": self.margin_gamma,
        }
        required = {
            "vc_dimension": ("dimension",),
            "rademacher": ("rademacher_complexity",),
            "margin": ("radius", "margin_gamma"),
        }[self.kind]
        for field_name, value in supplied.items():
            if field_name in required and value is None:
                raise ValueError(f"{self.kind} bound requires {field_name}")
            if field_name not in required and value is not None:
                raise ValueError(
                    f"{self.kind} bound must not carry {field_name}; "
                    "one capacity statement per component"
                )
        if self.dimension is not None:
            dimension = _require_int("dimension", self.dimension)
            if dimension < 1:
                raise ValueError(f"dimension must be >= 1, got {dimension}")
        if self.rademacher_complexity is not None:
            complexity = _require_number(
                "rademacher_complexity", self.rademacher_complexity
            )
            # For a [0, 1]-valued loss class the empirical Rademacher
            # complexity cannot exceed 1/2; a larger declaration is
            # not a measurement of the class this gate bounds.
            if not 0.0 <= complexity <= 0.5:
                raise ValueError(
                    f"rademacher_complexity must be in [0, 0.5], got {complexity}"
                )
            object.__setattr__(self, "rademacher_complexity", complexity)
        if self.radius is not None:
            radius = _require_number("radius", self.radius)
            if radius <= 0.0:
                raise ValueError(f"radius must be > 0, got {radius}")
            object.__setattr__(self, "radius", radius)
        if self.margin_gamma is not None:
            gamma = _require_number("margin_gamma", self.margin_gamma)
            if gamma <= 0.0:
                raise ValueError(f"margin_gamma must be > 0, got {gamma}")
            object.__setattr__(self, "margin_gamma", gamma)


@dataclass(frozen=True)
class LearnedComponent:
    """Declaration of one learned component and its training evidence.

    ``test_accuracy`` is diagnostic only. The gate never reads it:
    accuracy on a test set is a point estimate over one sample, and
    the issue this module implements states plainly that test
    accuracy alone is not a guarantee.
    """

    name: str
    kind: ComponentKind
    n_train: int
    empirical_risk: float
    bound: BoundSpec | None = None
    margin_gamma: float | None = None
    test_accuracy: float | None = None

    def __post_init__(self) -> None:
        if not isinstance(self.name, str) or not self.name:
            raise ValueError("component name must be a non-empty string")
        if self.kind not in _COMPONENT_KINDS:
            raise ValueError(
                f"component kind must be one of {_COMPONENT_KINDS}, got {self.kind!r}"
            )
        n_train = _require_int("n_train", self.n_train)
        if n_train < 1:
            raise ValueError(f"n_train must be >= 1, got {n_train}")
        risk = _require_number("empirical_risk", self.empirical_risk)
        if not 0.0 <= risk <= 1.0:
            raise ValueError(f"empirical_risk must be in [0, 1], got {risk}")
        object.__setattr__(self, "empirical_risk", risk)
        if self.bound is not None and not isinstance(self.bound, BoundSpec):
            raise TypeError(f"bound must be a BoundSpec or None, got {self.bound!r}")
        if self.margin_gamma is not None:
            gamma = _require_number("margin_gamma", self.margin_gamma)
            if gamma <= 0.0:
                raise ValueError(f"margin_gamma must be > 0, got {gamma}")
            object.__setattr__(self, "margin_gamma", gamma)
        if self.test_accuracy is not None:
            accuracy = _require_number("test_accuracy", self.test_accuracy)
            if not 0.0 <= accuracy <= 1.0:
                raise ValueError(f"test_accuracy must be in [0, 1], got {accuracy}")
            object.__setattr__(self, "test_accuracy", accuracy)

    @property
    def declared_margin(self) -> float | None:
        """The training margin, from the component or its margin bound."""
        if self.margin_gamma is not None:
            return self.margin_gamma
        if self.bound is not None and self.bound.kind == "margin":
            return self.bound.margin_gamma
        return None


@dataclass(frozen=True)
class GeneralizationPolicy:
    """What counts as a guarantee.

    ``delta`` is the failure probability of the bound statement.
    ``max_gap`` is the largest computed epsilon that still counts as
    verified: a bound looser than the ceiling is a true statement
    that guarantees nothing useful, so it grades UNVERIFIED.
    """

    delta: float = 0.05
    max_gap: float = 0.10

    def __post_init__(self) -> None:
        delta = _require_number("delta", self.delta)
        if not 0.0 < delta < 1.0:
            raise ValueError(f"delta must be in (0, 1), got {delta}")
        object.__setattr__(self, "delta", delta)
        max_gap = _require_number("max_gap", self.max_gap)
        if not 0.0 < max_gap < 1.0:
            raise ValueError(f"max_gap must be in (0, 1), got {max_gap}")
        object.__setattr__(self, "max_gap", max_gap)


def default_generalization_policy() -> GeneralizationPolicy:
    return GeneralizationPolicy()


@dataclass(frozen=True)
class GeneralizationRecord:
    """The graded guarantee for one component.

    Construction enforces status/evidence consistency: VERIFIED
    requires a computed epsilon within the policy ceiling, a risk
    upper bound that is exactly empirical risk + epsilon and below
    1, a named capacity kind, a margin for judges, and no reasons.
    UNVERIFIED requires at least one named reason. A record that
    claims the status without the arithmetic is refused here, before
    any gate sees it.
    """

    name: str
    kind: ComponentKind
    status: GeneralizationStatus
    n_train: int
    empirical_risk: float
    delta: float
    max_gap: float
    bound_kind: BoundKind | None = None
    epsilon: float | None = None
    risk_upper_bound: float | None = None
    margin_gamma: float | None = None
    reasons: tuple[str, ...] = ()

    def __post_init__(self) -> None:
        if not isinstance(self.name, str) or not self.name:
            raise ValueError("record name must be a non-empty string")
        if self.kind not in _COMPONENT_KINDS:
            raise ValueError(f"record kind must be one of {_COMPONENT_KINDS}")
        if self.status not in ("verified", "unverified"):
            raise ValueError(f"record status must be verified or unverified, got {self.status!r}")
        n_train = _require_int("n_train", self.n_train)
        if n_train < 1:
            raise ValueError(f"n_train must be >= 1, got {n_train}")
        risk = _require_number("empirical_risk", self.empirical_risk)
        if not 0.0 <= risk <= 1.0:
            raise ValueError(f"empirical_risk must be in [0, 1], got {risk}")
        delta = _require_number("delta", self.delta)
        if not 0.0 < delta < 1.0:
            raise ValueError(f"delta must be in (0, 1), got {delta}")
        max_gap = _require_number("max_gap", self.max_gap)
        if not 0.0 < max_gap < 1.0:
            raise ValueError(f"max_gap must be in (0, 1), got {max_gap}")
        if self.bound_kind is not None and self.bound_kind not in _BOUND_KINDS:
            raise ValueError(f"bound_kind must be one of {_BOUND_KINDS} or None")
        if self.margin_gamma is not None:
            gamma = _require_number("margin_gamma", self.margin_gamma)
            if gamma <= 0.0:
                raise ValueError(f"margin_gamma must be > 0, got {gamma}")
        if not isinstance(self.reasons, tuple) or not all(
            isinstance(reason, str) and reason for reason in self.reasons
        ):
            raise ValueError("reasons must be a tuple of non-empty strings")
        if self.status == "verified":
            if self.reasons:
                raise ValueError("verified record must carry no reasons")
            if self.bound_kind is None:
                raise ValueError("verified record requires a bound_kind")
            if self.epsilon is None or self.risk_upper_bound is None:
                raise ValueError("verified record requires epsilon and risk_upper_bound")
            epsilon = _require_number("epsilon", self.epsilon)
            upper = _require_number("risk_upper_bound", self.risk_upper_bound)
            if not 0.0 < epsilon <= max_gap:
                raise ValueError(
                    f"verified epsilon must be in (0, max_gap], got {epsilon}"
                )
            if not math.isclose(upper, risk + epsilon, rel_tol=0.0, abs_tol=1e-12):
                raise ValueError(
                    "risk_upper_bound must equal empirical_risk + epsilon"
                )
            if upper >= 1.0:
                raise ValueError("verified risk_upper_bound must be < 1")
            if self.kind == "judge" and self.margin_gamma is None:
                raise ValueError("verified judge record requires a margin_gamma")
        else:
            if not self.reasons:
                raise ValueError("unverified record requires at least one reason")

    def to_dict(self) -> dict[str, object]:
        return {
            "name": self.name,
            "kind": self.kind,
            "status": self.status,
            "n_train": self.n_train,
            "empirical_risk": self.empirical_risk,
            "delta": self.delta,
            "max_gap": self.max_gap,
            "bound_kind": self.bound_kind,
            "epsilon": self.epsilon,
            "risk_upper_bound": self.risk_upper_bound,
            "margin_gamma": self.margin_gamma,
            "reasons": list(self.reasons),
        }


def _epsilon(bound: BoundSpec, n_train: int, delta: float) -> float | None:
    """Computed gap, or None when the statement is vacuous by shape."""
    if bound.kind == "vc_dimension":
        dimension = bound.dimension
        assert dimension is not None  # BoundSpec construction guarantees it
        if n_train <= dimension:
            return None
        capacity = dimension * (math.log(2.0 * n_train / dimension) + 1.0)
        return math.sqrt((capacity + math.log(4.0 / delta)) / n_train)
    if bound.kind == "rademacher":
        complexity = bound.rademacher_complexity
        assert complexity is not None
        return 2.0 * complexity + math.sqrt(math.log(2.0 / delta) / (2.0 * n_train))
    radius = bound.radius
    gamma = bound.margin_gamma
    assert radius is not None and gamma is not None
    capacity = (radius / gamma) ** 2
    return math.sqrt((capacity + math.log(1.0 / delta)) / n_train)


def assess(
    component: LearnedComponent,
    policy: GeneralizationPolicy | None = None,
) -> GeneralizationRecord:
    """Grade one component's generalization guarantee.

    ``component.test_accuracy`` is deliberately never read here.
    """
    active = policy if policy is not None else default_generalization_policy()
    reasons: list[str] = []
    epsilon: float | None = None
    bound_kind: BoundKind | None = None
    if component.bound is None:
        reasons.append(
            "no capacity bound declared: sample size and test accuracy "
            "alone are not a generalization guarantee"
        )
    else:
        bound_kind = component.bound.kind
        epsilon = _epsilon(component.bound, component.n_train, active.delta)
        if epsilon is None:
            reasons.append(
                f"vacuous bound: n_train={component.n_train} does not exceed "
                f"VC dimension {component.bound.dimension}"
            )
        elif epsilon > active.max_gap:
            reasons.append(
                f"bound too loose: epsilon={epsilon:.4f} exceeds "
                f"max_gap={active.max_gap:.4f} at n_train={component.n_train}"
            )
        elif component.empirical_risk + epsilon >= 1.0:
            reasons.append(
                "vacuous bound: empirical_risk + epsilon reaches 1, "
                "which excludes no outcome"
            )
    margin = component.declared_margin
    if component.kind == "judge" and margin is None:
        reasons.append(
            "judge declares no training margin: judges are trained with margin"
        )
    verified = not reasons
    return GeneralizationRecord(
        name=component.name,
        kind=component.kind,
        status="verified" if verified else "unverified",
        n_train=component.n_train,
        empirical_risk=component.empirical_risk,
        delta=active.delta,
        max_gap=active.max_gap,
        bound_kind=bound_kind,
        epsilon=epsilon,
        risk_upper_bound=(
            component.empirical_risk + epsilon if epsilon is not None else None
        ),
        margin_gamma=margin,
        reasons=tuple(reasons),
    )


def may_gate(record: GeneralizationRecord) -> bool:
    """True only for a VERIFIED record. Nothing else gates."""
    return record.status == "verified"


def require_verified(record: GeneralizationRecord) -> None:
    if not may_gate(record):
        raise UnverifiedComponentError(
            f"component {record.name!r} is UNVERIFIED and may not gate: "
            + "; ".join(record.reasons)
        )


@dataclass(frozen=True)
class RegistryReport:
    """Grades for a whole registry of learned components."""

    records: tuple[GeneralizationRecord, ...]

    def __post_init__(self) -> None:
        if not self.records:
            raise ValueError("registry report requires at least one record")
        names = [record.name for record in self.records]
        if len(set(names)) != len(names):
            raise ValueError("registry report records must have unique names")

    @property
    def all_verified(self) -> bool:
        return all(may_gate(record) for record in self.records)

    @property
    def unverified(self) -> tuple[GeneralizationRecord, ...]:
        return tuple(record for record in self.records if not may_gate(record))

    def summary(self) -> str:
        lines = [
            f"{record.name} ({record.kind}): {record.status.upper()}"
            + (
                f" epsilon={record.epsilon:.4f} "
                f"risk<={record.risk_upper_bound:.4f} "
                f"at confidence {1.0 - record.delta:.2f}"
                if record.epsilon is not None and record.risk_upper_bound is not None
                else ""
            )
            + (f" [{'; '.join(record.reasons)}]" if record.reasons else "")
            for record in self.records
        ]
        verdict = "ALL VERIFIED" if self.all_verified else "UNVERIFIED PRESENT"
        return "\n".join([*lines, f"registry: {verdict}"])

    def to_dict(self) -> dict[str, object]:
        return {
            "all_verified": self.all_verified,
            "records": [record.to_dict() for record in self.records],
        }


def assess_registry(
    components: Sequence[LearnedComponent],
    policy: GeneralizationPolicy | None = None,
) -> RegistryReport:
    """Grade every component; duplicates and empty registries refused.

    An empty registry verifies nothing, so it cannot pass a gate by
    having no unverified members.
    """
    if not components:
        raise ValueError("registry requires at least one component")
    names = [component.name for component in components]
    if len(set(names)) != len(names):
        duplicates = sorted({name for name in names if names.count(name) > 1})
        raise ValueError(f"duplicate component names in registry: {duplicates}")
    return RegistryReport(
        records=tuple(assess(component, policy) for component in components)
    )


_COMPONENT_KEYS = {
    "name",
    "kind",
    "n_train",
    "empirical_risk",
    "bound",
    "margin_gamma",
    "test_accuracy",
}
_BOUND_KEYS = {"kind", "dimension", "rademacher_complexity", "radius", "margin_gamma"}


def _bound_from_mapping(raw: object) -> BoundSpec:
    if not isinstance(raw, Mapping):
        raise TypeError(f"bound must be an object, got {raw!r}")
    unknown = set(raw) - _BOUND_KEYS
    if unknown:
        raise ValueError(f"unknown bound keys: {sorted(unknown)}")
    kind = raw.get("kind")
    if kind not in _BOUND_KINDS:
        raise ValueError(f"bound kind must be one of {_BOUND_KINDS}, got {kind!r}")
    assert isinstance(kind, str)
    return BoundSpec(
        kind=kind,  # type: ignore[arg-type]
        dimension=raw.get("dimension"),  # type: ignore[arg-type]
        rademacher_complexity=raw.get("rademacher_complexity"),  # type: ignore[arg-type]
        radius=raw.get("radius"),  # type: ignore[arg-type]
        margin_gamma=raw.get("margin_gamma"),  # type: ignore[arg-type]
    )


def components_from_json(text: str) -> tuple[LearnedComponent, ...]:
    """Parse a component registry from JSON, strictly.

    Unknown keys, stringly numbers, bools in numeric fields, and
    non-integer sample sizes are refused at this boundary; the typed
    constructors re-check every value, so nothing reaches the gate
    that the in-code path would have refused.
    """
    parsed: object = json.loads(text)
    if not isinstance(parsed, list):
        raise TypeError("component registry JSON must be a list")
    components: list[LearnedComponent] = []
    for entry in parsed:
        if not isinstance(entry, Mapping):
            raise TypeError(f"component entry must be an object, got {entry!r}")
        unknown = set(entry) - _COMPONENT_KEYS
        if unknown:
            raise ValueError(f"unknown component keys: {sorted(unknown)}")
        for required_key in ("name", "kind", "n_train", "empirical_risk"):
            if required_key not in entry:
                raise ValueError(f"component entry missing {required_key}")
        raw_bound = entry.get("bound")
        components.append(
            LearnedComponent(
                name=entry["name"],  # type: ignore[arg-type]
                kind=entry["kind"],  # type: ignore[arg-type]
                n_train=entry["n_train"],  # type: ignore[arg-type]
                empirical_risk=entry["empirical_risk"],  # type: ignore[arg-type]
                bound=_bound_from_mapping(raw_bound) if raw_bound is not None else None,
                margin_gamma=entry.get("margin_gamma"),  # type: ignore[arg-type]
                test_accuracy=entry.get("test_accuracy"),  # type: ignore[arg-type]
            )
        )
    return tuple(components)
