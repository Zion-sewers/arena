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
* judges must additionally declare a training margin with its scale
  (margin and data radius, ratio at or above the policy floor). A
  judge trained without margin, or with a margin that is negligible
  at its data scale, is UNVERIFIED even with a capacity bound,
  because margin is what keeps its decision boundary off the data
  it grades;
* only a VERIFIED record may gate anything (:func:`may_gate`,
  :func:`require_verified`), the gate type-checks its input and
  enforces the policy ceilings at the gate seam, and the record
  carries its full capacity statement and re-derives epsilon at
  construction, so a hand-built VERIFIED record whose epsilon does
  not follow from its declared bound is refused before any gate
  sees it. A record verified under a looser-than-default policy
  does not gate under the default policy: policy shopping is
  refused at the seam, not left to caller memory.

Bound formulas (loss in [0, 1], confidence 1 - delta):
* VC [established]: epsilon = sqrt(8/n * (d * ln(2en/d) + ln(4/delta))),
  the two-sided uniform-convergence bound for 0-1 loss over a
  binary-valued class in
  Shalev-Shwartz and Ben-David, Understanding Machine Learning,
  Theorem 6.11 with the Sauer growth bound: with probability at
  least 1 - delta, sup over the class of |risk - empirical risk|
  is at most epsilon. Requires n > d; at n <= d the capacity term
  swallows the sample and the statement is vacuous by construction.
* Rademacher [established]: epsilon = 2 * R_n + 3 * sqrt(ln(2/delta) / (2n)),
  the empirical-complexity form (Mohri et al.): the empirical
  complexity itself must concentrate, which is what the factor 3
  pays for. The expected-complexity form with factor 1 would
  understate the gap for a measured R_n.
* Margin [adaptation]: epsilon = sqrt(((R/gamma)^2 + ln(1/delta)) / n),
  where the empirical risk beside a margin bound must be the
  empirical margin loss at gamma, not plain 0-1 risk; supplying 0-1
  risk understates the bound. The Rademacher input likewise must be
  the complexity of the loss class, not the hypothesis class;
  supplying the latter understates the gap by the Lipschitz factor.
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
from enum import StrEnum


class ComponentKind(StrEnum):
    ROUTER = "router"
    JUDGE = "judge"
    SCORER = "scorer"


class BoundKind(StrEnum):
    VC_DIMENSION = "vc_dimension"
    RADEMACHER = "rademacher"
    MARGIN = "margin"


class GeneralizationStatus(StrEnum):
    VERIFIED = "verified"
    UNVERIFIED = "unverified"


#: Sample sizes and dimensions above this are not measurements; the
#: cap also keeps the bound arithmetic inside float range.
MAX_COUNT = 10**18


class UnverifiedComponentError(ValueError):
    """A learned component asked to gate something without a bound.

    Raised by :func:`require_verified` for any status other than
    VERIFIED. A ValueError subclass so callers that already guard on
    value errors fail closed the same way.
    """


def _require_number(name: str, value: object) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise TypeError(f"{name} must be a number, got {value!r}")
    try:
        result = float(value)
    except OverflowError:
        raise ValueError(f"{name} must be finite, got a huge integer") from None
    if not math.isfinite(result):
        raise ValueError(f"{name} must be finite, got {value!r}")
    return result


def _require_int(name: str, value: object) -> int:
    if type(value) is not int:
        raise TypeError(f"{name} must be exactly int, got {value!r}")
    return value


class _Final:
    def __init_subclass__(cls, **kwargs: object) -> None:
        if cls.__bases__ != (_Final,):
            raise TypeError(f"{cls.__bases__[0].__name__} is final and cannot be subclassed")


def _require_exact(name: str, value: object, cls: type) -> None:
    # Subclasses can override field access with setter properties and
    # mint values their stored fields lack. Seams take exact types.
    if type(value) is not cls:
        raise TypeError(f"{name} must be exactly {cls.__name__}, got {type(value).__name__}")


@dataclass(frozen=True)
class BoundSpec(_Final):
    """One capacity statement, exactly one kind, no mixed fields.

    ``vc_dimension`` needs ``dimension``; ``rademacher`` needs
    ``rademacher_complexity``; ``margin`` needs ``radius`` and
    ``margin_gamma``. Fields belonging to another kind must stay
    None: a spec carrying two capacity stories at once is refused,
    because the gate would have to guess which one bounds the class.
    """

    kind: BoundKind
    loss_kind: str | None = None
    dimension: int | None = None
    rademacher_complexity: float | None = None
    radius: float | None = None
    margin_gamma: float | None = None

    def __post_init__(self) -> None:
        try:
            object.__setattr__(self, "kind", BoundKind(self.kind))
        except ValueError:
            raise ValueError(
                f"bound kind must be one of {[k.value for k in BoundKind]}, got {self.kind!r}"
            ) from None
        expected_loss_kind = {
            BoundKind.VC_DIMENSION: "binary_0_1",
            BoundKind.MARGIN: "margin_loss_at_gamma",
            BoundKind.RADEMACHER: "loss_class",
        }[self.kind]
        if self.loss_kind != expected_loss_kind:
            raise ValueError(
                f"{self.kind} bound requires loss_kind={expected_loss_kind!r}, "
                f"got {self.loss_kind!r}: the bound premise is part of the type"
            )
        supplied = {
            "dimension": self.dimension,
            "rademacher_complexity": self.rademacher_complexity,
            "radius": self.radius,
            "margin_gamma": self.margin_gamma,
        }
        required = {
            BoundKind.VC_DIMENSION: ("dimension",),
            BoundKind.RADEMACHER: ("rademacher_complexity",),
            BoundKind.MARGIN: ("radius", "margin_gamma"),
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
            object.__setattr__(self, "dimension", dimension)
            if dimension < 1:
                raise ValueError(f"dimension must be >= 1, got {dimension}")
            if dimension > MAX_COUNT:
                raise ValueError(f"dimension must be <= {MAX_COUNT}, got {dimension}")
        if self.rademacher_complexity is not None:
            complexity = _require_number("rademacher_complexity", self.rademacher_complexity)
            # For a [0, 1]-valued loss class the empirical Rademacher
            # complexity cannot exceed 1/2; a larger declaration is
            # not a measurement of the class this gate bounds.
            if not 0.0 <= complexity <= 0.5:
                raise ValueError(f"rademacher_complexity must be in [0, 0.5], got {complexity}")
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
        if (
            self.radius is not None
            and self.margin_gamma is not None
            and self.margin_gamma > self.radius
        ):
            # For a unit-norm classifier the margin cannot exceed the
            # data radius; a larger declaration is not a measurement.
            raise ValueError("margin_gamma must not exceed radius")


@dataclass(frozen=True)
class LearnedComponent(_Final):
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
    margin_radius: float | None = None
    test_accuracy: float | None = None

    def __post_init__(self) -> None:
        if not isinstance(self.name, str) or not self.name:
            raise ValueError("component name must be a non-empty string")
        object.__setattr__(self, "name", str(self.name))
        if "\n" in self.name or "\r" in self.name:
            raise ValueError("name must not contain newlines")
        try:
            object.__setattr__(self, "kind", ComponentKind(self.kind))
        except ValueError:
            raise ValueError(
                f"component kind must be one of "
                f"{[k.value for k in ComponentKind]}, got {self.kind!r}"
            ) from None
        n_train = _require_int("n_train", self.n_train)
        object.__setattr__(self, "n_train", n_train)
        if n_train < 1:
            raise ValueError(f"n_train must be >= 1, got {n_train}")
        if n_train > MAX_COUNT:
            raise ValueError(f"n_train must be <= {MAX_COUNT}, got {n_train}")
        risk = _require_number("empirical_risk", self.empirical_risk)
        if not 0.0 <= risk <= 1.0:
            raise ValueError(f"empirical_risk must be in [0, 1], got {risk}")
        object.__setattr__(self, "empirical_risk", risk)
        if self.bound is not None:
            _require_exact("bound", self.bound, BoundSpec)
        if self.margin_gamma is not None:
            gamma = _require_number("margin_gamma", self.margin_gamma)
            if gamma <= 0.0:
                raise ValueError(f"margin_gamma must be > 0, got {gamma}")
            object.__setattr__(self, "margin_gamma", gamma)
        if self.margin_radius is not None:
            radius = _require_number("margin_radius", self.margin_radius)
            if radius <= 0.0:
                raise ValueError(f"margin_radius must be > 0, got {radius}")
            object.__setattr__(self, "margin_radius", radius)
        if (
            self.margin_gamma is not None
            and self.margin_radius is not None
            and self.margin_gamma > self.margin_radius
        ):
            raise ValueError("margin_gamma must not exceed margin_radius")
        if self.bound is not None and self.bound.kind is BoundKind.MARGIN:
            # One margin story: a component-level margin that disagrees
            # with the margin bound would document a bound that was not
            # the one computed.
            if self.margin_gamma is not None and self.margin_gamma != self.bound.margin_gamma:
                raise ValueError("margin_gamma disagrees with the margin bound's margin_gamma")
            if self.margin_radius is not None and self.margin_radius != self.bound.radius:
                raise ValueError("margin_radius disagrees with the margin bound's radius")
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
        if self.bound is not None and self.bound.kind is BoundKind.MARGIN:
            return self.bound.margin_gamma
        return None

    @property
    def declared_margin_radius(self) -> float | None:
        """The data radius the margin is measured against, if declared."""
        if self.margin_radius is not None:
            return self.margin_radius
        if self.bound is not None and self.bound.kind is BoundKind.MARGIN:
            return self.bound.radius
        return None


@dataclass(frozen=True)
class GeneralizationPolicy(_Final):
    """What counts as a guarantee.

    ``delta`` is the failure probability of the bound statement.
    ``max_gap`` is the largest computed epsilon that still counts as
    verified: a bound looser than the ceiling is a true statement
    that guarantees nothing useful, so it grades UNVERIFIED.
    ``allow_margin_shape_only`` states whether a margin bound, whose
    constants are absorbed, may gate at all; the record carries the
    shape-only marker either way, so no consumer mistakes it for an
    established bound. ``max_risk_upper_bound`` caps the certified
    risk itself, so
    VERIFIED never stamps a component whose bound still allows it
    to be wrong most of the time. ``min_judge_margin_ratio`` is the
    smallest margin-to-radius ratio that counts as trained with
    margin. The ceilings have floors of their own: a policy asking
    for confidence below 50% or a gap ceiling above 0.5 is not a
    guarantee policy and is refused at construction.
    """

    delta: float = 0.05
    max_gap: float = 0.10
    max_risk_upper_bound: float = 0.35
    min_judge_margin_ratio: float = 0.01
    allow_margin_shape_only: bool = True

    def __post_init__(self) -> None:
        delta = _require_number("delta", self.delta)
        if not 0.0 < delta <= 0.5:
            raise ValueError(f"delta must be in (0, 0.5], got {delta}")
        object.__setattr__(self, "delta", delta)
        max_gap = _require_number("max_gap", self.max_gap)
        object.__setattr__(self, "max_gap", max_gap)
        if not 0.0 < max_gap <= 0.5:
            raise ValueError(f"max_gap must be in (0, 0.5], got {max_gap}")
        object.__setattr__(self, "max_gap", max_gap)
        max_risk = _require_number("max_risk_upper_bound", self.max_risk_upper_bound)
        object.__setattr__(self, "max_risk_upper_bound", max_risk)
        if not 0.0 < max_risk < 1.0:
            raise ValueError(f"max_risk_upper_bound must be in (0, 1), got {max_risk}")
        object.__setattr__(self, "max_risk_upper_bound", max_risk)
        ratio = _require_number("min_judge_margin_ratio", self.min_judge_margin_ratio)
        if not 0.0 < ratio <= 1.0:
            raise ValueError(f"min_judge_margin_ratio must be in (0, 1], got {ratio}")
        object.__setattr__(self, "min_judge_margin_ratio", ratio)
        if not isinstance(self.allow_margin_shape_only, bool):
            raise TypeError("allow_margin_shape_only must be a bool")


def default_generalization_policy() -> GeneralizationPolicy:
    return GeneralizationPolicy()


def _epsilon(bound: BoundSpec, n_train: int, delta: float) -> float | None:
    """Computed gap, or None when the statement is vacuous by shape."""
    if bound.kind is BoundKind.VC_DIMENSION:
        dimension = bound.dimension
        assert dimension is not None  # BoundSpec construction guarantees it
        if n_train <= dimension:
            return None
        capacity = dimension * math.log(2.0 * math.e * n_train / dimension)
        return math.sqrt(8.0 / n_train * (capacity + math.log(4.0 / delta)))
    if bound.kind is BoundKind.RADEMACHER:
        complexity = bound.rademacher_complexity
        assert complexity is not None
        return 2.0 * complexity + 3.0 * math.sqrt(math.log(2.0 / delta) / (2.0 * n_train))
    radius = bound.radius
    gamma = bound.margin_gamma
    assert radius is not None and gamma is not None
    try:
        capacity = (radius / gamma) ** 2
    except OverflowError:
        return math.inf
    return math.sqrt((capacity + math.log(1.0 / delta)) / n_train)


@dataclass(frozen=True)
class GeneralizationRecord(_Final):
    """The graded guarantee for one component.

    The record carries its full capacity statement (``bound``) and
    re-derives epsilon from bound + n_train + delta at construction:
    a record whose epsilon does not follow from its declared bound
    is refused, so VERIFIED cannot be hand-built around arithmetic
    that was never computed. VERIFIED additionally requires epsilon
    within the policy ceiling, a risk upper bound that is exactly
    empirical risk + epsilon and within the risk ceiling, a judge
    margin at scale, and no reasons. UNVERIFIED requires at least
    one named reason.
    """

    name: str
    kind: ComponentKind
    status: GeneralizationStatus
    n_train: int
    empirical_risk: float
    delta: float
    max_gap: float
    max_risk_upper_bound: float
    min_judge_margin_ratio: float = 0.01
    bound: BoundSpec | None = None
    epsilon: float | None = None
    risk_upper_bound: float | None = None
    margin_gamma: float | None = None
    margin_radius: float | None = None
    reasons: tuple[str, ...] = ()

    def __post_init__(self) -> None:
        if not isinstance(self.name, str) or not self.name:
            raise ValueError("record name must be a non-empty string")
        object.__setattr__(self, "name", str(self.name))
        if "\n" in self.name or "\r" in self.name:
            raise ValueError("name must not contain newlines")
        try:
            object.__setattr__(self, "kind", ComponentKind(self.kind))
            object.__setattr__(self, "status", GeneralizationStatus(self.status))
        except ValueError:
            raise ValueError("record kind/status must be valid enum values") from None
        n_train = _require_int("n_train", self.n_train)
        object.__setattr__(self, "n_train", n_train)
        if not 1 <= n_train <= MAX_COUNT:
            raise ValueError(f"n_train must be in [1, {MAX_COUNT}], got {n_train}")
        risk = _require_number("empirical_risk", self.empirical_risk)
        object.__setattr__(self, "empirical_risk", risk)
        if not 0.0 <= risk <= 1.0:
            raise ValueError(f"empirical_risk must be in [0, 1], got {risk}")
        delta = _require_number("delta", self.delta)
        object.__setattr__(self, "delta", delta)
        if not 0.0 < delta <= 0.5:
            raise ValueError(f"delta must be in (0, 0.5], got {delta}")
        max_gap = _require_number("max_gap", self.max_gap)
        object.__setattr__(self, "max_gap", max_gap)
        if not 0.0 < max_gap <= 0.5:
            raise ValueError(f"max_gap must be in (0, 0.5], got {max_gap}")
        max_risk = _require_number("max_risk_upper_bound", self.max_risk_upper_bound)
        object.__setattr__(self, "max_risk_upper_bound", max_risk)
        if not 0.0 < max_risk < 1.0:
            raise ValueError(f"max_risk_upper_bound must be in (0, 1), got {max_risk}")
        if self.bound is not None:
            _require_exact("bound", self.bound, BoundSpec)
        floor = _require_number("min_judge_margin_ratio", self.min_judge_margin_ratio)
        object.__setattr__(self, "min_judge_margin_ratio", floor)
        if not 0.0 < floor <= 1.0:
            raise ValueError(f"min_judge_margin_ratio must be in (0, 1], got {floor}")
        # Normalize to plain float BEFORE any comparison: a float
        # subclass with lying __eq__ must not clear the disagreement
        # check and then normalize to a different margin.
        for field_name, value in (
            ("margin_gamma", self.margin_gamma),
            ("margin_radius", self.margin_radius),
        ):
            if value is not None:
                plain = _require_number(field_name, value)
                object.__setattr__(self, field_name, plain)
                if plain <= 0.0:
                    raise ValueError(f"{field_name} must be > 0, got {value}")
        if self.bound is not None and self.bound.kind is BoundKind.MARGIN:
            # The record documents one margin: its fields must be the
            # bound's, not a restatement that clears the floor the
            # bound itself fails.
            if self.margin_gamma != self.bound.margin_gamma:
                raise ValueError("record margin_gamma disagrees with the margin bound")
            if self.margin_radius != self.bound.radius:
                raise ValueError("record margin_radius disagrees with the margin bound")
        if not isinstance(self.reasons, tuple):
            raise TypeError("reasons must be a tuple of non-empty strings")
        raw_reasons = [r for r in tuple.__iter__(self.reasons)]
        if not all(type(r) is str for r in raw_reasons):
            raise TypeError("reasons must be plain strings")
        plain_reasons = tuple(raw_reasons)
        if not all(plain_reasons):
            raise ValueError("reasons must be a tuple of non-empty strings")
        object.__setattr__(self, "reasons", plain_reasons)
        # Re-derive: epsilon on the record must be the epsilon of the
        # declared bound, recomputed here, not a number the caller
        # found convenient.
        derived = _epsilon(self.bound, n_train, delta) if self.bound is not None else None
        if derived is not None and not math.isfinite(derived):
            derived = None
        if self.epsilon is None:
            if derived is not None and self.status is GeneralizationStatus.VERIFIED:
                raise ValueError("verified record requires epsilon")
        else:
            epsilon = _require_number("epsilon", self.epsilon)
            object.__setattr__(self, "epsilon", epsilon)
            if derived is None:
                raise ValueError(
                    "epsilon present but no finite bound derives it: "
                    "a bound must be declared and non-vacuous in shape"
                )
            if not math.isclose(epsilon, derived, rel_tol=1e-12, abs_tol=1e-15):
                raise ValueError(
                    f"epsilon {epsilon} does not follow from the declared bound (derived {derived})"
                )
        if self.risk_upper_bound is not None:
            upper = _require_number("risk_upper_bound", self.risk_upper_bound)
            object.__setattr__(self, "risk_upper_bound", upper)
            if self.epsilon is None:
                raise ValueError("risk_upper_bound requires epsilon")
            if not math.isclose(upper, risk + self.epsilon, rel_tol=0.0, abs_tol=1e-12):
                raise ValueError("risk_upper_bound must equal empirical_risk + epsilon")
        if self.status is GeneralizationStatus.VERIFIED:
            if self.reasons:
                raise ValueError("verified record must carry no reasons")
            if self.bound is None:
                raise ValueError("verified record requires a bound")
            if self.epsilon is None or self.risk_upper_bound is None:
                raise ValueError("verified record requires epsilon and risk_upper_bound")
            if not 0.0 < self.epsilon <= max_gap:
                raise ValueError(f"verified epsilon must be in (0, max_gap], got {self.epsilon}")
            if self.risk_upper_bound > max_risk:
                raise ValueError("verified risk_upper_bound exceeds max_risk_upper_bound")
            if self.kind is ComponentKind.JUDGE:
                if self.margin_gamma is None or self.margin_radius is None:
                    raise ValueError(
                        "verified judge record requires margin_gamma and margin_radius"
                    )
                if self.margin_gamma > self.margin_radius:
                    raise ValueError("verified judge margin exceeds its radius")
                if self.margin_gamma / self.margin_radius < floor:
                    raise ValueError("verified judge margin ratio is below the policy floor")
        else:
            if not self.reasons:
                raise ValueError("unverified record requires at least one reason")

    @property
    def bound_kind(self) -> BoundKind | None:
        return self.bound.kind if self.bound is not None else None

    @property
    def bound_shape_only(self) -> bool:
        """True when epsilon is a margin shape, not an established bound."""
        return self.bound_kind is BoundKind.MARGIN

    def to_dict(self) -> dict[str, object]:
        bound: dict[str, object] | None = None
        if self.bound is not None:
            bound = {
                "kind": self.bound.kind.value,
                "loss_kind": self.bound.loss_kind,
                "dimension": self.bound.dimension,
                "rademacher_complexity": self.bound.rademacher_complexity,
                "radius": self.bound.radius,
                "margin_gamma": self.bound.margin_gamma,
            }
        return {
            "name": self.name,
            "kind": self.kind.value,
            "status": self.status.value,
            "n_train": self.n_train,
            "empirical_risk": self.empirical_risk,
            "delta": self.delta,
            "max_gap": self.max_gap,
            "max_risk_upper_bound": self.max_risk_upper_bound,
            "bound": bound,
            "epsilon": self.epsilon,
            "risk_upper_bound": self.risk_upper_bound,
            "margin_gamma": self.margin_gamma,
            "margin_radius": self.margin_radius,
            "min_judge_margin_ratio": self.min_judge_margin_ratio,
            "bound_shape_only": self.bound_shape_only,
            "reasons": list(self.reasons),
        }


def assess(
    component: LearnedComponent,
    policy: GeneralizationPolicy | None = None,
) -> GeneralizationRecord:
    """Grade one component's generalization guarantee.

    ``component.test_accuracy`` is deliberately never read here.
    """
    _require_exact("component", component, LearnedComponent)
    if policy is not None:
        _require_exact("policy", policy, GeneralizationPolicy)
    active = policy if policy is not None else default_generalization_policy()
    reasons: list[str] = []
    if (
        component.bound is not None
        and component.bound.kind is BoundKind.VC_DIMENSION
        and component.bound.loss_kind != "binary_0_1"
    ):
        reasons.append(
            "VC bound scope undeclared: VC dimension bounds 0-1 loss over a "
            "binary-valued class; declare loss_kind=binary_0_1 or use "
            "pseudo-dimension for graded loss"
        )
    if (
        component.bound is not None
        and component.bound.kind is BoundKind.MARGIN
        and not active.allow_margin_shape_only
    ):
        reasons.append(
            "margin bound is shape-only and the assessing policy does not "
            "allow shape-only bounds to verify"
        )
    epsilon: float | None = None
    if component.bound is None:
        reasons.append(
            "no capacity bound declared: sample size and test accuracy "
            "alone are not a generalization guarantee"
        )
    else:
        raw_epsilon = _epsilon(component.bound, component.n_train, active.delta)
        if raw_epsilon is None:
            reasons.append(
                f"vacuous bound: n_train={component.n_train} does not exceed "
                f"VC dimension {component.bound.dimension}"
            )
        elif not math.isfinite(raw_epsilon):
            reasons.append(
                "vacuous bound: capacity term overflows float range at the declared margin scale"
            )
        else:
            epsilon = raw_epsilon
            if epsilon > active.max_gap:
                # required_n promises a pass at that n, so only print
                # it when no other reason (judge margin floor, shape-
                # only refusal) would still block verification there.
                declared_gamma = component.margin_gamma
                declared_radius = component.margin_radius
                if component.bound.kind is BoundKind.MARGIN:
                    if declared_gamma is None:
                        declared_gamma = component.bound.margin_gamma
                    if declared_radius is None:
                        declared_radius = component.bound.radius
                judge_blocked = component.kind is ComponentKind.JUDGE and (
                    declared_gamma is None
                    or declared_radius is None
                    or declared_gamma / declared_radius < active.min_judge_margin_ratio
                )
                needed = (
                    None
                    if judge_blocked
                    else required_n(
                        component.bound,
                        active,
                        component.empirical_risk,
                        component_kind=(
                            component.kind if component.bound.kind is BoundKind.MARGIN else None
                        ),
                    )
                )
                remediation = (
                    f"; required_n={needed} at the declared capacity"
                    if needed is not None
                    else "; no n verifies at the declared capacity"
                )
                reasons.append(
                    f"bound too loose: epsilon={epsilon:.4f} exceeds "
                    f"max_gap={active.max_gap:.4f} at n_train={component.n_train}" + remediation
                )
            elif component.empirical_risk + epsilon > active.max_risk_upper_bound:
                reasons.append(
                    f"certified risk too high: empirical_risk + epsilon = "
                    f"{component.empirical_risk + epsilon:.4f} exceeds "
                    f"max_risk_upper_bound={active.max_risk_upper_bound:.4f}"
                )
    # Read fields, not the convenience properties: a subclass
    # overriding a property must not mint a margin its fields lack.
    margin = component.margin_gamma
    margin_radius = component.margin_radius
    if component.bound is not None and component.bound.kind is BoundKind.MARGIN:
        if margin is None:
            margin = component.bound.margin_gamma
        if margin_radius is None:
            margin_radius = component.bound.radius
    if component.kind is ComponentKind.JUDGE:
        if margin is None or margin_radius is None:
            reasons.append(
                "judge declares no training margin at scale: judges are "
                "trained with margin, stated against a data radius"
            )
        elif margin / margin_radius < active.min_judge_margin_ratio:
            reasons.append(
                f"judge margin negligible at data scale: "
                f"gamma/radius={margin / margin_radius:.2e} below floor "
                f"{active.min_judge_margin_ratio:.2e}"
            )
    verified = not reasons
    return GeneralizationRecord(
        name=component.name,
        kind=component.kind,
        status=(GeneralizationStatus.VERIFIED if verified else GeneralizationStatus.UNVERIFIED),
        n_train=component.n_train,
        empirical_risk=component.empirical_risk,
        delta=active.delta,
        max_gap=active.max_gap,
        max_risk_upper_bound=active.max_risk_upper_bound,
        min_judge_margin_ratio=active.min_judge_margin_ratio,
        bound=component.bound,
        epsilon=epsilon,
        risk_upper_bound=(component.empirical_risk + epsilon if epsilon is not None else None),
        margin_gamma=margin,
        margin_radius=margin_radius,
        reasons=tuple(reasons),
    )


def required_n(
    bound: BoundSpec,
    policy: GeneralizationPolicy | None = None,
    empirical_risk: float = 0.0,
    component_kind: ComponentKind | str | None = None,
) -> int | None:
    """Smallest n at which this capacity statement would verify.

    The remediation number for a too-loose bound: collect this many
    samples, at the declared capacity and empirical risk, and the
    gate passes. None when no n can verify (a Rademacher floor
    2 * R_n already above the gap ceiling).
    """
    _require_exact("bound", bound, BoundSpec)
    if policy is not None:
        _require_exact("policy", policy, GeneralizationPolicy)
    active = policy if policy is not None else default_generalization_policy()
    kind = ComponentKind(component_kind) if component_kind is not None else None
    if kind is ComponentKind.JUDGE and bound.kind is not BoundKind.MARGIN:
        return None  # judge margin lives outside this bound; no n alone passes
    if bound.kind is BoundKind.MARGIN and not active.allow_margin_shape_only:
        return None  # no n verifies a shape-only bound the policy refuses
    if bound.kind is BoundKind.MARGIN and kind is ComponentKind.JUDGE:
        assert bound.radius is not None and bound.margin_gamma is not None
        if bound.margin_gamma / bound.radius < active.min_judge_margin_ratio:
            return None  # no n cures a judge margin below the floor
    risk = _require_number("empirical_risk", empirical_risk)
    if not 0.0 <= risk <= 1.0:
        raise ValueError(f"empirical_risk must be in [0, 1], got {risk}")

    def verifies(n_train: int) -> bool:
        epsilon = _epsilon(bound, n_train, active.delta)
        return (
            epsilon is not None
            and math.isfinite(epsilon)
            and epsilon <= active.max_gap
            and risk + epsilon <= active.max_risk_upper_bound
        )

    low = 1
    if bound.kind is BoundKind.VC_DIMENSION:
        assert bound.dimension is not None
        low = bound.dimension + 1
    if verifies(low):
        return low
    high = low * 2
    while not verifies(high):
        if high >= MAX_COUNT:
            return None
        high = min(high * 2, MAX_COUNT)
    while low + 1 < high:
        mid = (low + high) // 2
        if verifies(mid):
            high = mid
        else:
            low = mid
    return high


def may_gate(
    record: GeneralizationRecord,
    policy: GeneralizationPolicy | None = None,
) -> bool:
    """True only for a VERIFIED record within the gate policy.

    The gate enforces its own ceilings: a record verified under a
    looser policy than the one presented here does not gate. Pass
    the assessing policy explicitly to gate under it.
    """
    _require_exact("record", record, GeneralizationRecord)
    if policy is not None:
        _require_exact("policy", policy, GeneralizationPolicy)
    active = policy if policy is not None else default_generalization_policy()
    if record.status is not GeneralizationStatus.VERIFIED:
        return False
    if record.epsilon is None or record.risk_upper_bound is None:
        return False
    if record.kind is ComponentKind.JUDGE:
        if record.margin_gamma is None or record.margin_radius is None:
            return False
        if record.margin_gamma / record.margin_radius < active.min_judge_margin_ratio:
            return False
    return (
        record.delta <= active.delta
        and record.epsilon <= active.max_gap
        and record.risk_upper_bound <= active.max_risk_upper_bound
        and (active.allow_margin_shape_only or not record.bound_shape_only)
    )


def require_verified(
    record: GeneralizationRecord,
    policy: GeneralizationPolicy | None = None,
) -> None:
    if not may_gate(record, policy):
        detail = (
            "; ".join(record.reasons)
            if record.reasons
            else "verified under a looser policy than the gate policy"
        )
        raise UnverifiedComponentError(
            f"component {record.name!r} is UNVERIFIED and may not gate: {detail}"
        )


@dataclass(frozen=True)
class RegistryReport(_Final):
    """Grades for a whole registry of learned components."""

    records: tuple[GeneralizationRecord, ...]
    policy: GeneralizationPolicy | None = None

    def __post_init__(self) -> None:
        if self.policy is not None:
            _require_exact("policy", self.policy, GeneralizationPolicy)
        if not isinstance(self.records, tuple):
            raise TypeError(f"records must be a tuple, got {type(self.records).__name__}")
        # Materialize stored items to a plain tuple: a tuple subclass
        # with stateful __iter__ must not hide members from consumers.
        object.__setattr__(self, "records", tuple([r for r in tuple.__iter__(self.records)]))
        if not self.records:
            raise ValueError("registry report requires at least one record")
        for record in self.records:
            _require_exact("registry record", record, GeneralizationRecord)
        names = [record.name for record in self.records]
        if len(set(names)) != len(names):
            raise ValueError("registry report records must have unique names")

    def _require_exact_self(self) -> None:
        _require_exact("report", self, RegistryReport)

    @property
    def assessing_policy(self) -> GeneralizationPolicy:
        self._require_exact_self()
        return self.policy if self.policy is not None else default_generalization_policy()

    @property
    def all_verified(self) -> bool:
        self._require_exact_self()
        return all(may_gate(record, self.assessing_policy) for record in self.records)

    @property
    def unverified(self) -> tuple[GeneralizationRecord, ...]:
        self._require_exact_self()
        return tuple(
            record for record in self.records if not may_gate(record, self.assessing_policy)
        )

    @property
    def family_confidence(self) -> float | None:
        self._require_exact_self()
        counted = [
            record
            for record in self.records
            if record.status is GeneralizationStatus.VERIFIED and not record.bound_shape_only
        ]
        if not counted:
            return None
        return max(0.0, 1.0 - sum(record.delta for record in counted))

    @property
    def family_excluded(self) -> int:
        self._require_exact_self()
        return sum(
            1
            for record in self.records
            if record.status is not GeneralizationStatus.VERIFIED or record.bound_shape_only
        )

    def summary(self) -> str:
        self._require_exact_self()
        lines: list[str] = []
        for record in self.records:
            line = f"{record.name} ({record.kind.value}): {record.status.value.upper()}"
            if record.epsilon is not None and record.risk_upper_bound is not None:
                line += f" epsilon={record.epsilon:.4f} risk<={record.risk_upper_bound:.4f}"
                if record.bound_kind is BoundKind.MARGIN:
                    # Absorbed constants: the shape is the statement,
                    # a confidence figure would overclaim the theorem.
                    line += " (margin bound, shape-only)"
                else:
                    line += f" at confidence {1.0 - record.delta:.2f}"
            if record.reasons:
                line += f" [{'; '.join(record.reasons)}]"
            lines.append(line)
        verdict = "ALL VERIFIED" if self.all_verified else "UNVERIFIED PRESENT"
        # Union bound over established verified statements only.
        # Shape-only and unverified members carry no confidence
        # statement, so they are excluded and named, never summed.
        confidence = self.family_confidence
        counted = len(self.records) - self.family_excluded
        if confidence is None:
            lines.append(
                f"registry: {verdict} (no established verified bound; "
                f"excluded (shape-only or unverified): {self.family_excluded})"
            )
        else:
            lines.append(
                f"registry: {verdict} "
                f"(family-wise confidence at least {confidence:.2f} "
                f"by union bound over {counted} established components; "
                f"excluded (shape-only or unverified): {self.family_excluded})"
            )
        return "\n".join(lines)

    def to_dict(self) -> dict[str, object]:
        self._require_exact_self()
        policy = self.assessing_policy
        return {
            "all_verified": self.all_verified,
            "family_confidence": self.family_confidence,
            "family_excluded": self.family_excluded,
            "policy": {
                "delta": policy.delta,
                "max_gap": policy.max_gap,
                "max_risk_upper_bound": policy.max_risk_upper_bound,
                "min_judge_margin_ratio": policy.min_judge_margin_ratio,
                "allow_margin_shape_only": policy.allow_margin_shape_only,
            },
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
    if isinstance(components, tuple):
        components = tuple([c for c in tuple.__iter__(components)])
    elif isinstance(components, list):
        components = tuple([c for c in list.__iter__(components)])
    else:
        raise TypeError(f"components must be a list or tuple, got {type(components).__name__}")
    if not components:
        raise ValueError("registry requires at least one component")
    for component in components:
        _require_exact("component", component, LearnedComponent)
    names = [component.name for component in components]
    if len(set(names)) != len(names):
        duplicates = sorted({name for name in names if names.count(name) > 1})
        raise ValueError(f"duplicate component names in registry: {duplicates}")
    active = policy if policy is not None else default_generalization_policy()
    return RegistryReport(
        records=tuple(assess(component, active) for component in components),
        policy=active,
    )


_COMPONENT_KEYS = {
    "name",
    "kind",
    "n_train",
    "empirical_risk",
    "bound",
    "margin_gamma",
    "margin_radius",
    "test_accuracy",
}
_BOUND_KEYS = {"kind", "loss_kind", "dimension", "rademacher_complexity", "radius", "margin_gamma"}


def _bound_from_mapping(raw: object) -> BoundSpec:
    if not isinstance(raw, Mapping):
        raise TypeError(f"bound must be an object, got {raw!r}")
    unknown = set(raw) - _BOUND_KEYS
    if unknown:
        raise ValueError(f"unknown bound keys: {sorted(unknown)}")
    kind = raw.get("kind")
    try:
        bound_kind = BoundKind(kind)  # type: ignore[arg-type]
    except ValueError:
        raise ValueError(
            f"bound kind must be one of {[k.value for k in BoundKind]}, got {kind!r}"
        ) from None
    return BoundSpec(
        kind=bound_kind,
        loss_kind=raw.get("loss_kind"),  # type: ignore[arg-type]
        dimension=raw.get("dimension"),  # type: ignore[arg-type]
        rademacher_complexity=raw.get("rademacher_complexity"),  # type: ignore[arg-type]
        radius=raw.get("radius"),  # type: ignore[arg-type]
        margin_gamma=raw.get("margin_gamma"),  # type: ignore[arg-type]
    )


def _no_duplicate_keys(pairs: list[tuple[str, object]]) -> dict[str, object]:
    result: dict[str, object] = {}
    for key, value in pairs:
        if key in result:
            raise ValueError(f"duplicate JSON key: {key!r}")
        result[key] = value
    return result


def components_from_json(text: str) -> tuple[LearnedComponent, ...]:
    """Parse a component registry from JSON, strictly.

    Unknown keys, duplicate keys, stringly numbers, bools in numeric
    fields, and non-integer sample sizes are refused at this
    boundary; an empty registry and duplicate names are refused
    here too, so the parsed tuple cannot pass a vacuous all() check
    downstream. The typed constructors re-check every value, so
    nothing reaches the gate that the in-code path would refuse.
    """
    try:
        parsed: object = json.loads(text, object_pairs_hook=_no_duplicate_keys)
    except OverflowError:
        raise ValueError("registry JSON number overflows float range") from None
    if not isinstance(parsed, list):
        raise TypeError("component registry JSON must be a list")
    if not parsed:
        raise ValueError("component registry JSON must not be empty")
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
                margin_radius=entry.get("margin_radius"),  # type: ignore[arg-type]
                test_accuracy=entry.get("test_accuracy"),  # type: ignore[arg-type]
            )
        )
    names = [component.name for component in components]
    if len(set(names)) != len(names):
        duplicates = sorted({name for name in names if names.count(name) > 1})
        raise ValueError(f"duplicate component names in registry: {duplicates}")
    return tuple(components)
