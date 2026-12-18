"""Generalization guarantee for every learned component (arena#54).

A learned component (router, judge, scorer) is a claim about unseen data.
Empirical risk converges uniformly only with a capacity bound: sample
size plus capacity plus confidence. Without a stated bound the component
is labelled UNVERIFIED, and test accuracy alone is never a guarantee --
a point estimate on a test set carries no uniform-convergence statement
over the class the component was selected from.

Rules (the issue's acceptance criteria, executable form):
* every learned component must declare a bound: sample size ``n``,
  capacity (``log_class_size`` = ln|H|, ``vc_dimension``, or a margin
  declaration), confidence ``delta``, and the empirical error the bound
  starts from. The bound is computed here, never declared as a number;
* judges must be trained with margin: a judge whose declaration is not
  a margin bound (empirical margin loss at margin ``gamma`` plus a
  Rademacher term) is UNVERIFIED even if another bound kind is stated;
* a learned component with no declaration is UNVERIFIED. A stated
  ``test_accuracy`` is recorded and reported, and changes nothing;
* a vacuous bound (upper bound on true error >= 1) is not a guarantee:
  the component is UNVERIFIED and the computed value is still reported,
  so the shortfall is a number, not an adjective;
* a bound is a statement about one distribution. When the caller names
  the deployment distribution and the declaration was measured on a
  different one, the bound does not transfer: UNVERIFIED;
* a deterministic component is NOT_LEARNED, never UNVERIFIED. There is
  nothing to bound, and labelling exact matchers unverified would
  misrepresent the mechanism;
* an audit with no learned component does not pass. A vacuous audit is
  not a guarantee either.

Bound forms (evidence level: established textbook forms, constants as
stated; the margin form is an adaptation of Bartlett-Mendelson):
* finite class, Hoeffding + union bound, with probability >= 1-delta
  uniformly over H:  dev = sqrt((ln|H| + ln(2/delta)) / (2n));
* VC dimension d (Vapnik form):  dev = sqrt((d*(ln(2n/d)+1)
  + ln(4/delta)) / n);
* margin:  true error <= empirical margin loss at gamma
  + 2*R/gamma + 3*sqrt(ln(2/delta) / (2n)), where R is the declared
  EMPIRICAL Rademacher complexity of the BASE class (the contraction
  step prices the margin class at R/gamma; the factor 3 is the
  empirical-Rademacher form's concentration price, not the population
  form's 1). Declaring a population R or a margin-class R under this
  field misstates the quantity and voids the bound.

The declaration's inputs (n, capacity, empirical error, R) are declared
by the component owner, not measured here: arena has no training
transport. What this module enforces is that the claim is stated in a
form that can be checked, computed, and refused -- and that silence,
accuracy, or a vacuous number cannot pass as a guarantee.

Everything is stdlib-only and deterministic. The module makes no
network call and trains nothing.
"""

from __future__ import annotations

import json
import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Literal, cast

ComponentKind = Literal["router", "judge", "scorer"]
BoundKind = Literal["finite_class", "vc", "margin"]
#: verified_bound: a non-vacuous bound was computed from the declaration.
#: unverified: learned, and no usable guarantee (reasons say why).
#: not_learned: deterministic; nothing to bound, exempt by construction.
BoundStatus = Literal["verified_bound", "unverified", "not_learned"]

_COMPONENT_KINDS: tuple[str, ...] = ("router", "judge", "scorer")
_BOUND_KINDS: tuple[str, ...] = ("finite_class", "vc", "margin")


class UnverifiedComponentError(ValueError):
    """Learned components without a verified bound were asked to gate.

    Raised by :func:`require_verified`. A ValueError subclass so callers
    that already guard on value errors fail closed the same way.
    """


def _check_probability(name: str, value: float) -> None:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise TypeError(f"{name} must be a number, got {type(value).__name__}")
    if not math.isfinite(value) or not 0.0 <= value <= 1.0:
        raise ValueError(f"{name} must be in [0, 1], got {value}")


@dataclass(frozen=True)
class CapacityDeclaration:
    """One stated generalization bound's inputs, checked at construction.

    Exactly the fields the ``bound_kind`` needs must be present; fields
    belonging to another kind are refused, so a declaration cannot carry
    two capacities and let a reader pick the flattering one.
    """

    bound_kind: BoundKind
    sample_size: int
    delta: float
    distribution: str
    evidence_ref: str
    empirical_error: float | None = None
    log_class_size: float | None = None
    vc_dimension: int | None = None
    margin: float | None = None
    empirical_margin_loss: float | None = None
    rademacher: float | None = None

    def __post_init__(self) -> None:
        if self.bound_kind not in _BOUND_KINDS:
            raise ValueError(
                f"bound_kind must be one of {list(_BOUND_KINDS)}, got {self.bound_kind!r}"
            )
        if isinstance(self.sample_size, bool) or not isinstance(self.sample_size, int):
            raise TypeError("sample_size must be an int")
        if self.sample_size < 1:
            raise ValueError(f"sample_size must be >= 1, got {self.sample_size}")
        if isinstance(self.delta, bool) or not isinstance(self.delta, (int, float)):
            raise TypeError("delta must be a number")
        if not math.isfinite(self.delta) or not 0.0 < self.delta < 0.5:
            raise ValueError(
                f"delta must be in (0, 0.5); delta >= 0.5 is not a confidence "
                f"statement, got {self.delta}"
            )
        if not self.distribution:
            raise ValueError("distribution must be non-empty: a bound is about "
                             "one distribution, and it must be named")
        if not isinstance(self.evidence_ref, str) or not self.evidence_ref:
            raise ValueError(
                "evidence_ref must name the training run / dataset the "
                "declared inputs came from; an unprovenanced declaration "
                "is arithmetic, not evidence"
            )

        required: dict[str, tuple[str, ...]] = {
            "finite_class": ("empirical_error", "log_class_size"),
            "vc": ("empirical_error", "vc_dimension"),
            "margin": ("margin", "empirical_margin_loss", "rademacher"),
        }
        capacity_fields = (
            "empirical_error",
            "log_class_size",
            "vc_dimension",
            "margin",
            "empirical_margin_loss",
            "rademacher",
        )
        for field_name in capacity_fields:
            present = getattr(self, field_name) is not None
            if field_name in required[self.bound_kind] and not present:
                raise ValueError(
                    f"{self.bound_kind} declaration requires {field_name}"
                )
            if field_name not in required[self.bound_kind] and present:
                raise ValueError(
                    f"{self.bound_kind} declaration must not carry {field_name}; "
                    "one bound, one capacity"
                )

        if self.empirical_error is not None:
            _check_probability("empirical_error", self.empirical_error)
        if self.log_class_size is not None:
            if isinstance(self.log_class_size, bool) or not isinstance(
                self.log_class_size, (int, float)
            ):
                raise TypeError("log_class_size must be a number")
            if not math.isfinite(self.log_class_size) or self.log_class_size < 0.0:
                raise ValueError(
                    f"log_class_size (ln|H|) must be finite and >= 0, "
                    f"got {self.log_class_size}"
                )
        if self.vc_dimension is not None:
            if isinstance(self.vc_dimension, bool) or not isinstance(
                self.vc_dimension, int
            ):
                raise TypeError("vc_dimension must be an int")
            if self.vc_dimension < 1:
                raise ValueError(f"vc_dimension must be >= 1, got {self.vc_dimension}")
        if self.margin is not None:
            if isinstance(self.margin, bool) or not isinstance(
                self.margin, (int, float)
            ):
                raise TypeError("margin must be a number")
            if not math.isfinite(self.margin) or self.margin <= 0.0:
                raise ValueError(
                    f"margin (gamma) must be > 0; a judge trained with no "
                    f"margin has no margin bound, got {self.margin}"
                )
        if self.empirical_margin_loss is not None:
            _check_probability("empirical_margin_loss", self.empirical_margin_loss)
        if self.rademacher is not None:
            if isinstance(self.rademacher, bool) or not isinstance(
                self.rademacher, (int, float)
            ):
                raise TypeError("rademacher must be a number")
            if not math.isfinite(self.rademacher) or self.rademacher < 0.0:
                raise ValueError(f"rademacher must be finite and >= 0, got {self.rademacher}")


@dataclass(frozen=True)
class LearnedComponent:
    """One component under audit: learned or deterministic, bound or not.

    ``test_accuracy`` is recorded for the report. It is never an input
    to the verdict: accuracy alone is not a guarantee.
    """

    id: str
    kind: ComponentKind
    learned: bool
    bound: CapacityDeclaration | None = None
    test_accuracy: float | None = None

    def __post_init__(self) -> None:
        if not self.id:
            raise ValueError("component id must be non-empty")
        if self.kind not in _COMPONENT_KINDS:
            raise ValueError(
                f"kind must be one of {list(_COMPONENT_KINDS)}, got {self.kind!r}"
            )
        if not isinstance(self.learned, bool):
            raise TypeError("learned must be a bool")
        if self.test_accuracy is not None:
            _check_probability("test_accuracy", self.test_accuracy)


@dataclass(frozen=True)
class BoundResult:
    """The verdict on one component, with the computed bound when stated.

    Status and evidence are consistent by construction: a verified
    result carries a non-vacuous bound and no refusal reasons; an
    unverified result names at least one reason; a not-learned result
    carries no bound.
    """

    component_id: str
    kind: ComponentKind
    status: BoundStatus
    bound_value: float | None = None
    deviation: float | None = None
    bound_kind: BoundKind | None = None
    reasons: tuple[str, ...] = ()

    def __post_init__(self) -> None:
        if self.status == "verified_bound":
            if self.bound_value is None or not 0.0 <= self.bound_value < 1.0:
                raise ValueError("verified_bound requires a bound_value in [0, 1)")
            if self.reasons:
                raise ValueError("verified_bound must not carry refusal reasons")
        elif self.status == "unverified":
            if not self.reasons:
                raise ValueError("unverified requires at least one named reason")
        elif self.status == "not_learned":
            if self.bound_value is not None:
                raise ValueError("not_learned carries no bound")
        else:
            raise ValueError(f"unknown status {self.status!r}")

    def to_dict(self) -> dict[str, object]:
        """JSON-serializable form of the result."""
        return {
            "component_id": self.component_id,
            "kind": self.kind,
            "status": self.status,
            "bound_value": self.bound_value,
            "deviation": self.deviation,
            "bound_kind": self.bound_kind,
            "reasons": list(self.reasons),
        }


def deviation(declaration: CapacityDeclaration) -> float:
    """Uniform deviation term for a declaration (the capacity price).

    For margin declarations this is the complexity price
    ``2*R/gamma + sqrt(ln(2/delta)/(2n))``; the empirical margin loss
    itself is added by :func:`bound_value`.
    """
    n = declaration.sample_size
    delta = declaration.delta
    if declaration.bound_kind == "finite_class":
        assert declaration.log_class_size is not None
        return math.sqrt((declaration.log_class_size + math.log(2.0 / delta)) / (2.0 * n))
    if declaration.bound_kind == "vc":
        assert declaration.vc_dimension is not None
        d = declaration.vc_dimension
        if n <= d:
            return math.inf
        numerator = d * (math.log(2.0 * n / d) + 1.0) + math.log(4.0 / delta)
        if numerator <= 0.0:
            # n far below the VC dimension: the form is outside its
            # regime and states no guarantee. Infinite deviation makes
            # the bound vacuous instead of crashing or flattering.
            return math.inf
        return math.sqrt(numerator / n)
    assert declaration.margin is not None
    assert declaration.rademacher is not None
    return 2.0 * declaration.rademacher / declaration.margin + 3.0 * math.sqrt(
        math.log(2.0 / delta) / (2.0 * n)
    )


def bound_value(declaration: CapacityDeclaration) -> float:
    """Upper bound on true error, with probability >= 1-delta."""
    if declaration.bound_kind == "margin":
        assert declaration.empirical_margin_loss is not None
        return declaration.empirical_margin_loss + deviation(declaration)
    assert declaration.empirical_error is not None
    return declaration.empirical_error + deviation(declaration)


def evaluate_component(
    component: LearnedComponent,
    expected_distribution: str | None = None,
) -> BoundResult:
    """Judge one component's guarantee claim.

    ``expected_distribution``, when given, is the deployment
    distribution the bound must cover; a declaration measured elsewhere
    does not transfer.
    """
    if not component.learned:
        return BoundResult(
            component_id=component.id,
            kind=component.kind,
            status="not_learned",
        )
    declaration = component.bound
    if declaration is None:
        reasons = [
            (
                "learned component with no stated generalization bound "
                "(sample size + capacity): UNVERIFIED"
            )
        ]
        if component.test_accuracy is not None:
            reasons.append(
                f"test_accuracy {component.test_accuracy} is recorded and is "
                "not a guarantee: no capacity, no uniform convergence"
            )
        return BoundResult(
            component_id=component.id,
            kind=component.kind,
            status="unverified",
            reasons=tuple(reasons),
        )

    value = bound_value(declaration)
    dev = deviation(declaration)
    reasons = []
    if component.kind == "judge" and declaration.bound_kind != "margin":
        reasons.append(
            f"judges must be trained with margin: a {declaration.bound_kind} "
            "declaration is not a margin bound"
        )
    if (
        expected_distribution is not None
        and declaration.distribution != expected_distribution
    ):
        reasons.append(
            f"bound measured on distribution {declaration.distribution!r} does "
            f"not transfer to deployment distribution {expected_distribution!r}"
        )
    if value >= 1.0:
        shown = f"{value:.4f}" if math.isfinite(value) else "unbounded"
        reasons.append(
            f"vacuous bound: upper bound on true error is {shown} >= 1; "
            "capacity overwhelms sample size, this guarantees nothing"
        )
    if reasons:
        return BoundResult(
            component_id=component.id,
            kind=component.kind,
            status="unverified",
            bound_value=value if math.isfinite(value) else None,
            deviation=dev if math.isfinite(dev) else None,
            bound_kind=declaration.bound_kind,
            reasons=tuple(reasons),
        )
    return BoundResult(
        component_id=component.id,
        kind=component.kind,
        status="verified_bound",
        bound_value=value,
        deviation=dev,
        bound_kind=declaration.bound_kind,
    )


@dataclass(frozen=True)
class AuditReport:
    """Every component accounted for exactly once, gate verdict included.

    The gate passes only when at least one learned component exists and
    every learned component carries a verified bound. An audit of
    deterministic components only, or of nothing, does not pass: there
    is no guarantee to report.
    """

    results: tuple[BoundResult, ...] = ()
    notes: tuple[str, ...] = ()

    def __post_init__(self) -> None:
        ids = [r.component_id for r in self.results]
        if len(set(ids)) != len(ids):
            raise ValueError("audit results must account for each component once")

    @property
    def learned_count(self) -> int:
        return sum(1 for r in self.results if r.status != "not_learned")

    @property
    def unverified(self) -> tuple[BoundResult, ...]:
        return tuple(r for r in self.results if r.status == "unverified")

    @property
    def gate_passed(self) -> bool:
        return self.learned_count > 0 and not self.unverified

    def to_dict(self) -> dict[str, object]:
        """JSON-serializable form of the report."""
        return {
            "gate_passed": self.gate_passed,
            "learned_count": self.learned_count,
            "verified_count": sum(
                1 for r in self.results if r.status == "verified_bound"
            ),
            "unverified_count": len(self.unverified),
            "not_learned_count": sum(
                1 for r in self.results if r.status == "not_learned"
            ),
            "results": [r.to_dict() for r in self.results],
            "notes": list(self.notes),
        }


def audit_components(
    components: Sequence[LearnedComponent],
    expected_distribution: str,
) -> AuditReport:
    """Audit a registry against the deployment distribution.

    The distribution is a required argument: a bound is a statement
    about one distribution, and a gate whose shift check can be
    forgotten by default will be forgotten.
    """
    if not expected_distribution:
        raise ValueError("expected_distribution must be non-empty")
    ids = [c.id for c in components]
    if len(set(ids)) != len(ids):
        dupes = sorted({i for i in ids if ids.count(i) > 1})
        raise ValueError(f"duplicate component id(s): {', '.join(dupes)}")
    results = tuple(
        evaluate_component(c, expected_distribution)
        for c in sorted(components, key=lambda c: c.id)
    )
    notes: list[str] = [
        (
            "bounds computed from owner-declared inputs (see evidence_ref "
            "per declaration); inputs are not measured by this module"
        )
    ]
    if not components:
        notes.append("no components declared; an empty audit is not a guarantee")
    elif all(r.status == "not_learned" for r in results):
        notes.append(
            "no learned component declared; nothing to bound, and the gate "
            "does not pass on deterministic components alone"
        )
    return AuditReport(results=results, notes=tuple(notes))


def require_verified(report: AuditReport) -> None:
    """Refuse an audit that does not pass the gate, naming the holes."""
    if report.gate_passed:
        return
    if report.unverified:
        names = ", ".join(r.component_id for r in report.unverified)
        raise UnverifiedComponentError(
            f"learned component(s) without a verified generalization bound: {names}"
        )
    raise UnverifiedComponentError(
        "no learned component with a verified bound; the gate does not pass "
        "on an empty or deterministic-only audit"
    )


def required_sample_size(
    bound_kind: BoundKind,
    target_deviation: float,
    delta: float,
    *,
    log_class_size: float | None = None,
    vc_dimension: int | None = None,
) -> int:
    """Smallest n whose deviation term is at most ``target_deviation``.

    Margin declarations are refused: the declared Rademacher complexity
    itself scales with n, so inverting at a fixed R would invent a
    sample size the declaration does not support. Re-declare R at the
    new n instead.
    """
    if bound_kind not in _BOUND_KINDS:
        raise ValueError(f"bound_kind must be one of {list(_BOUND_KINDS)}")
    if bound_kind == "margin":
        raise ValueError(
            "margin sample size cannot be inverted at fixed Rademacher "
            "complexity: R scales with n; re-declare R at the new n"
        )
    if (
        isinstance(target_deviation, bool)
        or not isinstance(target_deviation, (int, float))
        or not math.isfinite(target_deviation)
        or target_deviation <= 0.0
    ):
        raise ValueError(f"target_deviation must be > 0, got {target_deviation!r}")
    if (
        isinstance(delta, bool)
        or not isinstance(delta, (int, float))
        or not math.isfinite(delta)
        or not 0.0 < delta < 0.5
    ):
        raise ValueError(f"delta must be in (0, 0.5), got {delta!r}")

    if bound_kind == "finite_class":
        if log_class_size is None or vc_dimension is not None:
            raise ValueError("finite_class requires log_class_size only")
        if log_class_size < 0.0 or not math.isfinite(log_class_size):
            raise ValueError("log_class_size must be finite and >= 0")
        numerator = log_class_size + math.log(2.0 / delta)
        return max(1, math.ceil(numerator / (2.0 * target_deviation**2)))

    if vc_dimension is None or log_class_size is not None:
        raise ValueError("vc requires vc_dimension only")
    if isinstance(vc_dimension, bool) or not isinstance(vc_dimension, int):
        raise TypeError("vc_dimension must be an int")
    if vc_dimension < 1:
        raise ValueError("vc_dimension must be >= 1")

    def vc_deviation(n: int) -> float:
        if n <= vc_dimension:
            return math.inf
        numerator = (
            vc_dimension * (math.log(2.0 * n / vc_dimension) + 1.0)
            + math.log(4.0 / delta)
        )
        if numerator <= 0.0:
            return math.inf
        return math.sqrt(numerator / n)

    # The VC deviation decreases for n beyond the dimension; bracket by
    # doubling from there, then bisect for the smallest sufficient n.
    lo = vc_dimension
    hi = lo + 1
    if vc_deviation(hi) <= target_deviation:
        return hi
    hi = lo * 2
    while vc_deviation(hi) > target_deviation:
        lo, hi = hi, hi * 2
    while lo + 1 < hi:
        mid = (lo + hi) // 2
        if vc_deviation(mid) <= target_deviation:
            hi = mid
        else:
            lo = mid
    return hi


def _parse_declaration(raw: object, component_id: str) -> CapacityDeclaration:
    if not isinstance(raw, Mapping):
        raise TypeError(f"component {component_id!r} bound must be a mapping")
    allowed = {
        "bound_kind",
        "sample_size",
        "delta",
        "distribution",
        "evidence_ref",
        "empirical_error",
        "log_class_size",
        "vc_dimension",
        "margin",
        "empirical_margin_loss",
        "rademacher",
    }
    unknown = sorted(set(raw) - allowed)
    if unknown:
        raise ValueError(
            f"component {component_id!r} bound has unknown key(s): {', '.join(unknown)}"
        )
    for field_name in (
        "bound_kind",
        "sample_size",
        "delta",
        "distribution",
        "evidence_ref",
    ):
        if field_name not in raw:
            raise ValueError(
                f"component {component_id!r} bound is missing required "
                f"field {field_name!r}"
            )
    if not isinstance(raw["distribution"], str):
        raise TypeError(f"component {component_id!r} distribution must be a string")
    if raw["bound_kind"] not in _BOUND_KINDS:
        raise ValueError(
            f"component {component_id!r} bound_kind must be one of "
            f"{list(_BOUND_KINDS)}, got {raw['bound_kind']!r}"
        )
    return CapacityDeclaration(
        bound_kind=cast(BoundKind, raw["bound_kind"]),
        sample_size=raw["sample_size"],
        delta=raw["delta"],
        distribution=raw["distribution"],
        evidence_ref=raw["evidence_ref"],
        empirical_error=raw.get("empirical_error"),
        log_class_size=raw.get("log_class_size"),
        vc_dimension=raw.get("vc_dimension"),
        margin=raw.get("margin"),
        empirical_margin_loss=raw.get("empirical_margin_loss"),
        rademacher=raw.get("rademacher"),
    )


def load_components(data: object) -> tuple[LearnedComponent, ...]:
    """Parse a component registry into typed components, failing closed.

    Accepts a mapping with a ``components`` list, or a bare list. Unknown
    keys are rejected so a typo (``sample_szie``) cannot silently become
    a component with no stated bound -- which would still be labelled
    UNVERIFIED, but for the wrong reason and without the typo named.
    """
    if isinstance(data, Mapping):
        raw = data.get("components")
        if raw is None:
            raise ValueError("registry mapping must carry a 'components' list")
    elif isinstance(data, Sequence):
        raw = data
    else:
        raise TypeError("registry must be a mapping with 'components' or a list")
    if not isinstance(raw, Sequence) or isinstance(raw, (str, bytes)):
        raise TypeError("'components' must be a list of component entries")

    allowed = {"id", "kind", "learned", "bound", "test_accuracy"}
    components: list[LearnedComponent] = []
    for entry in raw:
        if not isinstance(entry, Mapping):
            raise TypeError(f"component entry must be a mapping, got {entry!r}")
        unknown = sorted(set(entry) - allowed)
        if unknown:
            raise ValueError(
                f"component entry {entry.get('id', '?')!r} has unknown "
                f"key(s): {', '.join(unknown)}"
            )
        for field_name in ("id", "kind", "learned"):
            if field_name not in entry:
                raise ValueError(
                    f"component entry {entry!r} is missing required "
                    f"field {field_name!r}"
                )
        if not isinstance(entry["id"], str) or not isinstance(entry["kind"], str):
            raise TypeError("component id and kind must be strings")
        if entry["kind"] not in _COMPONENT_KINDS:
            raise ValueError(
                f"component {entry['id']!r} kind must be one of "
                f"{list(_COMPONENT_KINDS)}, got {entry['kind']!r}"
            )
        bound_raw = entry.get("bound")
        components.append(
            LearnedComponent(
                id=entry["id"],
                kind=cast(ComponentKind, entry["kind"]),
                learned=entry["learned"],
                bound=(
                    _parse_declaration(bound_raw, entry["id"])
                    if bound_raw is not None
                    else None
                ),
                test_accuracy=entry.get("test_accuracy"),
            )
        )
    ids = [c.id for c in components]
    if len(set(ids)) != len(ids):
        dupes = sorted({i for i in ids if ids.count(i) > 1})
        raise ValueError(f"duplicate component id(s): {', '.join(dupes)}")
    return tuple(components)


def components_from_json(text: str) -> tuple[LearnedComponent, ...]:
    """Parse a component registry JSON document (see :func:`load_components`)."""
    try:
        data = json.loads(text)
    except json.JSONDecodeError as exc:
        raise ValueError(f"registry is not valid JSON: {exc}") from exc
    return load_components(data)


def audit_inventory(
    components: Sequence[LearnedComponent],
    inventory: Mapping[str, ComponentKind],
    expected_distribution: str,
) -> AuditReport:
    """Audit a registry against the real component inventory.

    ``inventory`` maps every component that actually ships to its kind
    (for judges: the judge registry's ids, kind ``"judge"``). The gate
    audits what it is shown, so completeness is checked against the
    inventory, not the registry's own claims:

    * an inventory component missing from the registry is UNVERIFIED
      (omission is not exemption);
    * a registry entry whose kind disagrees with the inventory is
      UNVERIFIED (relabelling a judge as a scorer does not shed the
      margin rule);
    * an inventory judge declared ``learned=False`` is UNVERIFIED
      (a judge is learned by construction);
    * a registry entry absent from the inventory is UNVERIFIED
      (registry drift: the audit and the shipped system disagree).
    """
    for inv_id, inv_kind in inventory.items():
        if inv_kind not in _COMPONENT_KINDS:
            raise ValueError(
                f"inventory kind for {inv_id!r} must be one of "
                f"{list(_COMPONENT_KINDS)}, got {inv_kind!r}"
            )
    report = audit_components(components, expected_distribution)
    by_id = {c.id: c for c in components}
    results = {r.component_id: r for r in report.results}
    extra_notes: list[str] = []
    for inv_id in sorted(inventory):
        inv_kind = inventory[inv_id]
        component = by_id.get(inv_id)
        if component is None:
            results[inv_id] = BoundResult(
                component_id=inv_id,
                kind=inv_kind,
                status="unverified",
                reasons=(
                    (
                        "in the shipped inventory but missing from the bound "
                        "registry: omission is not exemption"
                    ),
                ),
            )
            continue
        reasons: list[str] = []
        if component.kind != inv_kind:
            reasons.append(
                f"registry kind {component.kind!r} disagrees with inventory "
                f"kind {inv_kind!r}: relabelling does not shed the rules "
                "of the real kind"
            )
        if inv_kind == "judge" and not component.learned:
            reasons.append(
                "inventory judge declared learned=False: a judge is "
                "learned by construction"
            )
        if reasons:
            prior = results[inv_id]
            results[inv_id] = BoundResult(
                component_id=inv_id,
                kind=inv_kind,
                status="unverified",
                bound_value=prior.bound_value,
                deviation=prior.deviation,
                bound_kind=prior.bound_kind,
                reasons=tuple(reasons) + prior.reasons,
            )
    for component in components:
        if component.id not in inventory:
            prior = results[component.id]
            results[component.id] = BoundResult(
                component_id=component.id,
                kind=component.kind,
                status="unverified",
                bound_value=prior.bound_value,
                deviation=prior.deviation,
                bound_kind=prior.bound_kind,
                reasons=(
                    (
                        "in the bound registry but absent from the shipped "
                        "inventory: registry drift"
                    ),
                )
                + prior.reasons,
            )
    if not inventory:
        extra_notes.append("empty inventory: nothing shipped, nothing verified")
    ordered = tuple(results[k] for k in sorted(results))
    return AuditReport(results=ordered, notes=report.notes + tuple(extra_notes))
