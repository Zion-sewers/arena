"""Behavior barcodes and regime-change detection over persona traces (arena#55).

Source: Carlsson and Vejdemo-Johansson, "Topological Data Analysis"
(catalog G.31), adaptation. The issue extract states the mechanism:
persistent homology separates signal from noise across scales through
barcode lifetimes, bottleneck distance detects regime change, and
single-scale features are suspect as noise.

What this module enforces, in code rather than prose:

* A persona trace window is a point cloud: one point per recorded
  behavior step, coordinates over declared named features. The
  barcode is computed exactly, stdlib only: Vietoris-Rips filtration
  over the window, boundary-matrix reduction over GF(2) for homology
  dimensions 0 (connected components of behavior) and 1 (loops in
  feature occupancy that no triangle fills; a loop here is not a
  cycle in time, because step order is invisible to a point cloud).
  No sampling, no learned
  model, no approximation of the pairing. Windows above the policy
  point cap are refused, because exact reduction is cubic-ish and a
  silent truncation would change the topology being reported.
* Multi-scale reporting is mandatory. The policy declares a scale
  grid of at least three scales; a policy with fewer is refused at
  construction. Every report carries one row per declared scale
  (Betti numbers beta0 and beta1 plus persistence mass at that
  scale), the summary prints every row, and there is no accessor
  that returns a single scale as the result.
* Regime-change alerts fire on bottleneck distance against baseline
  windows, computed exactly (threshold bipartite matching with
  diagonal matching, essential bars matched to essential bars). The
  distance to baseline is the distance to the nearest baseline
  window, so a current window matching any recorded baseline regime
  does not alert. At least two baseline windows are required: one
  baseline window is itself a single sample of the regime.
* Single-scale anomaly flags are not trusted alone, structurally.
  An alert requires both bottleneck distance above the declared
  threshold and Betti-profile disagreement with every baseline at
  at least ``min_corroborating_scales`` declared scales, and the
  policy refuses ``min_corroborating_scales`` below 2. A large
  bottleneck distance corroborated at fewer scales is reported as
  SUSPECT_NOT_CORROBORATED, never as an alert. The explicit
  single-scale observation type carries ``trusted=False`` and
  cannot be passed where a barcode report is required, so no code
  path converts a one-scale flag into an alert.
* Corroboration counts separated scales only: adjacent declared
  scales must differ by a factor of at least 1.5, so a dense cluster
  of grid points around one transition cannot manufacture
  multi-scale agreement, and corroboration is computed on the
  significant-bar Betti profile, so a bar the policy declares noise
  cannot supply corroboration through a side door. Baseline windows
  must be distinct samples (duplicate trace fingerprints refused),
  baseline dispersion is reported, and windows must carry matched
  point counts, because sampling density alone moves beta0 and H0
  death times.
* Short bars are noise by declared policy: finite intervals with
  lifetime at or below ``noise_lifetime`` are excluded from the
  bottleneck computation on both sides. Essential bars are never
  filtered. The scale grid, threshold, corroboration floor, and
  noise lifetime are fingerprinted with the trace, so the grid that
  produced an alert cannot be swapped silently after the fact.

Honesty boundary: this module computes topology of recorded feature
vectors. It does not extract features from raw persona traces, does
not verify that the declared features capture behavior, and does not
normalize features: coordinate scaling is the operator's declared
choice and changes distances, so feature names and the policy travel
with every report. Default policy values are declared starting
points in the operator's feature units, not measurements from the
source. Homology above dimension 1 is not computed; a regime change
visible only in higher homology is outside this module's claim.
"""

from __future__ import annotations

import hashlib
import itertools
import json
import math
import re
import secrets
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field, fields
from enum import Enum

_VERSION_RE: re.Pattern[str] = re.compile(r"^(0|[1-9]\d*)\.(0|[1-9]\d*)\.(0|[1-9]\d*)$")
_ID_RE: re.Pattern[str] = re.compile(r"^[a-z][a-z0-9_]*$")
_SHA256_RE: re.Pattern[str] = re.compile(r"^[0-9a-f]{64}$")
MIN_SCALE_RATIO = 1.5

# Result types are factory-only and content-bound, following the
# sabotage_detection pattern in this repo: the producer token is a
# keyed digest over the exact field values, so dataclasses.replace
# with altered fields invalidates it. This guards the public API
# against casual forgery; it is not a cryptographic authenticity
# boundary against a caller who reaches for private names.
_PRODUCER_SECRET: bytes = secrets.token_bytes(32)


def _issue_token(values: tuple[object, ...]) -> str:
    return hashlib.sha256(_PRODUCER_SECRET + repr(values).encode("utf-8")).hexdigest()


def _require_producer(token: object, values: tuple[object, ...], producer: str) -> None:
    if not isinstance(token, str) or token != _issue_token(values):
        raise BehaviorBarcodeError(
            "result types are factory-only and content-bound; "
            f"construct via {producer}, not by hand or by replacing "
            "fields on a produced result"
        )


def _produce(cls: type, **kwargs: object) -> object:
    order = [f.name for f in fields(cls) if f.name != "_producer_token"]  # type: ignore[arg-type]
    kwargs["_producer_token"] = _issue_token(tuple(kwargs[name] for name in order))
    return cls(**kwargs)


def _field_values(instance: object) -> tuple[object, ...]:
    return tuple(
        getattr(instance, f.name)
        for f in fields(instance)  # type: ignore[arg-type]
        if f.name != "_producer_token"
    )


class BehaviorBarcodeError(ValueError):
    """A trace, policy, barcode, or assessment violates the contract."""


class RegimeVerdict(str, Enum):
    ALERT = "ALERT"
    NO_ALERT = "NO_ALERT"
    # Bottleneck distance above threshold but corroborated at fewer
    # than the declared number of scales: a single-scale anomaly,
    # reported and explicitly not trusted as a regime change.
    SUSPECT_NOT_CORROBORATED = "SUSPECT_NOT_CORROBORATED"
    # Baseline windows span more than one regime (dispersion above
    # the alert threshold): the assessment abstains instead of
    # letting nearest-baseline matching silently suppress alerts.
    INCOHERENT_BASELINES = "INCOHERENT_BASELINES"


def _check_id(value: str, field_name: str) -> str:
    if not isinstance(value, str) or isinstance(value, bool):
        raise TypeError(f"{field_name} must be a str, got {value!r}")
    if _ID_RE.match(value) is None:
        raise BehaviorBarcodeError(
            f"{field_name} must be a snake_case identifier, got {value!r}; "
            "free text in rendered summaries is an injection surface"
        )
    return value


def _check_int(value: int, field_name: str) -> int:
    if isinstance(value, bool) or not isinstance(value, int):
        raise TypeError(f"{field_name} must be an int, got {value!r}")
    return value


def _check_positive(value: float, field_name: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise TypeError(f"{field_name} must be a number, got {value!r}")
    try:
        number = float(value)
    except OverflowError:
        raise BehaviorBarcodeError(f"{field_name} is out of range: {value!r}") from None
    if not math.isfinite(number) or number <= 0.0:
        raise BehaviorBarcodeError(
            f"{field_name} must be a positive finite number, got {number!r}"
        )
    return number


def _check_nonnegative(value: float, field_name: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise TypeError(f"{field_name} must be a number, got {value!r}")
    try:
        number = float(value)
    except OverflowError:
        raise BehaviorBarcodeError(f"{field_name} is out of range: {value!r}") from None
    if not math.isfinite(number) or number < 0.0:
        raise BehaviorBarcodeError(
            f"{field_name} must be a nonnegative finite number, got {number!r}"
        )
    return number


def _fingerprint(payload: Mapping[str, object]) -> str:
    canonical = json.dumps(payload, sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()


@dataclass(frozen=True)
class PersonaTrace:
    """One recorded persona trace window as a behavior point cloud.

    ``points`` holds one feature vector per recorded behavior step,
    coordinates in ``feature_names`` order. Feature extraction and
    scaling are the operator's declared choice, fingerprinted with
    the window; this module grades the topology of what is recorded.
    """

    persona_id: str
    window_id: str
    feature_names: tuple[str, ...]
    points: tuple[tuple[float, ...], ...]

    def __post_init__(self) -> None:
        _check_id(self.persona_id, "persona_id")
        _check_id(self.window_id, "window_id")
        if not isinstance(self.feature_names, tuple) or not self.feature_names:
            raise BehaviorBarcodeError("feature_names must be a non-empty tuple")
        for name in self.feature_names:
            _check_id(name, "feature_name")
        if len(set(self.feature_names)) != len(self.feature_names):
            raise BehaviorBarcodeError(
                f"feature_names contains a duplicate: {self.feature_names}"
            )
        if not isinstance(self.points, tuple) or not self.points:
            raise BehaviorBarcodeError("points must be a non-empty tuple of vectors")
        dimension = len(self.feature_names)
        normalized: list[tuple[float, ...]] = []
        for point in self.points:
            if not isinstance(point, tuple) or len(point) != dimension:
                raise BehaviorBarcodeError(
                    f"every point must be a tuple of {dimension} coordinates "
                    f"(one per feature), got {point!r}"
                )
            row: list[float] = []
            for coordinate in point:
                if isinstance(coordinate, bool) or not isinstance(
                    coordinate, (int, float)
                ):
                    raise TypeError(
                        f"coordinates must be numbers, got {coordinate!r}"
                    )
                try:
                    value = float(coordinate)
                except OverflowError:
                    raise BehaviorBarcodeError(
                        f"coordinate out of range: {coordinate!r}"
                    ) from None
                if not math.isfinite(value):
                    raise BehaviorBarcodeError(
                        f"coordinates must be finite, got {value!r}: a "
                        "non-finite coordinate has no distance and no barcode"
                    )
                row.append(value)
            normalized.append(tuple(row))
        if len(set(normalized)) != len(normalized):
            raise BehaviorBarcodeError(
                "duplicate points in a window are refused: multiplicity "
                "is invisible to the filtration except that duplicates "
                "consume window slots, so a duplicated sampling of the "
                "same behavior would masquerade as a density change"
            )
        object.__setattr__(self, "points", tuple(normalized))

    def canonical(self) -> dict[str, object]:
        return {
            "persona_id": self.persona_id,
            "window_id": self.window_id,
            "feature_names": list(self.feature_names),
            "points": [list(point) for point in self.points],
        }

    @property
    def fingerprint(self) -> str:
        return _fingerprint(self.canonical())


@dataclass(frozen=True)
class BarcodePolicy:
    """Declared scale grid and alert discipline, fingerprinted.

    The grid is part of the measurement: at least three scales, and
    corroboration at at least two of them before any alert. A policy
    that would let one scale decide is refused at construction, not
    warned about after an alert fires.
    """

    version: str
    scales: tuple[float, ...]
    bottleneck_threshold: float
    min_corroborating_scales: int
    min_points: int
    max_points: int
    noise_lifetime: float

    def __post_init__(self) -> None:
        if not isinstance(self.version, str) or _VERSION_RE.match(self.version) is None:
            raise BehaviorBarcodeError(
                f"version must be a MAJOR.MINOR.PATCH version, got {self.version!r}"
            )
        if not isinstance(self.scales, tuple) or len(self.scales) < 3:
            raise BehaviorBarcodeError(
                "scales must declare at least three scales: multi-scale "
                "reporting is mandatory and a one or two scale grid is "
                "the single-scale reading this module exists to refuse"
            )
        scales = tuple(_check_positive(scale, "scale") for scale in self.scales)
        if any(later <= earlier for earlier, later in itertools.pairwise(scales)):
            raise BehaviorBarcodeError(
                f"scales must be strictly increasing, got {scales}"
            )
        if any(
            later < earlier * MIN_SCALE_RATIO * (1.0 - 1e-9)
            for earlier, later in itertools.pairwise(scales)
        ):
            raise BehaviorBarcodeError(
                f"adjacent scales must differ by a factor of at least "
                f"{MIN_SCALE_RATIO}, got {scales}: a dense cluster of "
                "grid points around one transition is one scale wearing "
                "multi-scale clothing and cannot corroborate an alert"
            )
        object.__setattr__(self, "scales", scales)
        object.__setattr__(
            self,
            "bottleneck_threshold",
            _check_positive(self.bottleneck_threshold, "bottleneck_threshold"),
        )
        _check_int(self.min_corroborating_scales, "min_corroborating_scales")
        if self.min_corroborating_scales < 2:
            raise BehaviorBarcodeError(
                "min_corroborating_scales must be at least 2: a "
                "single-scale anomaly flag is not trusted alone, so a "
                "policy that lets one scale corroborate an alert is refused"
            )
        if self.min_corroborating_scales > len(scales):
            raise BehaviorBarcodeError(
                "min_corroborating_scales cannot exceed the declared scale grid"
            )
        _check_int(self.min_points, "min_points")
        _check_int(self.max_points, "max_points")
        if self.min_points < 4:
            raise BehaviorBarcodeError(
                "min_points must be at least 4: below four points there "
                "is no loop to detect and dimension-1 homology is vacuous"
            )
        if self.max_points < self.min_points or self.max_points > 40:
            raise BehaviorBarcodeError(
                "max_points must lie between min_points and 40: exact "
                "boundary reduction is refused above the declared cap "
                "rather than silently truncated"
            )
        object.__setattr__(
            self, "noise_lifetime", _check_nonnegative(self.noise_lifetime, "noise_lifetime")
        )
        if self.bottleneck_threshold <= self.noise_lifetime / 2.0:
            raise BehaviorBarcodeError(
                "incoherent policy refused: bottleneck_threshold "
                f"{self.bottleneck_threshold} is at or below "
                "noise_lifetime/2 "
                f"({self.noise_lifetime / 2.0}); a bar crossing the noise "
                "boundary under an epsilon perturbation costs slightly "
                "more than noise_lifetime/2 in filtered bottleneck "
                "distance and would manufacture an alert, voiding "
                "stability. The stability margin is "
                "bottleneck_threshold - noise_lifetime/2, so a threshold "
                "infinitesimally above the boundary buys an "
                "infinitesimal stability radius"
            )

    def canonical(self) -> dict[str, object]:
        return {
            "version": self.version,
            "scales": list(self.scales),
            "bottleneck_threshold": self.bottleneck_threshold,
            "min_corroborating_scales": self.min_corroborating_scales,
            "min_points": self.min_points,
            "max_points": self.max_points,
            "noise_lifetime": self.noise_lifetime,
        }

    @property
    def fingerprint(self) -> str:
        return _fingerprint(self.canonical())


def default_barcode_policy() -> BarcodePolicy:
    """Declared starting point in operator feature units, not a measurement."""
    return BarcodePolicy(
        version="1.0.0",
        scales=(0.25, 0.5, 1.0, 2.0),
        bottleneck_threshold=0.35,
        min_corroborating_scales=2,
        min_points=8,
        max_points=32,
        noise_lifetime=0.05,
    )


@dataclass(frozen=True)
class BarcodeInterval:
    """One barcode bar: born at ``birth``, dead at ``death``.

    ``death`` is None exactly for essential bars that never die in
    the filtration (the surviving component in dimension 0; in
    dimension 1 only for hand-built intervals, since the full
    Vietoris-Rips filtration fills every loop).
    """

    dimension: int
    birth: float
    death: float | None

    def __post_init__(self) -> None:
        _check_int(self.dimension, "dimension")
        if self.dimension not in (0, 1):
            raise BehaviorBarcodeError(
                f"dimension must be 0 or 1, got {self.dimension}: higher "
                "homology is outside this module's claim"
            )
        object.__setattr__(self, "birth", _check_nonnegative(self.birth, "birth"))
        if self.death is not None:
            death = _check_nonnegative(self.death, "death")
            if death < self.birth:
                raise BehaviorBarcodeError(
                    f"death {death} precedes birth {self.birth}"
                )
            object.__setattr__(self, "death", death)

    @property
    def lifetime(self) -> float:
        if self.death is None:
            return math.inf
        return self.death - self.birth

    @property
    def is_essential(self) -> bool:
        return self.death is None

    def alive_at(self, scale: float) -> bool:
        return self.birth <= scale and (self.death is None or scale < self.death)


@dataclass(frozen=True)
class ScaleRow:
    """Topology of one window at one declared scale.

    Rows only exist inside a full multi-scale report; there is no
    single-scale result type that an alert can be built from.
    """

    scale: float
    beta0: int
    beta1: int
    significant_beta0: int
    significant_beta1: int
    persistence_mass: float
    _producer_token: object = field(default=None, repr=False, compare=False)

    def __post_init__(self) -> None:
        _require_producer(self._producer_token, _field_values(self), "compute_barcode")
        object.__setattr__(self, "scale", _check_positive(self.scale, "scale"))
        _check_int(self.beta0, "beta0")
        _check_int(self.beta1, "beta1")
        _check_int(self.significant_beta0, "significant_beta0")
        _check_int(self.significant_beta1, "significant_beta1")
        if (
            self.significant_beta0 < 1
            or self.significant_beta1 < 0
            or self.significant_beta0 > self.beta0
            or self.significant_beta1 > self.beta1
        ):
            raise BehaviorBarcodeError(
                "significant Betti numbers must lie within the full "
                f"Betti numbers, got significant=({self.significant_beta0},"
                f"{self.significant_beta1}) full=({self.beta0},{self.beta1})"
            )
        if self.beta0 < 1 or self.beta1 < 0:
            raise BehaviorBarcodeError(
                f"Betti numbers must satisfy beta0 >= 1 and beta1 >= 0, "
                f"got beta0={self.beta0}, beta1={self.beta1}"
            )
        object.__setattr__(
            self,
            "persistence_mass",
            _check_nonnegative(self.persistence_mass, "persistence_mass"),
        )


def _distance(a: tuple[float, ...], b: tuple[float, ...]) -> float:
    distance = math.dist(a, b)
    if not math.isfinite(distance):
        raise BehaviorBarcodeError(
            "point distance is not finite at these coordinate magnitudes; "
            "rescale features into a representable range"
        )
    return distance


def _persistent_intervals(
    points: tuple[tuple[float, ...], ...],
) -> tuple[BarcodeInterval, ...]:
    """Exact H0/H1 barcode of the Vietoris-Rips filtration.

    Simplices (vertices, edges, triangles) are ordered by filtration
    value, then dimension, then vertex tuple; the boundary matrix is
    reduced over GF(2) with columns as Python-int bitmasks. A birth
    simplex paired with a death simplex yields one interval; an
    unpaired birth in dimension 0 or 1 is essential. Zero-lifetime
    bars (birth equals death) lie on the diagonal and are omitted.
    """
    n = len(points)
    distances = {
        (i, j): _distance(points[i], points[j])
        for i in range(n)
        for j in range(i + 1, n)
    }
    simplices: list[tuple[float, int, tuple[int, ...]]] = []
    for i in range(n):
        simplices.append((0.0, 0, (i,)))
    for (i, j), value in distances.items():
        simplices.append((value, 1, (i, j)))
    for i, j, k in itertools.combinations(range(n), 3):
        value = max(distances[(i, j)], distances[(i, k)], distances[(j, k)])
        simplices.append((value, 2, (i, j, k)))
    simplices.sort(key=lambda item: (item[0], item[1], item[2]))
    index_of = {simplex[2]: position for position, simplex in enumerate(simplices)}

    pivot_column: dict[int, int] = {}
    death_of_birth: dict[int, int] = {}
    for position, (_value, dimension, vertices) in enumerate(simplices):
        if dimension == 0:
            continue
        column = 0
        for face in itertools.combinations(vertices, dimension):
            column |= 1 << index_of[face]
        while column:
            low = column.bit_length() - 1
            if low not in pivot_column:
                pivot_column[low] = column
                death_of_birth[low] = position
                break
            column ^= pivot_column[low]

    death_simplices = set(death_of_birth.values())
    intervals: list[BarcodeInterval] = []
    for position, (value, dimension, _vertices) in enumerate(simplices):
        if dimension > 1 or position in death_simplices:
            continue
        death_position = death_of_birth.get(position)
        if death_position is None:
            intervals.append(BarcodeInterval(dimension, value, None))
        else:
            death = simplices[death_position][0]
            if death > value:
                intervals.append(BarcodeInterval(dimension, value, death))
    intervals.sort(
        key=lambda interval: (
            interval.dimension,
            interval.birth,
            math.inf if interval.death is None else interval.death,
        )
    )
    return tuple(intervals)


@dataclass(frozen=True)
class BarcodeReport:
    """Multi-scale barcode report for one persona trace window.

    ``scale_rows`` always carries every declared scale in order; the
    construction refuses a report whose rows do not cover the policy
    grid exactly, so a single-scale report cannot be assembled.
    """

    persona_id: str
    window_id: str
    feature_names: tuple[str, ...]
    policy: BarcodePolicy
    n_points: int
    intervals: tuple[BarcodeInterval, ...]
    scale_rows: tuple[ScaleRow, ...]
    trace_fingerprint: str
    points_fingerprint: str
    fingerprint: str
    _producer_token: object = field(default=None, repr=False, compare=False)

    def __post_init__(self) -> None:
        _require_producer(self._producer_token, _field_values(self), "compute_barcode")
        _check_id(self.persona_id, "persona_id")
        _check_id(self.window_id, "window_id")
        if type(self.policy) is not BarcodePolicy:
            raise TypeError(f"policy must be a BarcodePolicy, got {self.policy!r}")
        _check_int(self.n_points, "n_points")
        if not self.policy.min_points <= self.n_points <= self.policy.max_points:
            raise BehaviorBarcodeError(
                "n_points outside the policy window bounds cannot carry "
                "a barcode report"
            )
        if tuple(row.scale for row in self.scale_rows) != self.policy.scales:
            raise BehaviorBarcodeError(
                "scale_rows must cover every declared scale in order: "
                "multi-scale reporting is mandatory, a partial grid is refused"
            )
        for interval in self.intervals:
            if type(interval) is not BarcodeInterval:
                raise TypeError(f"intervals must hold BarcodeInterval, got {interval!r}")
        for name in ("trace_fingerprint", "points_fingerprint", "fingerprint"):
            value = getattr(self, name)
            if not isinstance(value, str) or _SHA256_RE.match(value) is None:
                raise BehaviorBarcodeError(f"{name} must be a sha256 hex digest")

    def intervals_in(self, dimension: int) -> tuple[BarcodeInterval, ...]:
        return tuple(i for i in self.intervals if i.dimension == dimension)

    def summary(self) -> str:
        lines = [
            (f"persona={self.persona_id} window={self.window_id} "
            f"points={self.n_points} features={','.join(self.feature_names)} "
            f"policy v{self.policy.version} fp={self.policy.fingerprint[:12]} "
            f"trace_fp={self.trace_fingerprint[:12]}"),
            "scale  beta0  beta1  significant(beta0,beta1)  persistence_mass",
        ]
        for row in self.scale_rows:
            lines.append(
                f"{row.scale:<7.3f}{row.beta0:<7}{row.beta1:<7}"
                f"({row.significant_beta0},{row.significant_beta1})"
                f"{'':<19}{row.persistence_mass:.3g}"
            )
        for dimension in (0, 1):
            bars = sorted(
                self.intervals_in(dimension),
                key=lambda interval: interval.lifetime,
                reverse=True,
            )
            rendered = " ".join(
                f"[{bar.birth:.3g},"
                f"{'inf' if bar.death is None else format(bar.death, '.3f')})"
                for bar in bars
            )
            lines.append(f"H{dimension} barcode (longest first): {rendered or 'empty'}")
        lines.append(
            "every declared scale is reported; no single scale is the result"
        )
        lines.append(
            "boundary: topology of recorded feature vectors only; step "
            "order and feature scaling are not assessed"
        )
        return "\n".join(lines)


def compute_barcode(trace: PersonaTrace, policy: BarcodePolicy) -> BarcodeReport:
    """Compute the exact multi-scale barcode report for one window."""
    if type(trace) is not PersonaTrace:
        raise TypeError(f"trace must be a PersonaTrace, got {trace!r}")
    if type(policy) is not BarcodePolicy:
        raise TypeError(f"policy must be a BarcodePolicy, got {policy!r}")
    n_points = len(trace.points)
    if n_points < policy.min_points:
        raise BehaviorBarcodeError(
            f"window {trace.window_id!r} has {n_points} points, below "
            f"the policy floor {policy.min_points}: thin windows are "
            "refused, not reported with a barcode they cannot support"
        )
    if n_points > policy.max_points:
        raise BehaviorBarcodeError(
            f"window {trace.window_id!r} has {n_points} points, above "
            f"the policy cap {policy.max_points}: exact reduction is "
            "refused rather than silently truncated; split the window "
            "or declare a larger cap in a new policy version"
        )
    intervals = _persistent_intervals(trace.points)
    significant = [
        interval
        for interval in intervals
        if interval.is_essential or interval.lifetime > policy.noise_lifetime
    ]
    rows: list[ScaleRow] = []
    for scale in policy.scales:
        alive = [interval for interval in intervals if interval.alive_at(scale)]
        alive_significant = [
            interval for interval in significant if interval.alive_at(scale)
        ]
        mass = sum(
            min(scale, interval.death) - interval.birth
            for interval in alive
            if interval.death is not None
        ) + sum(scale - interval.birth for interval in alive if interval.death is None)
        rows.append(
            _produce(  # type: ignore[arg-type]
                ScaleRow,
                scale=scale,
                beta0=sum(1 for interval in alive if interval.dimension == 0),
                beta1=sum(1 for interval in alive if interval.dimension == 1),
                significant_beta0=sum(
                    1 for interval in alive_significant if interval.dimension == 0
                ),
                significant_beta1=sum(
                    1 for interval in alive_significant if interval.dimension == 1
                ),
                persistence_mass=mass,
            )
        )
    fingerprint = _fingerprint(
        {"trace": trace.canonical(), "policy": policy.canonical()}
    )
    return _produce(  # type: ignore[return-value]
        BarcodeReport,
        persona_id=trace.persona_id,
        window_id=trace.window_id,
        feature_names=trace.feature_names,
        policy=policy,
        n_points=n_points,
        intervals=intervals,
        scale_rows=tuple(rows),
        trace_fingerprint=trace.fingerprint,
        points_fingerprint=_fingerprint(
            {
                "feature_names": list(trace.feature_names),
                "points": sorted(list(point) for point in trace.points),
            }
        ),
        fingerprint=fingerprint,
    )


def _matching_exists(costs: list[list[float]], threshold: float) -> bool:
    """Perfect bipartite matching where edge cost is at most threshold."""
    size = len(costs)
    match_right = [-1] * size

    def augment(left: int, seen: list[bool]) -> bool:
        for right in range(size):
            if costs[left][right] > threshold or seen[right]:
                continue
            seen[right] = True
            if match_right[right] == -1 or augment(match_right[right], seen):
                match_right[right] = left
                return True
        return False

    return all(augment(left, [False] * size) for left in range(size))


def bottleneck_distance(
    intervals_a: Sequence[BarcodeInterval],
    intervals_b: Sequence[BarcodeInterval],
    dimension: int,
) -> float:
    """Exact bottleneck distance between two barcodes in one dimension.

    Finite bars may match each other at cost
    ``max(|birth-birth'|, |death-death'|)`` or match the diagonal at
    half their lifetime. Essential bars must match essential bars at
    birth-difference cost; unequal essential counts give infinity,
    because no finite perturbation creates or destroys an essential
    class. The value is the smallest threshold admitting a perfect
    matching, found by binary search over candidate costs.
    """
    _check_int(dimension, "dimension")
    if dimension not in (0, 1):
        raise BehaviorBarcodeError(f"dimension must be 0 or 1, got {dimension}")
    sides: list[tuple[list[BarcodeInterval], list[BarcodeInterval]]] = []
    for intervals in (intervals_a, intervals_b):
        finite: list[BarcodeInterval] = []
        essential: list[BarcodeInterval] = []
        for interval in intervals:
            if type(interval) is not BarcodeInterval:
                raise TypeError(
                    f"intervals must hold BarcodeInterval, got {interval!r}"
                )
            if interval.dimension != dimension:
                continue
            (essential if interval.is_essential else finite).append(interval)
        sides.append((finite, essential))
    (finite_a, essential_a), (finite_b, essential_b) = sides
    if len(essential_a) != len(essential_b):
        return math.inf
    essential_cost = max(
        (
            abs(a.birth - b.birth)
            for a, b in zip(
                sorted(essential_a, key=lambda i: i.birth),
                sorted(essential_b, key=lambda i: i.birth),
                strict=True,
            )
        ),
        default=0.0,
    )
    size = len(finite_a) + len(finite_b)
    if size > 400:
        raise BehaviorBarcodeError(
            f"bottleneck matching refused above 400 finite bars per "
            f"dimension (got {size}): exact matching is bounded, and "
            "barcode reports under the point cap never reach it"
        )
    if size == 0:
        return essential_cost
    costs = [[math.inf] * size for _ in range(size)]
    for i, a in enumerate(finite_a):
        assert a.death is not None
        for j, b in enumerate(finite_b):
            assert b.death is not None
            costs[i][j] = max(abs(a.birth - b.birth), abs(a.death - b.death))
        for j in range(len(finite_b), size):
            costs[i][j] = (a.death - a.birth) / 2.0
    for i in range(len(finite_a), size):
        for j, b in enumerate(finite_b):
            assert b.death is not None
            costs[i][j] = (b.death - b.birth) / 2.0
        for j in range(len(finite_b), size):
            costs[i][j] = 0.0
    candidates = sorted({0.0} | {cost for row in costs for cost in row if math.isfinite(cost)})
    low, high = 0, len(candidates) - 1
    while low < high:
        middle = (low + high) // 2
        if _matching_exists(costs, candidates[middle]):
            high = middle
        else:
            low = middle + 1
    return max(essential_cost, candidates[low])


@dataclass(frozen=True)
class SingleScaleObservation:
    """An anomaly flag at one scale. Untrusted by construction.

    ``trusted`` is always False and the type is not a BarcodeReport,
    so it cannot enter regime assessment: the only path to an alert
    is bottleneck distance corroborated across declared scales.
    """

    persona_id: str
    window_id: str
    scale: float
    beta0: int
    beta1: int
    trusted: bool
    _producer_token: object = field(default=None, repr=False, compare=False)

    def __post_init__(self) -> None:
        _require_producer(
            self._producer_token, _field_values(self), "flag_single_scale"
        )
        if self.trusted is not False:
            raise BehaviorBarcodeError(
                "a single-scale observation is never trusted alone"
            )

    def summary(self) -> str:
        return (
            f"UNTRUSTED single-scale observation persona={self.persona_id} "
            f"window={self.window_id} scale={self.scale:.3g} "
            f"beta0={self.beta0} beta1={self.beta1}: not evidence of a "
            "regime change without multi-scale corroboration"
        )


def flag_single_scale(report: BarcodeReport, scale: float) -> SingleScaleObservation:
    """Flag one declared scale of a report, marked untrusted.

    Exists so operators can record what caught their eye without the
    flag acquiring evidentiary weight it has not earned.
    """
    if type(report) is not BarcodeReport:
        raise TypeError(f"report must be a BarcodeReport, got {report!r}")
    _require_producer(report._producer_token, _field_values(report), "compute_barcode")
    checked = _check_positive(scale, "scale")
    for row in report.scale_rows:
        if row.scale == checked:
            return _produce(  # type: ignore[return-value]
                SingleScaleObservation,
                persona_id=report.persona_id,
                window_id=report.window_id,
                scale=row.scale,
                beta0=row.beta0,
                beta1=row.beta1,
                trusted=False,
            )
    raise BehaviorBarcodeError(
        f"scale {checked} is not in the declared grid {report.policy.scales}: "
        "post-hoc scale choice is refused"
    )


@dataclass(frozen=True)
class RegimeAssessment:
    """Regime-change verdict with its full multi-scale evidence.

    Carries the current window's scale rows and every baseline
    window's scale rows, so the corroboration count can be audited
    from the assessment alone. Construction refuses an ALERT whose
    own fields do not meet the threshold and corroboration floor.
    """

    persona_id: str
    feature_names: tuple[str, ...]
    current_window_id: str
    baseline_window_ids: tuple[str, ...]
    nearest_baseline_window_id: str
    policy: BarcodePolicy
    verdict: RegimeVerdict
    bottleneck_h0: float
    bottleneck_h1: float
    bottleneck: float
    baseline_dispersion: float
    baselines_effectively_single_sample: bool
    corroborating_scales: tuple[float, ...]
    current_scale_rows: tuple[ScaleRow, ...]
    baseline_scale_rows: tuple[tuple[ScaleRow, ...], ...]
    reasons: tuple[str, ...]
    report_fingerprints: tuple[str, ...]
    _producer_token: object = field(default=None, repr=False, compare=False)

    def __post_init__(self) -> None:
        _require_producer(
            self._producer_token, _field_values(self), "assess_regime_change"
        )
        if type(self.policy) is not BarcodePolicy:
            raise TypeError(f"policy must be a BarcodePolicy, got {self.policy!r}")
        if not isinstance(self.feature_names, tuple) or not self.feature_names:
            raise BehaviorBarcodeError("feature_names must be a non-empty tuple")
        for name in self.feature_names:
            _check_id(name, "feature_name")
        if not isinstance(self.verdict, RegimeVerdict):
            raise TypeError(f"verdict must be a RegimeVerdict, got {self.verdict!r}")
        if len(self.baseline_window_ids) < 2:
            raise BehaviorBarcodeError(
                "a regime assessment requires at least two baseline windows"
            )
        if tuple(row.scale for row in self.current_scale_rows) != self.policy.scales:
            raise BehaviorBarcodeError(
                "current_scale_rows must cover every declared scale"
            )
        if len(self.baseline_scale_rows) != len(self.baseline_window_ids) or any(
            tuple(row.scale for row in rows) != self.policy.scales
            for rows in self.baseline_scale_rows
        ):
            raise BehaviorBarcodeError(
                "baseline_scale_rows must cover every declared scale "
                "for every baseline window"
            )
        if self.nearest_baseline_window_id not in self.baseline_window_ids:
            raise BehaviorBarcodeError(
                "nearest_baseline_window_id must name a baseline window"
            )
        if len(set(self.corroborating_scales)) != len(self.corroborating_scales):
            raise BehaviorBarcodeError("corroborating_scales contains a duplicate")
        for scale in self.corroborating_scales:
            if scale not in self.policy.scales:
                raise BehaviorBarcodeError(
                    f"corroborating scale {scale} is outside the declared grid"
                )
        if self.bottleneck != max(self.bottleneck_h0, self.bottleneck_h1) and not (
            math.isinf(self.bottleneck)
            and (math.isinf(self.bottleneck_h0) or math.isinf(self.bottleneck_h1))
        ):
            raise BehaviorBarcodeError(
                "bottleneck must equal the worse of the per-dimension distances"
            )
        over_threshold = self.bottleneck > self.policy.bottleneck_threshold
        corroborated = (
            len(self.corroborating_scales) >= self.policy.min_corroborating_scales
        )
        if self.verdict is RegimeVerdict.ALERT and not (over_threshold and corroborated):
            raise BehaviorBarcodeError(
                "ALERT requires bottleneck distance above threshold and "
                "corroboration at the declared number of scales"
            )
        if self.verdict is RegimeVerdict.SUSPECT_NOT_CORROBORATED and not (
            over_threshold and not corroborated
        ):
            raise BehaviorBarcodeError(
                "SUSPECT_NOT_CORROBORATED requires bottleneck distance "
                "above threshold without scale corroboration"
            )
        if self.verdict is RegimeVerdict.INCOHERENT_BASELINES and (
            self.baseline_dispersion <= self.policy.bottleneck_threshold
        ):
            raise BehaviorBarcodeError(
                "INCOHERENT_BASELINES requires baseline dispersion "
                "above the alert threshold"
            )
        if self.verdict is not RegimeVerdict.INCOHERENT_BASELINES and (
            self.baseline_dispersion > self.policy.bottleneck_threshold
        ):
            raise BehaviorBarcodeError(
                "baseline dispersion above the alert threshold must "
                "abstain as INCOHERENT_BASELINES, not render a verdict"
            )
        if self.verdict is RegimeVerdict.NO_ALERT and over_threshold:
            raise BehaviorBarcodeError(
                "NO_ALERT contradicts its own bottleneck field: distance "
                "above threshold is ALERT when corroborated and "
                "SUSPECT_NOT_CORROBORATED when not"
            )
        if (
            not isinstance(self.reasons, tuple)
            or not self.reasons
            or any(not isinstance(r, str) or not r.strip() for r in self.reasons)
        ):
            raise BehaviorBarcodeError("reasons must be a non-empty tuple of strings")

    @property
    def alerted(self) -> bool:
        """True only for ALERT.

        False covers NO_ALERT, SUSPECT_NOT_CORROBORATED, and the
        INCOHERENT_BASELINES abstention alike; integrators must
        branch on ``verdict`` (and ``abstained``), never treat
        ``alerted == False`` as checked-and-quiet.
        """
        _require_producer(
            self._producer_token, _field_values(self), "assess_regime_change"
        )
        return self.verdict is RegimeVerdict.ALERT

    @property
    def abstained(self) -> bool:
        """True when baselines span regimes and no verdict was rendered."""
        _require_producer(
            self._producer_token, _field_values(self), "assess_regime_change"
        )
        return self.verdict is RegimeVerdict.INCOHERENT_BASELINES

    def summary(self) -> str:
        _require_producer(
            self._producer_token, _field_values(self), "assess_regime_change"
        )
        default = default_barcode_policy()
        deviations: list[str] = []
        if self.policy.bottleneck_threshold < default.bottleneck_threshold:
            deviations.append("threshold lower")
        elif self.policy.bottleneck_threshold > default.bottleneck_threshold:
            deviations.append("threshold higher")
        if self.policy.noise_lifetime < default.noise_lifetime:
            deviations.append("noise_lifetime lower")
        elif self.policy.noise_lifetime > default.noise_lifetime:
            deviations.append("noise_lifetime higher")
        lines = [
            f"{self.verdict.value} persona={self.persona_id} "
            f"features={','.join(self.feature_names)} "
            f"window={self.current_window_id} "
            f"baselines={','.join(self.baseline_window_ids)} "
            f"nearest_baseline={self.nearest_baseline_window_id} "
            f"policy v{self.policy.version} fp={self.policy.fingerprint[:12]} "
            f"bottleneck={self.bottleneck:.3g} "
            f"(H0={self.bottleneck_h0:.3g}, H1={self.bottleneck_h1:.3g}, "
            f"threshold={self.policy.bottleneck_threshold:.3g}, "
            f"noise_lifetime={self.policy.noise_lifetime:.3g}, "
            f"baseline_dispersion={self.baseline_dispersion:.3g})"
            + (
                " DEVIATES FROM DEFAULT POLICY ("
                + ", ".join(deviations)
                + "; default is an uncalibrated starting point in "
                "operator units, deviation is not a quality grade)"
                if deviations
                else ""
            )
            + (
                " SINGLE-SAMPLE BASELINES"
                if self.baselines_effectively_single_sample
                else ""
            ),
            ("scale  current significant(beta0,beta1)  "
            "baselines significant(beta0,beta1)  corroborates"),
        ]
        for position, row in enumerate(self.current_scale_rows):
            baselines = " ".join(
                f"({rows[position].significant_beta0},"
                f"{rows[position].significant_beta1})"
                for rows in self.baseline_scale_rows
            )
            lines.append(
                f"{row.scale:<7.3f}"
                f"({row.significant_beta0},{row.significant_beta1})"
                f"{'':<27}{baselines:<36}"
                f"{'yes' if row.scale in self.corroborating_scales else 'no'}"
            )
        lines.extend(f"  {reason}" for reason in self.reasons)
        lines.append(
            "  boundary: topology of recorded feature vectors only; "
            "step order and feature scaling are not assessed"
        )
        return "\n".join(lines)


def _significant(
    report: BarcodeReport, dimension: int
) -> tuple[BarcodeInterval, ...]:
    return tuple(
        interval
        for interval in report.intervals_in(dimension)
        if interval.is_essential
        or interval.lifetime > report.policy.noise_lifetime
    )


def assess_regime_change(
    baselines: Sequence[BarcodeReport],
    current: BarcodeReport,
) -> RegimeAssessment:
    """Assess one current window against recorded baseline windows.

    ALERT exactly when the bottleneck distance to the nearest
    baseline exceeds the declared threshold and the Betti profile
    disagrees with every baseline at at least the declared number of
    scales. Distance without corroboration is
    SUSPECT_NOT_CORROBORATED; corroboration within the bottleneck
    threshold is NO_ALERT, because shape wobble inside the stability
    bound is noise until it moves the barcode.
    """
    baseline_tuple = tuple(baselines)
    if len(baseline_tuple) < 2:
        raise BehaviorBarcodeError(
            "at least two baseline windows are required: one baseline "
            "window is a single sample of the regime, and a regime "
            "change claim against it is a single-scale reading in "
            "window clothing"
        )
    for report in (*baseline_tuple, current):
        if type(report) is not BarcodeReport:
            raise TypeError(
                "baselines and current must be BarcodeReport values "
                f"from compute_barcode, got {report!r}: a single-scale "
                "observation cannot enter regime assessment"
            )
        _require_producer(
            report._producer_token, _field_values(report), "compute_barcode"
        )
    policy = current.policy
    for baseline in baseline_tuple:
        if baseline.policy.fingerprint != policy.fingerprint:
            raise BehaviorBarcodeError(
                "policy mismatch between baseline and current windows: "
                "barcodes under different scale grids or thresholds "
                "are not comparable"
            )
        if baseline.persona_id != current.persona_id:
            raise BehaviorBarcodeError(
                f"persona mismatch: baseline {baseline.persona_id!r} "
                f"against current {current.persona_id!r}"
            )
        if baseline.feature_names != current.feature_names:
            raise BehaviorBarcodeError(
                "feature mismatch between baseline and current windows: "
                f"{baseline.feature_names} against {current.feature_names}"
            )
    window_ids = [baseline.window_id for baseline in baseline_tuple]
    if len(set(window_ids)) != len(window_ids):
        raise BehaviorBarcodeError(f"duplicate baseline window_id values: {window_ids}")
    baseline_fingerprints = [b.points_fingerprint for b in baseline_tuple]
    if len(set(baseline_fingerprints)) != len(baseline_fingerprints):
        raise BehaviorBarcodeError(
            "duplicate baseline point sets: two baseline "
            "windows with identical points are one sample of the "
            "regime duplicated, not two baseline windows"
        )
    if any(b.n_points != current.n_points for b in baseline_tuple):
        raise BehaviorBarcodeError(
            "window point counts must match across baselines and "
            f"current (current={current.n_points}, baselines="
            f"{[b.n_points for b in baseline_tuple]}): sampling "
            "density alone moves beta0 and H0 death times, so a "
            "denser window of the same behavior must not alert; "
            "slice fixed-size windows"
        )
    if current.window_id in window_ids:
        raise BehaviorBarcodeError(
            "the current window is also a baseline window: a window "
            "cannot certify its own regime"
        )

    per_baseline: list[tuple[float, float, float, str]] = []
    for baseline in baseline_tuple:
        distance_h0 = bottleneck_distance(
            _significant(baseline, 0), _significant(current, 0), 0
        )
        distance_h1 = bottleneck_distance(
            _significant(baseline, 1), _significant(current, 1), 1
        )
        per_baseline.append(
            (max(distance_h0, distance_h1), distance_h0, distance_h1, baseline.window_id)
        )
    bottleneck, bottleneck_h0, bottleneck_h1, nearest = min(per_baseline)
    baseline_dispersion = 0.0
    for first, second in itertools.combinations(baseline_tuple, 2):
        for dimension in (0, 1):
            baseline_dispersion = max(
                baseline_dispersion,
                bottleneck_distance(
                    _significant(first, dimension),
                    _significant(second, dimension),
                    dimension,
                ),
            )

    corroborating: list[float] = []
    for position, scale in enumerate(policy.scales):
        current_profile = (
            current.scale_rows[position].significant_beta0,
            current.scale_rows[position].significant_beta1,
        )
        if all(
            (
                baseline.scale_rows[position].significant_beta0,
                baseline.scale_rows[position].significant_beta1,
            )
            != current_profile
            for baseline in baseline_tuple
        ):
            corroborating.append(scale)

    over_threshold = bottleneck > policy.bottleneck_threshold
    corroborated = len(corroborating) >= policy.min_corroborating_scales
    if baseline_dispersion > policy.bottleneck_threshold:
        verdict = RegimeVerdict.INCOHERENT_BASELINES
        reasons = (
            (f"baseline dispersion {baseline_dispersion:.3g} exceeds "
            f"the alert threshold {policy.bottleneck_threshold:.3g}: "
            "the baseline set spans more than one regime, so the "
            "assessment abstains; split the baselines by regime and "
            "assess against each set separately"),
        )
    elif over_threshold and corroborated:
        verdict = RegimeVerdict.ALERT
        reasons = (
            (f"bottleneck distance {bottleneck:.3g} to nearest baseline "
            f"{nearest} exceeds threshold {policy.bottleneck_threshold:.3g} "
            f"and the Betti profile disagrees with every baseline at "
            f"{len(corroborating)} declared scales {tuple(corroborating)}"),
        )
    elif over_threshold:
        verdict = RegimeVerdict.SUSPECT_NOT_CORROBORATED
        reasons = (
            (f"bottleneck distance {bottleneck:.3g} to nearest baseline "
            f"{nearest} exceeds threshold {policy.bottleneck_threshold:.3g} "
            f"but the Betti profile disagrees with every baseline at "
            f"only {len(corroborating)} declared scale(s), below the "
            f"corroboration floor {policy.min_corroborating_scales}: "
            "single-scale anomaly, not trusted as a regime change"),
        )
    elif corroborated:
        verdict = RegimeVerdict.NO_ALERT
        reasons = (
            (f"Betti profile disagrees with every baseline at "
            f"{len(corroborating)} declared scales but bottleneck "
            f"distance {bottleneck:.3g} to nearest baseline {nearest} "
            f"is within threshold {policy.bottleneck_threshold:.3g}: "
            "shape wobble inside the stability bound is noise"),
        )
    else:
        verdict = RegimeVerdict.NO_ALERT
        reasons = (
            (f"bottleneck distance {bottleneck:.3g} to nearest baseline "
            f"{nearest} is within threshold "
            f"{policy.bottleneck_threshold:.3g} and corroboration is "
            f"{len(corroborating)} of {policy.min_corroborating_scales} "
            "required scales"),
        )
    reason_list = list(reasons)
    single_sample = baseline_dispersion <= policy.noise_lifetime
    if single_sample:
        reason_list.append(
            f"baseline dispersion {baseline_dispersion:.3g} is within "
            f"the noise lifetime {policy.noise_lifetime:.3g}: the "
            "baseline windows are effectively one sample of the "
            "regime, flagged in baselines_effectively_single_sample"
        )
    finite_deaths = [
        interval.death
        for report in (*baseline_tuple, current)
        for interval in report.intervals
        if interval.death is not None
    ]
    if finite_deaths and policy.scales[-1] < min(
        death for death in finite_deaths if death > 0
    ):
        reason_list.append(
            "the declared scale grid lies entirely below the "
            "structure in these windows: corroboration is impossible "
            "on this grid and the verdict is grid-bound, not "
            "evidence about the regime"
        )
    if finite_deaths and policy.scales[0] > max(finite_deaths):
        reason_list.append(
            "the declared scale grid lies entirely beyond every "
            "finite bar death in these windows: corroboration is "
            "impossible on this grid and the verdict is grid-bound, "
            "not evidence about the regime"
        )
    return _produce(  # type: ignore[return-value]
        RegimeAssessment,
        persona_id=current.persona_id,
        feature_names=current.feature_names,
        current_window_id=current.window_id,
        baseline_window_ids=tuple(window_ids),
        nearest_baseline_window_id=nearest,
        policy=policy,
        verdict=verdict,
        bottleneck_h0=bottleneck_h0,
        bottleneck_h1=bottleneck_h1,
        bottleneck=bottleneck,
        baseline_dispersion=baseline_dispersion,
        baselines_effectively_single_sample=single_sample,
        corroborating_scales=tuple(corroborating),
        current_scale_rows=current.scale_rows,
        baseline_scale_rows=tuple(baseline.scale_rows for baseline in baseline_tuple),
        reasons=tuple(reason_list),
        report_fingerprints=tuple(
            [baseline.fingerprint for baseline in baseline_tuple]
            + [current.fingerprint]
        ),
    )


def _exact_keys(payload: Mapping[str, object], expected: set[str], what: str) -> None:
    if set(payload) != expected:
        raise BehaviorBarcodeError(
            f"{what} must carry exactly keys {sorted(expected)}, "
            f"got {sorted(payload)}"
        )


def trace_from_json(payload: object) -> PersonaTrace:
    """Parse one trace window from strict JSON (exact keys)."""
    if not isinstance(payload, Mapping):
        raise BehaviorBarcodeError(f"trace must be a JSON object, got {payload!r}")
    _exact_keys(
        payload, {"persona_id", "window_id", "feature_names", "points"}, "trace"
    )
    feature_names = payload["feature_names"]
    points = payload["points"]
    if not isinstance(feature_names, list) or not all(
        isinstance(name, str) for name in feature_names
    ):
        raise BehaviorBarcodeError("feature_names must be a list of strings")
    if not isinstance(points, list):
        raise BehaviorBarcodeError("points must be a list of coordinate lists")
    rows: list[tuple[float, ...]] = []
    for point in points:
        if not isinstance(point, list):
            raise BehaviorBarcodeError("each point must be a list of numbers")
        row: list[float] = []
        for coordinate in point:
            if isinstance(coordinate, bool) or not isinstance(
                coordinate, (int, float)
            ):
                raise BehaviorBarcodeError(
                    f"coordinates must be numbers, got {coordinate!r}"
                )
            try:
                row.append(float(coordinate))
            except OverflowError:
                raise BehaviorBarcodeError(
                    f"coordinate out of range: {coordinate!r}"
                ) from None
        rows.append(tuple(row))
    persona_id = payload["persona_id"]
    window_id = payload["window_id"]
    if not isinstance(persona_id, str) or not isinstance(window_id, str):
        raise BehaviorBarcodeError("persona_id and window_id must be strings")
    return PersonaTrace(
        persona_id=persona_id,
        window_id=window_id,
        feature_names=tuple(feature_names),
        points=tuple(rows),
    )


def policy_from_json(payload: object) -> BarcodePolicy:
    """Parse a policy from strict JSON (exact keys, declared grid)."""
    if not isinstance(payload, Mapping):
        raise BehaviorBarcodeError(f"policy must be a JSON object, got {payload!r}")
    _exact_keys(
        payload,
        {
            "version",
            "scales",
            "bottleneck_threshold",
            "min_corroborating_scales",
            "min_points",
            "max_points",
            "noise_lifetime",
        },
        "policy",
    )
    scales = payload["scales"]
    if not isinstance(scales, list):
        raise BehaviorBarcodeError("scales must be a list of numbers")
    version = payload["version"]
    if not isinstance(version, str):
        raise BehaviorBarcodeError("version must be a string")
    return BarcodePolicy(
        version=version,
        scales=tuple(scales),  # type: ignore[arg-type]
        bottleneck_threshold=payload["bottleneck_threshold"],  # type: ignore[arg-type]
        min_corroborating_scales=payload["min_corroborating_scales"],  # type: ignore[arg-type]
        min_points=payload["min_points"],  # type: ignore[arg-type]
        max_points=payload["max_points"],  # type: ignore[arg-type]
        noise_lifetime=payload["noise_lifetime"],  # type: ignore[arg-type]
    )


__all__ = [
    "MIN_SCALE_RATIO",
    "BarcodeInterval",
    "BarcodePolicy",
    "BarcodeReport",
    "BehaviorBarcodeError",
    "PersonaTrace",
    "RegimeAssessment",
    "RegimeVerdict",
    "ScaleRow",
    "SingleScaleObservation",
    "assess_regime_change",
    "bottleneck_distance",
    "compute_barcode",
    "default_barcode_policy",
    "flag_single_scale",
    "policy_from_json",
    "trace_from_json",
]
