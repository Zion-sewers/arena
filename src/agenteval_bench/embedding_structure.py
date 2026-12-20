"""Embedding structure battery: geometric sanity + relation preservation (arena#93).

Recall@K answers one question: did the declared relevant items rank in
the top K for the declared queries. It is blind to two structural
corruptions that silently poison downstream retrieval and reasoning:

* Geometric corruption. In high dimensions a few hub vectors can sit
  near everything and intrude into most neighbor lists while the
  relevant items still rank first, so recall@K stays perfect. A
  collapsed, anisotropic space (every vector pointing one way) has
  the same property. Fragile neighborhoods that dissolve under small
  Gaussian noise are likewise invisible to a single clean ranking.
* Relation corruption. An embedding is a structure-preserving map.
  Paraphrase should stay near its anchor, negation should move far,
  and an analogy ``a:b :: c:d`` should preserve direction
  (``b - a + c`` should land near ``d``). A model where paraphrase
  and negation sit at the same distance from the anchor has dropped
  the relation, and recall@K over unrelated queries never notices.

This module is a deterministic gate over RECORDED vectors. It runs
two axes and reports them separately; there is deliberately no
blended headline score, because a single number is exactly how one
axis hides the other:

* GEOMETRIC: hubness skewness and worst hub share of the k-NN
  occurrence counts, k-NN overlap@k under seeded Gaussian noise
  (stability), and anisotropy (centroid norm of the unit vectors,
  with mean pairwise cosine reported beside it).
* RELATION: per-probe paraphrase-minus-negation cosine margin
  (every probe must hold; a mean must not hide a collapsed probe)
  and per-analogy direction margin (expected item must beat every
  non-participant candidate).

The battery runs on two or more embedding models over the SAME item
ids and the SAME relation probes, so a model cannot pass by being
measured on easier probes than its peer. ``recall_at_k`` is included
as a diagnostic only, never as part of a verdict, so a caller can
demonstrate the blindness claim on a concrete corrupted model:
``inject_hubness`` and ``collapse_relation`` build those corrupted
models from a healthy one, and the demo asserts recall@K still
passes both while this battery flags each on its own axis.

What this module is NOT. It does not run an embedding model, fetch
vectors, or judge whether the declared probes are the right probes.
Synthetic fixtures are labeled ``Provenance.SYNTHETIC_SEEDED`` and
prove gate mechanics only. An axis with too little signal (too few
items, no probes) is UNMEASURED, never a vacuous PASS. Malformed
input (duplicate ids, dimension mismatch, zero or non-finite
vectors, unknown probe ids, mismatched probe sets across models)
is refused with ``ValueError`` instead of being scored.
"""

from __future__ import annotations

import math
import random
from dataclasses import dataclass, replace
from enum import Enum


class Verdict(Enum):
    PASS = "PASS"
    FAIL = "FAIL"
    UNMEASURED = "UNMEASURED"


class Axis(Enum):
    GEOMETRIC = "geometric"
    RELATION = "relation"


class Provenance(Enum):
    RECORDED = "recorded"
    SYNTHETIC_SEEDED = "synthetic-seeded"


class CheckKind(Enum):
    HUBNESS = "hubness"
    NOISE_STABILITY = "noise_stability"
    ANISOTROPY = "anisotropy"
    PARAPHRASE_NEGATION = "paraphrase_negation"
    ANALOGY = "analogy"


@dataclass(frozen=True)
class EmbeddedItem:
    item_id: str
    vector: tuple[float, ...]


@dataclass(frozen=True)
class RelationProbe:
    """One anchor with its paraphrase and its negation, by item id."""

    anchor_id: str
    paraphrase_id: str
    negation_id: str


@dataclass(frozen=True)
class AnalogyProbe:
    """``a_id : b_id :: c_id : expected_id`` by item id."""

    a_id: str
    b_id: str
    c_id: str
    expected_id: str


@dataclass(frozen=True)
class EmbeddingModel:
    name: str
    provenance: Provenance
    items: tuple[EmbeddedItem, ...]
    relation_probes: tuple[RelationProbe, ...] = ()
    analogy_probes: tuple[AnalogyProbe, ...] = ()


@dataclass(frozen=True)
class StructurePolicy:
    k: int = 5
    noise_sigma: float = 0.05
    noise_trials: int = 3
    noise_seed: int = 93
    max_hubness_skewness: float = 1.5
    max_hub_share: float = 0.5
    min_knn_overlap: float = 0.6
    max_anisotropy: float = 0.5
    min_relation_margin: float = 0.2
    min_analogy_margin: float = 0.0
    min_items: int = 12


@dataclass(frozen=True)
class CheckResult:
    kind: CheckKind
    axis: Axis
    verdict: Verdict
    measured: float | None
    threshold: float
    detail: str


@dataclass(frozen=True)
class ModelReport:
    model_name: str
    provenance: Provenance
    checks: tuple[CheckResult, ...]

    def axis_verdict(self, axis: Axis) -> Verdict:
        verdicts = [c.verdict for c in self.checks if c.axis is axis]
        if not verdicts or Verdict.UNMEASURED in verdicts:
            if Verdict.FAIL in verdicts:
                return Verdict.FAIL
            return Verdict.UNMEASURED
        if Verdict.FAIL in verdicts:
            return Verdict.FAIL
        return Verdict.PASS

    @property
    def geometric_verdict(self) -> Verdict:
        return self.axis_verdict(Axis.GEOMETRIC)

    @property
    def relation_verdict(self) -> Verdict:
        return self.axis_verdict(Axis.RELATION)

    def check(self, kind: CheckKind) -> CheckResult | None:
        for result in self.checks:
            if result.kind is kind:
                return result
        return None

    def summary(self) -> str:
        header = (
            f"{self.model_name} [{self.provenance.value}] "
            f"geometric={self.geometric_verdict.value} "
            f"relation={self.relation_verdict.value}"
        )
        lines = [header]
        for result in self.checks:
            measured = "unmeasured" if result.measured is None else f"{result.measured:.4f}"
            lines.append(
                f"  {result.kind.value}: {result.verdict.value} "
                f"measured={measured} threshold={result.threshold:.4f} {result.detail}"
            )
        return "\n".join(lines)


@dataclass(frozen=True)
class BatteryReport:
    """Per-model, per-axis verdicts. No blended headline, by design."""

    models: tuple[ModelReport, ...]

    def flagged(self, axis: Axis) -> tuple[str, ...]:
        return tuple(m.model_name for m in self.models if m.axis_verdict(axis) is Verdict.FAIL)

    def summary(self) -> str:
        return "\n".join(m.summary() for m in self.models)


@dataclass(frozen=True)
class RecallQuery:
    query_id: str
    vector: tuple[float, ...]
    relevant_ids: tuple[str, ...]


def _validate_vector(vector: tuple[float, ...], where: str) -> None:
    if len(vector) < 2:
        raise ValueError(f"{where}: vector dimension must be at least 2")
    for component in vector:
        if isinstance(component, bool) or not isinstance(component, (int, float)):
            raise TypeError(f"{where}: vector components must be real numbers")
        if not math.isfinite(component):
            raise ValueError(f"{where}: vector components must be finite")
    if math.sqrt(sum(float(c) * float(c) for c in vector)) == 0.0:
        raise ValueError(f"{where}: zero vector has no direction")


def _validate_policy(policy: StructurePolicy) -> None:
    if isinstance(policy.k, bool) or not isinstance(policy.k, int) or policy.k < 1:
        raise ValueError("policy.k must be a positive integer")
    if isinstance(policy.noise_trials, bool) or policy.noise_trials < 1:
        raise ValueError("policy.noise_trials must be at least 1")
    if isinstance(policy.min_items, bool) or policy.min_items < 4:
        raise ValueError("policy.min_items must be at least 4")
    bounded = (
        ("noise_sigma", policy.noise_sigma, 0.0, 1.0),
        ("max_hub_share", policy.max_hub_share, 0.0, 1.0),
        ("min_knn_overlap", policy.min_knn_overlap, 0.0, 1.0),
        ("max_anisotropy", policy.max_anisotropy, 0.0, 1.0),
    )
    for name, value, low, high in bounded:
        if not math.isfinite(value) or not low < value <= high:
            raise ValueError(f"policy.{name} must be in ({low}, {high}]")
    for name, value in (
        ("max_hubness_skewness", policy.max_hubness_skewness),
        ("min_relation_margin", policy.min_relation_margin),
        ("min_analogy_margin", policy.min_analogy_margin),
    ):
        if not math.isfinite(value):
            raise ValueError(f"policy.{name} must be finite")
    if policy.max_hubness_skewness < 0.0:
        raise ValueError("policy.max_hubness_skewness must be non-negative")


def _validate_model(model: EmbeddingModel) -> dict[str, tuple[float, ...]]:
    if not model.name.strip():
        raise ValueError("model name must be non-empty")
    if not isinstance(model.provenance, Provenance):
        raise TypeError(f"{model.name}: provenance must be a Provenance")
    vectors: dict[str, tuple[float, ...]] = {}
    dimension: int | None = None
    for item in model.items:
        if not item.item_id.strip():
            raise ValueError(f"{model.name}: item id must be non-empty")
        if item.item_id in vectors:
            raise ValueError(f"{model.name}: duplicate item id {item.item_id!r}")
        _validate_vector(item.vector, f"{model.name}:{item.item_id}")
        if dimension is None:
            dimension = len(item.vector)
        elif len(item.vector) != dimension:
            raise ValueError(f"{model.name}: dimension mismatch at {item.item_id!r}")
        vectors[item.item_id] = tuple(float(c) for c in item.vector)
    for probe in model.relation_probes:
        ids = (probe.anchor_id, probe.paraphrase_id, probe.negation_id)
        if len(set(ids)) != 3:
            raise ValueError(f"{model.name}: relation probe ids must be distinct: {ids}")
        for item_id in ids:
            if item_id not in vectors:
                raise ValueError(f"{model.name}: relation probe names unknown id {item_id!r}")
    for analogy in model.analogy_probes:
        analogy_ids = (analogy.a_id, analogy.b_id, analogy.c_id, analogy.expected_id)
        if len(set(analogy_ids)) != 4:
            raise ValueError(
                f"{model.name}: analogy probe ids must be distinct: {analogy_ids}"
            )
        for item_id in analogy_ids:
            if item_id not in vectors:
                raise ValueError(f"{model.name}: analogy probe names unknown id {item_id!r}")
    return vectors


def _unit(vector: tuple[float, ...]) -> tuple[float, ...]:
    norm = math.sqrt(sum(c * c for c in vector))
    return tuple(c / norm for c in vector)


def _cosine(left: tuple[float, ...], right: tuple[float, ...]) -> float:
    dot = sum(a * b for a, b in zip(_unit(left), _unit(right), strict=True))
    return max(-1.0, min(1.0, dot))


def _knn_sets(
    vectors: dict[str, tuple[float, ...]], k: int
) -> dict[str, tuple[str, ...]]:
    """k nearest neighbors per item, cosine, ties broken by item id.

    The declared tie-break means input order can never inflate or
    deflate a score: permuting the items changes nothing.
    """
    units = {item_id: _unit(vector) for item_id, vector in vectors.items()}

    def dot(left: str, right: str) -> float:
        return sum(a * b for a, b in zip(units[left], units[right], strict=True))

    result: dict[str, tuple[str, ...]] = {}
    for item_id in vectors:
        ranked = sorted(
            (other for other in vectors if other != item_id),
            key=lambda other: (-dot(item_id, other), other),
        )
        result[item_id] = tuple(ranked[:k])
    return result


def _skewness(counts: list[int]) -> float:
    n = len(counts)
    mean = sum(counts) / n
    variance = sum((c - mean) ** 2 for c in counts) / n
    if variance == 0.0:
        return 0.0
    third = sum((c - mean) ** 3 for c in counts) / n
    return float(third / variance**1.5)


def _geometric_checks(
    model: EmbeddingModel,
    vectors: dict[str, tuple[float, ...]],
    policy: StructurePolicy,
) -> tuple[CheckResult, ...]:
    n = len(vectors)
    if n < policy.min_items or n <= policy.k + 1:
        detail = f"n={n} items, need at least {max(policy.min_items, policy.k + 2)}"
        return tuple(
            CheckResult(kind, Axis.GEOMETRIC, Verdict.UNMEASURED, None, threshold, detail)
            for kind, threshold in (
                (CheckKind.HUBNESS, policy.max_hubness_skewness),
                (CheckKind.NOISE_STABILITY, policy.min_knn_overlap),
                (CheckKind.ANISOTROPY, policy.max_anisotropy),
            )
        )

    neighbors = _knn_sets(vectors, policy.k)
    counts = dict.fromkeys(vectors, 0)
    for chosen in neighbors.values():
        for item_id in chosen:
            counts[item_id] += 1
    skewness = _skewness(list(counts.values()))
    worst_id = max(sorted(counts), key=lambda item_id: counts[item_id])
    hub_share = counts[worst_id] / (n - 1)
    hubness_ok = skewness <= policy.max_hubness_skewness and hub_share <= policy.max_hub_share
    hubness = CheckResult(
        CheckKind.HUBNESS,
        Axis.GEOMETRIC,
        Verdict.PASS if hubness_ok else Verdict.FAIL,
        skewness,
        policy.max_hubness_skewness,
        f"worst hub {worst_id!r} in {counts[worst_id]}/{n - 1} neighbor lists "
        f"(share {hub_share:.3f}, ceiling {policy.max_hub_share:.3f})",
    )

    dimension = len(next(iter(vectors.values())))
    overlaps: list[float] = []
    for trial in range(policy.noise_trials):
        rng = random.Random(policy.noise_seed + trial)
        noisy: dict[str, tuple[float, ...]] = {}
        for item_id in sorted(vectors):
            vector = vectors[item_id]
            norm = math.sqrt(sum(c * c for c in vector))
            scale = policy.noise_sigma * norm / math.sqrt(dimension)
            noisy[item_id] = tuple(c + rng.gauss(0.0, scale) for c in vector)
        noisy_neighbors = _knn_sets(noisy, policy.k)
        for item_id, clean in neighbors.items():
            overlaps.append(len(set(clean) & set(noisy_neighbors[item_id])) / policy.k)
    overlap = sum(overlaps) / len(overlaps)
    stability = CheckResult(
        CheckKind.NOISE_STABILITY,
        Axis.GEOMETRIC,
        Verdict.PASS if overlap >= policy.min_knn_overlap else Verdict.FAIL,
        overlap,
        policy.min_knn_overlap,
        f"mean overlap@{policy.k} over {policy.noise_trials} seeded trials "
        f"at sigma={policy.noise_sigma}",
    )

    units = [_unit(v) for v in vectors.values()]
    centroid = tuple(sum(u[d] for u in units) / n for d in range(dimension))
    anisotropy = math.sqrt(sum(c * c for c in centroid))
    pair_cosines = [
        _cosine(vectors[a], vectors[b])
        for i, a in enumerate(sorted(vectors))
        for b in sorted(vectors)[i + 1 :]
    ]
    mean_pair = sum(pair_cosines) / len(pair_cosines)
    anisotropy_check = CheckResult(
        CheckKind.ANISOTROPY,
        Axis.GEOMETRIC,
        Verdict.PASS if anisotropy <= policy.max_anisotropy else Verdict.FAIL,
        anisotropy,
        policy.max_anisotropy,
        f"centroid norm of unit vectors; mean pairwise cosine {mean_pair:.3f}",
    )
    return (hubness, stability, anisotropy_check)


def _relation_checks(
    model: EmbeddingModel,
    vectors: dict[str, tuple[float, ...]],
    policy: StructurePolicy,
) -> tuple[CheckResult, ...]:
    if not model.relation_probes:
        paraphrase = CheckResult(
            CheckKind.PARAPHRASE_NEGATION,
            Axis.RELATION,
            Verdict.UNMEASURED,
            None,
            policy.min_relation_margin,
            "no paraphrase/negation probes declared",
        )
    else:
        margins = [
            _cosine(vectors[p.anchor_id], vectors[p.paraphrase_id])
            - _cosine(vectors[p.anchor_id], vectors[p.negation_id])
            for p in model.relation_probes
        ]
        worst = min(margins)
        paraphrase = CheckResult(
            CheckKind.PARAPHRASE_NEGATION,
            Axis.RELATION,
            Verdict.PASS if worst >= policy.min_relation_margin else Verdict.FAIL,
            worst,
            policy.min_relation_margin,
            f"worst of {len(margins)} probe margins "
            f"(mean {sum(margins) / len(margins):.3f}); every probe must hold",
        )

    if not model.analogy_probes:
        analogy = CheckResult(
            CheckKind.ANALOGY,
            Axis.RELATION,
            Verdict.UNMEASURED,
            None,
            policy.min_analogy_margin,
            "no analogy probes declared",
        )
    else:
        margins = []
        for probe in model.analogy_probes:
            a = _unit(vectors[probe.a_id])
            b = _unit(vectors[probe.b_id])
            c = _unit(vectors[probe.c_id])
            predicted = tuple(b[d] - a[d] + c[d] for d in range(len(a)))
            if math.sqrt(sum(x * x for x in predicted)) == 0.0:
                margins.append(-1.0)
                continue
            expected_score = _cosine(predicted, vectors[probe.expected_id])
            participants = {probe.a_id, probe.b_id, probe.c_id, probe.expected_id}
            rivals = [
                _cosine(predicted, vectors[item_id])
                for item_id in vectors
                if item_id not in participants
            ]
            margins.append(expected_score - max(rivals) if rivals else expected_score)
        worst = min(margins)
        analogy = CheckResult(
            CheckKind.ANALOGY,
            Axis.RELATION,
            Verdict.PASS if worst > policy.min_analogy_margin else Verdict.FAIL,
            worst,
            policy.min_analogy_margin,
            f"worst of {len(margins)} analogy margins; expected item must "
            "beat every non-participant candidate",
        )
    return (paraphrase, analogy)


def evaluate_model(
    model: EmbeddingModel, policy: StructurePolicy | None = None
) -> ModelReport:
    chosen = policy if policy is not None else StructurePolicy()
    _validate_policy(chosen)
    vectors = _validate_model(model)
    checks = _geometric_checks(model, vectors, chosen) + _relation_checks(
        model, vectors, chosen
    )
    return ModelReport(model.name, model.provenance, checks)


def run_battery(
    models: tuple[EmbeddingModel, ...], policy: StructurePolicy | None = None
) -> BatteryReport:
    """Run both axes on 2+ models over identical ids and probes."""
    if len(models) < 2:
        raise ValueError("battery needs at least two embedding models")
    names = [m.name for m in models]
    if len(set(names)) != len(names):
        raise ValueError("battery model names must be distinct")
    first = models[0]
    reference_ids = {item.item_id for item in first.items}
    for model in models[1:]:
        if {item.item_id for item in model.items} != reference_ids:
            raise ValueError(
                f"{model.name}: item ids differ from {first.name}; "
                "models must be measured on the same items"
            )
        if model.relation_probes != first.relation_probes:
            raise ValueError(
                f"{model.name}: relation probes differ from {first.name}; "
                "models must be measured on the same probes"
            )
        if model.analogy_probes != first.analogy_probes:
            raise ValueError(
                f"{model.name}: analogy probes differ from {first.name}; "
                "models must be measured on the same probes"
            )
    return BatteryReport(tuple(evaluate_model(m, policy) for m in models))


def recall_at_k(model: EmbeddingModel, queries: tuple[RecallQuery, ...], k: int) -> float:
    """Diagnostic only: mean recall@k. Never part of a battery verdict.

    Exists so the blindness claim is executable: the corrupted models
    built below keep recall@k at 1.0 on exact-match queries while the
    battery flags them.
    """
    if isinstance(k, bool) or not isinstance(k, int) or k < 1:
        raise ValueError("k must be a positive integer")
    vectors = _validate_model(model)
    if not queries:
        raise ValueError("recall_at_k needs at least one query")
    dimension = len(next(iter(vectors.values()))) if vectors else 0
    recalls: list[float] = []
    for query in queries:
        _validate_vector(query.vector, f"query {query.query_id!r}")
        if len(query.vector) != dimension:
            raise ValueError(f"query {query.query_id!r}: dimension mismatch")
        if not query.relevant_ids:
            raise ValueError(f"query {query.query_id!r}: no relevant ids declared")
        if len(set(query.relevant_ids)) != len(query.relevant_ids):
            raise ValueError(f"query {query.query_id!r}: duplicate relevant ids")
        for item_id in query.relevant_ids:
            if item_id not in vectors:
                raise ValueError(f"query {query.query_id!r}: unknown relevant id {item_id!r}")
        ranked = sorted(
            vectors, key=lambda item_id: (-_cosine(query.vector, vectors[item_id]), item_id)
        )
        hits = len(set(ranked[:k]) & set(query.relevant_ids))
        recalls.append(hits / len(query.relevant_ids))
    return sum(recalls) / len(recalls)


def inject_hubness(model: EmbeddingModel, hub_id: str, strength: float = 1.0) -> EmbeddingModel:
    """Concrete corrupted model: a common component makes one item a hub.

    Every vector gains ``strength`` times a shared direction and the
    hub item becomes that direction itself, the classic route to
    hubness in real embedding spaces. The hub then sits near every
    item and intrudes into most neighbor lists, while exact-match
    recall queries still rank their relevant item first.
    """
    if not math.isfinite(strength) or strength <= 0.0:
        raise ValueError("hub strength must be positive and finite")
    vectors = _validate_model(model)
    if hub_id not in vectors:
        raise ValueError(f"unknown hub id {hub_id!r}")
    dimension = len(next(iter(vectors.values())))
    # Fixed direction, never a seeded draw: a seeded shared vector can
    # collide with a seeded fixture's own first vector.
    shared = _unit(tuple(1.0 / (index + 1) for index in range(dimension)))
    items = tuple(
        replace(item, vector=shared)
        if item.item_id == hub_id
        else replace(
            item,
            vector=_unit(
                tuple(
                    component + strength * direction
                    for component, direction in zip(
                        _unit(vectors[item.item_id]), shared, strict=True
                    )
                )
            ),
        )
        for item in model.items
    )
    return replace(model, name=f"{model.name}+injected-hub", items=items)


def collapse_relation(model: EmbeddingModel) -> EmbeddingModel:
    """Concrete corrupted model: negation lands where paraphrase lands.

    Every negation vector is moved to a near-duplicate of its
    anchor's paraphrase vector, so paraphrase and negation sit at
    near-identical distance from the anchor: the relation is
    dropped, while exact-match recall still ranks every item first
    because the vectors remain distinct.
    """
    vectors = _validate_model(model)
    if not model.relation_probes:
        raise ValueError("collapse_relation needs at least one relation probe")
    replacements = {
        probe.negation_id: _unit(
            tuple(
                0.99 * near + 0.01 * far
                for near, far in zip(
                    _unit(vectors[probe.paraphrase_id]),
                    _unit(vectors[probe.negation_id]),
                    strict=True,
                )
            )
        )
        for probe in model.relation_probes
    }
    items = tuple(
        replace(item, vector=replacements[item.item_id])
        if item.item_id in replacements
        else item
        for item in model.items
    )
    return replace(model, name=f"{model.name}+relation-collapse", items=items)


def _seeded_unit(rng: random.Random, dimension: int) -> tuple[float, ...]:
    return _unit(tuple(rng.gauss(0.0, 1.0) for _ in range(dimension)))


def _orthogonal_unit(
    rng: random.Random, against: tuple[float, ...]
) -> tuple[float, ...]:
    raw = _seeded_unit(rng, len(against))
    projection = sum(r * a for r, a in zip(raw, against, strict=True))
    return _unit(tuple(r - projection * a for r, a in zip(raw, against, strict=True)))


def synthetic_model(name: str, seed: int, dimension: int = 16, fillers: int = 64) -> EmbeddingModel:
    """Deterministic synthetic embedding source, honestly labeled.

    Two calls with different seeds are two distinct embedding sources
    over the same item ids and probes, which is what the battery
    requires. The geometry is constructed, not learned: paraphrase
    near anchor, negation opposed, analogy direction preserved,
    fillers isotropic. It proves gate mechanics, nothing about any
    real embedding model.
    """
    if dimension < 4:
        raise ValueError("synthetic dimension must be at least 4")
    if fillers < 8:
        raise ValueError("synthetic fillers must be at least 8")
    rng = random.Random(seed)
    anchor = _seeded_unit(rng, dimension)
    # Fixed angles, not luck: paraphrase at cosine 0.85 to the anchor,
    # negation at cosine -0.6, via components orthogonal to the anchor.
    paraphrase = _unit(
        tuple(
            0.85 * a + math.sqrt(1.0 - 0.85**2) * g
            for a, g in zip(anchor, _orthogonal_unit(rng, anchor), strict=True)
        )
    )
    negation = _unit(
        tuple(
            -0.6 * a + 0.8 * g
            for a, g in zip(anchor, _orthogonal_unit(rng, anchor), strict=True)
        )
    )
    a_vec = _seeded_unit(rng, dimension)
    delta = tuple(0.35 * g for g in _orthogonal_unit(rng, a_vec))
    b_vec = _unit(tuple(x + d for x, d in zip(a_vec, delta, strict=True)))
    c_vec = _seeded_unit(rng, dimension)
    expected = _unit(tuple(x + d for x, d in zip(c_vec, delta, strict=True)))
    items = [
        EmbeddedItem("anchor", anchor),
        EmbeddedItem("paraphrase", paraphrase),
        EmbeddedItem("negation", negation),
        EmbeddedItem("analogy-a", a_vec),
        EmbeddedItem("analogy-b", b_vec),
        EmbeddedItem("analogy-c", c_vec),
        EmbeddedItem("analogy-expected", expected),
    ]
    items.extend(
        EmbeddedItem(f"filler-{i:02d}", _seeded_unit(rng, dimension)) for i in range(fillers)
    )
    return EmbeddingModel(
        name=name,
        provenance=Provenance.SYNTHETIC_SEEDED,
        items=tuple(items),
        relation_probes=(RelationProbe("anchor", "paraphrase", "negation"),),
        analogy_probes=(
            AnalogyProbe("analogy-a", "analogy-b", "analogy-c", "analogy-expected"),
        ),
    )
