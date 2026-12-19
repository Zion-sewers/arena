"""Hard-negative retrieval / embedding eval (arena#67).

Embedding quality is usually quoted as raw similarity. Similarity alone
misses the failure modes that matter downstream: hard near-misses that
outrank the right item, under-retrieval that starves reasoning of
context, over-retrieval that floods it, paraphrase instability, drift
between snapshots, modality imbalance, and representation collapse
where every vector points the same way.

What this module is. A deterministic gate over RECORDED embeddings:
a corpus snapshot, queries with declared relevant and hard-negative
item ids, optional paraphrase vectors, and an optional baseline
snapshot of the same corpus. It ranks by cosine similarity with a
declared tie-break (item id ascending, so input order can never
inflate a score) and reports named checks:

* RANKING: mean recall@K, precision@K, and MRR against policy floors.
* HARD_NEGATIVE: declared positive/hard-negative separation
  margin, triplet violation rate, intrusion into the top K, and
  mined nearest-non-relevant displacement (near-misses nobody
  declared, surfaced by the ranking itself).
* RETRIEVAL_BALANCE: under-retrieval rate (relevant items missing
  from the top K) and over-retrieval rate (irrelevant share of the
  top K), each against its own ceiling, classified per query.
* PARAPHRASE_STABILITY: query/paraphrase cosine and top-K overlap.
* DRIFT: mean and max 1-cosine displacement per item from the
  baseline snapshot, plus recall@K degradation versus baseline.
* MODALITY: per-modality recall@K, the max-min gap across
  modalities, and cross-modal recall (relevant items whose modality
  differs from the query modality).
* COLLAPSE: mean pairwise cosine, worst per-modality pairwise
  cosine, and centroid norm (anisotropy); a corpus whose vectors
  all point one way cannot separate anything.
* GROUNDING: paired with/without-retrieval grounded-answer delta.
  Retrieval that does not move downstream grounding is decoration.

Recall and precision are also reported normalized by their
achievable ceiling when the relevant-set size differs from K, and
the gates judge the normalized values, so ordinary qrels do not
false-fail on arithmetic. Drift snapshots must share one aligned
embedding space.

What this module is NOT. It does not run an embedding model or a
vector store: recorded vectors in, verdict out, reproducible in CI.
It cannot judge whether the declared relevant/hard-negative labels
are the right labels. An absent signal (no hard negatives declared,
no baseline, one modality) is named as absent and is UNMEASURED,
never a vacuous PASS, with or without ``require_all`` (the flag is
accepted for compatibility; strictness is unconditional). Partial
signals are coverage-gated the same way: a check measured on fewer
than ``policy.min_signal_coverage`` of the queries cannot PASS.
"""

from __future__ import annotations

import itertools
import json
import math
from dataclasses import dataclass, field
from enum import Enum


class RetrievalVerdict(Enum):
    PASS = "PASS"
    FAIL = "FAIL"
    UNMEASURED = "UNMEASURED"


class Modality(Enum):
    TEXT = "text"
    IMAGE = "image"
    AUDIO = "audio"
    VIDEO = "video"


class CheckKind(Enum):
    RANKING = "ranking"
    HARD_NEGATIVE = "hard_negative"
    RETRIEVAL_BALANCE = "retrieval_balance"
    PARAPHRASE_STABILITY = "paraphrase_stability"
    DRIFT = "drift"
    MODALITY = "modality"
    COLLAPSE = "collapse"
    GROUNDING = "grounding"


class Balance(Enum):
    BALANCED = "balanced"
    UNDER = "under"
    OVER = "over"
    BOTH = "both"


def _as_float(value: float, what: str) -> float:
    try:
        return float(value)
    except OverflowError:
        raise ValueError(f"{what} is out of range") from None


def _require_text(value: object, what: str) -> str:
    if not isinstance(value, str):
        raise TypeError(f"{what} must be a string")
    if not value.strip():
        raise ValueError(f"{what} must be a non-empty string")
    return value


def _require_vector(value: object, what: str) -> tuple[float, ...]:
    if not isinstance(value, tuple) or not value:
        raise TypeError(f"{what} must be a non-empty tuple of floats")
    out: list[float] = []
    for component in value:
        if isinstance(component, bool) or not isinstance(component, (int, float)):
            raise TypeError(f"{what} components must be numbers")
        number = _as_float(component, what)
        if not math.isfinite(number):
            raise ValueError(f"{what} components must be finite")
        out.append(number)
    scale = max(abs(c) for c in out)
    if scale == 0.0:
        raise ValueError(f"{what} must not be the zero vector")
    # Scale by the largest component: cosine is scale-invariant, and
    # unscaled components near 1e308 overflow when squared.
    return tuple(c / scale for c in out)


def _require_id_tuple(value: object, what: str) -> tuple[str, ...]:
    if not isinstance(value, tuple) or not all(isinstance(v, str) for v in value):
        raise TypeError(f"{what} must be a tuple of str")
    for item in value:
        _require_text(item, what)
    if len(set(value)) != len(value):
        raise ValueError(f"{what} must not contain duplicates")
    return value


def _require_unit(value: object, what: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise TypeError(f"{what} must be a number")
    number = _as_float(value, what)
    if not math.isfinite(number) or not 0.0 <= number <= 1.0:
        raise ValueError(f"{what} must be in [0, 1]")
    return number


@dataclass(frozen=True)
class CorpusItem:
    item_id: str
    vector: tuple[float, ...]
    modality: Modality = Modality.TEXT

    def __post_init__(self) -> None:
        _require_text(self.item_id, "corpus item id")
        object.__setattr__(self, "vector", _require_vector(self.vector, "item vector"))
        if not isinstance(self.modality, Modality):
            raise TypeError("item modality must be a Modality")


@dataclass(frozen=True)
class QueryCase:
    query_id: str
    vector: tuple[float, ...]
    relevant_ids: tuple[str, ...]
    hard_negative_ids: tuple[str, ...] = ()
    paraphrases: tuple[tuple[float, ...], ...] = ()
    modality: Modality = Modality.TEXT

    def __post_init__(self) -> None:
        _require_text(self.query_id, "query id")
        object.__setattr__(self, "vector", _require_vector(self.vector, "query vector"))
        _require_id_tuple(self.relevant_ids, "relevant_ids")
        if not self.relevant_ids:
            raise ValueError(
                "relevant_ids must be non-empty: a query with no declared "
                "relevant item would inflate every ranking metric"
            )
        _require_id_tuple(self.hard_negative_ids, "hard_negative_ids")
        overlap = set(self.relevant_ids) & set(self.hard_negative_ids)
        if overlap:
            raise ValueError(
                f"ids declared both relevant and hard-negative: {sorted(overlap)}"
            )
        if not isinstance(self.paraphrases, tuple):
            raise TypeError("paraphrases must be a tuple of vectors")
        object.__setattr__(
            self,
            "paraphrases",
            tuple(_require_vector(p, "paraphrase vector") for p in self.paraphrases),
        )
        if not isinstance(self.modality, Modality):
            raise TypeError("query modality must be a Modality")


@dataclass(frozen=True)
class RetrievalPolicy:
    k: int = 5
    min_recall_at_k: float = 0.8
    min_mrr: float = 0.5
    min_hard_negative_margin: float = 0.0
    max_hard_negative_intrusion_rate: float = 0.0
    max_under_retrieval_rate: float = 0.2
    max_over_retrieval_rate: float = 0.5
    min_paraphrase_cosine: float = 0.8
    min_paraphrase_overlap: float = 0.5
    max_mean_drift: float = 0.2
    max_recall_drop: float = 0.1
    max_modality_recall_gap: float = 0.25
    max_collapse_cosine: float = 0.95
    max_mined_displacement_rate: float = 0.2
    max_item_drift: float = 0.5
    min_cross_modal_recall: float = 0.5
    min_grounding_delta: float = 0.0
    min_signal_coverage: float = 0.5
    max_raw_under_retrieval_rate: float = 1.0
    max_raw_over_retrieval_rate: float = 1.0
    min_queries: int = 1
    collapse_max_items: int = 512

    def __post_init__(self) -> None:
        if isinstance(self.k, bool) or not isinstance(self.k, int):
            raise TypeError("policy k must be an integer")
        if self.k < 1:
            raise ValueError("policy k must be >= 1")
        for name in (
            "min_recall_at_k",
            "min_mrr",
            "max_hard_negative_intrusion_rate",
            "max_under_retrieval_rate",
            "max_over_retrieval_rate",
            "min_paraphrase_cosine",
            "min_paraphrase_overlap",
            "max_mean_drift",
            "max_recall_drop",
            "max_modality_recall_gap",
            "max_collapse_cosine",
            "max_mined_displacement_rate",
            "max_item_drift",
            "min_cross_modal_recall",
            "min_signal_coverage",
            "max_raw_under_retrieval_rate",
            "max_raw_over_retrieval_rate",
        ):
            object.__setattr__(self, name, _require_unit(getattr(self, name), name))
        margin = self.min_hard_negative_margin
        if isinstance(margin, bool) or not isinstance(margin, (int, float)):
            raise TypeError("min_hard_negative_margin must be a number")
        margin_value = _as_float(margin, "min_hard_negative_margin")
        if not math.isfinite(margin_value) or not -2.0 <= margin_value <= 2.0:
            raise ValueError("min_hard_negative_margin must be in [-2, 2]")
        object.__setattr__(self, "min_hard_negative_margin", margin_value)
        delta = self.min_grounding_delta
        if isinstance(delta, bool) or not isinstance(delta, (int, float)):
            raise TypeError("min_grounding_delta must be a number")
        delta_value = _as_float(delta, "min_grounding_delta")
        if not math.isfinite(delta_value) or not -1.0 <= delta_value <= 1.0:
            raise ValueError("min_grounding_delta must be in [-1, 1]")
        object.__setattr__(self, "min_grounding_delta", delta_value)
        for name in ("min_queries", "collapse_max_items"):
            value = getattr(self, name)
            if isinstance(value, bool) or not isinstance(value, int):
                raise TypeError(f"policy {name} must be an integer")
            if value < 1:
                raise ValueError(f"policy {name} must be >= 1")
        # Integer fields are bounded too: an unbounded k from JSON
        # (10**400) parses, then overflows float division inside the
        # evaluator and escapes the CLI exit-code contract.
        for name in ("k", "min_queries", "collapse_max_items"):
            if getattr(self, name) > 1_000_000:
                raise ValueError(f"policy {name} must be <= 1000000")
        if self.collapse_max_items < 2:
            raise ValueError(
                "policy collapse_max_items must be >= 2: a cap of 1 "
                "samples one item, zero pairs, and erases the signal"
            )


@dataclass(frozen=True)
class GroundingPair:
    """Recorded downstream grounding for one query, with and without
    the retrieved context. The delta is the hallucination-reduction
    contrast: retrieval that does not move grounding is decoration."""

    query_id: str
    grounded_with_retrieval: bool
    grounded_without_retrieval: bool

    def __post_init__(self) -> None:
        _require_text(self.query_id, "grounding query id")
        for name in ("grounded_with_retrieval", "grounded_without_retrieval"):
            if not isinstance(getattr(self, name), bool):
                raise TypeError(f"{name} must be a bool")


@dataclass(frozen=True)
class RetrievalEvalCase:
    name: str
    corpus: tuple[CorpusItem, ...]
    queries: tuple[QueryCase, ...]
    baseline_corpus: tuple[CorpusItem, ...] = ()
    grounding: tuple[GroundingPair, ...] = ()
    policy: RetrievalPolicy = field(default_factory=RetrievalPolicy)

    def __post_init__(self) -> None:
        _require_text(self.name, "case name")
        for value, item_type, what in (
            (self.corpus, CorpusItem, "corpus"),
            (self.queries, QueryCase, "queries"),
            (self.baseline_corpus, CorpusItem, "baseline_corpus"),
        ):
            if not isinstance(value, tuple) or not all(
                isinstance(v, item_type) for v in value
            ):
                raise TypeError(f"{what} must be a tuple of {item_type.__name__}")
        if not isinstance(self.grounding, tuple) or not all(
            isinstance(pair, GroundingPair) for pair in self.grounding
        ):
            raise TypeError("grounding must be a tuple of GroundingPair")
        grounding_ids = [pair.query_id for pair in self.grounding]
        if len(set(grounding_ids)) != len(grounding_ids):
            raise ValueError("grounding query ids must be unique")
        if not isinstance(self.policy, RetrievalPolicy):
            raise TypeError("policy must be a RetrievalPolicy")
        item_ids = [item.item_id for item in self.corpus]
        if len(set(item_ids)) != len(item_ids):
            raise ValueError("corpus item ids must be unique")
        query_ids = [query.query_id for query in self.queries]
        if len(set(query_ids)) != len(query_ids):
            raise ValueError("query ids must be unique")
        unknown_grounding = set(grounding_ids) - set(query_ids)
        if unknown_grounding:
            raise ValueError(
                f"grounding references unknown query ids: {sorted(unknown_grounding)}"
            )
        known = set(item_ids)
        for query in self.queries:
            unknown = (set(query.relevant_ids) | set(query.hard_negative_ids)) - known
            if unknown:
                raise ValueError(
                    f"query {query.query_id!r} references unknown corpus "
                    f"ids: {sorted(unknown)}"
                )
        if self.baseline_corpus:
            baseline_ids = [item.item_id for item in self.baseline_corpus]
            if len(set(baseline_ids)) != len(baseline_ids):
                raise ValueError("baseline corpus item ids must be unique")
            if set(baseline_ids) != known:
                raise ValueError(
                    "baseline corpus must cover exactly the corpus ids: "
                    f"missing={sorted(known - set(baseline_ids))} "
                    f"extra={sorted(set(baseline_ids) - known)}"
                )
        vectors: list[tuple[float, ...]] = [item.vector for item in self.corpus]
        vectors += [item.vector for item in self.baseline_corpus]
        for query in self.queries:
            vectors.append(query.vector)
            vectors.extend(query.paraphrases)
        dimensions = {len(vector) for vector in vectors}
        if len(dimensions) > 1:
            raise ValueError(
                f"all vectors must share one dimension, got {sorted(dimensions)}"
            )


@dataclass(frozen=True)
class QueryResult:
    query_id: str
    top_k_ids: tuple[str, ...]
    recall_at_k: float
    precision_at_k: float
    reciprocal_rank: float
    hard_negative_margin: float | None
    hard_negative_intrusions: tuple[str, ...]
    balance: Balance
    normalized_recall_at_k: float = 0.0
    normalized_precision_at_k: float = 0.0
    mined_hard_negative_ids: tuple[str, ...] = ()
    mined_displacements: tuple[str, ...] = ()

    def __post_init__(self) -> None:
        _require_text(self.query_id, "query result id")
        _require_id_tuple(self.top_k_ids, "top_k_ids")
        _require_id_tuple(self.hard_negative_intrusions, "hard_negative_intrusions")
        _require_id_tuple(self.mined_hard_negative_ids, "mined_hard_negative_ids")
        _require_id_tuple(self.mined_displacements, "mined_displacements")
        for name in (
            "recall_at_k",
            "precision_at_k",
            "reciprocal_rank",
            "normalized_recall_at_k",
            "normalized_precision_at_k",
        ):
            _require_unit(getattr(self, name), name)
        if self.hard_negative_margin is not None:
            margin = self.hard_negative_margin
            if isinstance(margin, bool) or not isinstance(margin, (int, float)):
                raise TypeError("hard_negative_margin must be a number or None")
            if not math.isfinite(_as_float(margin, "hard_negative_margin")):
                raise ValueError("hard_negative_margin must be finite")
            if not -2.0 <= _as_float(margin, "hard_negative_margin") <= 2.0:
                raise ValueError("hard_negative_margin must be in [-2, 2]")
        if not isinstance(self.balance, Balance):
            raise TypeError("balance must be a Balance")

    def to_dict(self) -> dict[str, object]:
        return {
            "query_id": self.query_id,
            "top_k_ids": list(self.top_k_ids),
            "recall_at_k": self.recall_at_k,
            "precision_at_k": self.precision_at_k,
            "reciprocal_rank": self.reciprocal_rank,
            "hard_negative_margin": self.hard_negative_margin,
            "hard_negative_intrusions": list(self.hard_negative_intrusions),
            "balance": self.balance.value,
            "normalized_recall_at_k": self.normalized_recall_at_k,
            "normalized_precision_at_k": self.normalized_precision_at_k,
            "mined_hard_negative_ids": list(self.mined_hard_negative_ids),
            "mined_displacements": list(self.mined_displacements),
        }


@dataclass(frozen=True)
class RetrievalCheck:
    kind: CheckKind
    verdict: RetrievalVerdict
    detail: str
    metrics: tuple[tuple[str, float], ...] = ()

    def __post_init__(self) -> None:
        if not isinstance(self.kind, CheckKind):
            raise TypeError("check kind must be a CheckKind")
        if not isinstance(self.verdict, RetrievalVerdict):
            raise TypeError("check verdict must be a RetrievalVerdict")
        if not isinstance(self.detail, str):
            raise TypeError("check detail must be a string")
        if not isinstance(self.metrics, tuple):
            raise TypeError("check metrics must be a tuple of (name, value) pairs")
        for entry in self.metrics:
            if (
                not isinstance(entry, tuple)
                or len(entry) != 2
                or not isinstance(entry[0], str)
                or isinstance(entry[1], bool)
                or not isinstance(entry[1], (int, float))
            ):
                raise TypeError(
                    "check metrics must be (str, number) pairs, "
                    f"got {entry!r}"
                )
        names = [name for name, _ in self.metrics]
        if len(set(names)) != len(names):
            raise ValueError(f"duplicate metric names in check: {names}")
        for name, value in self.metrics:
            if not math.isfinite(_as_float(value, name)):
                raise ValueError(f"metric {name} must be finite")

    def to_dict(self) -> dict[str, object]:
        return {
            "kind": self.kind.value,
            "verdict": self.verdict.value,
            "detail": self.detail,
            "metrics": dict(self.metrics),
        }


@dataclass(frozen=True)
class RetrievalReport:
    name: str
    verdict: RetrievalVerdict
    checks: tuple[RetrievalCheck, ...]
    queries: tuple[QueryResult, ...]
    absent_checks: tuple[CheckKind, ...]

    def __post_init__(self) -> None:
        _require_text(self.name, "report name")
        if not isinstance(self.verdict, RetrievalVerdict):
            raise TypeError("report verdict must be a RetrievalVerdict")
        if not isinstance(self.checks, tuple) or not all(
            isinstance(entry, RetrievalCheck) for entry in self.checks
        ):
            raise TypeError("checks must be a tuple of RetrievalCheck")
        if not isinstance(self.queries, tuple) or not all(
            isinstance(entry, QueryResult) for entry in self.queries
        ):
            raise TypeError("queries must be a tuple of QueryResult")
        kinds = [entry.kind for entry in self.checks]
        if len(set(kinds)) != len(kinds):
            raise ValueError(f"duplicate check kinds in report: {kinds}")
        # Completeness: a report missing check kinds is a PASS by
        # omission. Every CheckKind appears exactly once.
        missing = set(CheckKind) - set(kinds)
        if missing:
            raise ValueError(
                "report is missing check kinds: "
                f"{sorted(kind.value for kind in missing)}"
            )
        if not isinstance(self.absent_checks, tuple) or not all(
            isinstance(kind, CheckKind) for kind in self.absent_checks
        ):
            raise TypeError("absent_checks must be a tuple of CheckKind")
        expected_absent = tuple(
            entry.kind
            for entry in self.checks
            if entry.verdict is RetrievalVerdict.UNMEASURED
        )
        if self.absent_checks != expected_absent:
            raise ValueError(
                "absent_checks must equal the UNMEASURED check kinds "
                f"in check order: expected "
                f"{[kind.value for kind in expected_absent]}, got "
                f"{[kind.value for kind in self.absent_checks]}"
            )
        if any(entry.verdict is RetrievalVerdict.FAIL for entry in self.checks):
            expected = RetrievalVerdict.FAIL
        elif not self.checks or any(
            entry.verdict is RetrievalVerdict.UNMEASURED for entry in self.checks
        ):
            expected = RetrievalVerdict.UNMEASURED
        else:
            expected = RetrievalVerdict.PASS
        if self.verdict is not expected:
            raise ValueError(
                f"report verdict {self.verdict.value} disagrees with "
                f"check verdicts (expected {expected.value})"
            )
        measured = {
            entry.kind
            for entry in self.checks
            if entry.verdict is not RetrievalVerdict.UNMEASURED
        }
        overlap = measured & set(self.absent_checks)
        if overlap:
            raise ValueError(
                f"absent_checks overlap measured checks: {sorted(k.value for k in overlap)}"
            )

    def check(self, kind: CheckKind) -> RetrievalCheck | None:
        for entry in self.checks:
            if entry.kind is kind:
                return entry
        return None

    def summary(self) -> str:
        lines = [f"retrieval eval {self.name!r}: {self.verdict.value}"]
        for entry in self.checks:
            metrics = " ".join(f"{name}={value:.4f}" for name, value in entry.metrics)
            lines.append(
                f"  {entry.kind.value}: {entry.verdict.value} {metrics} "
                f"({entry.detail})".rstrip()
            )
        if self.absent_checks:
            lines.append(
                "  absent: " + ", ".join(kind.value for kind in self.absent_checks)
            )
        return "\n".join(lines)

    def to_dict(self) -> dict[str, object]:
        return {
            "name": self.name,
            "verdict": self.verdict.value,
            "checks": [entry.to_dict() for entry in self.checks],
            "queries": [query.to_dict() for query in self.queries],
            "absent_checks": [kind.value for kind in self.absent_checks],
        }


def cosine(a: tuple[float, ...], b: tuple[float, ...]) -> float:
    """Cosine similarity. Public boundary: both vectors are validated
    here (non-empty, finite numeric components, non-zero), so a NaN
    component can never clamp into a perfect similarity."""
    a = _require_vector(a, "cosine vector")
    b = _require_vector(b, "cosine vector")
    if len(a) != len(b):
        raise ValueError(f"dimension mismatch: {len(a)} vs {len(b)}")
    scale_a = max(abs(x) for x in a)
    scale_b = max(abs(y) for y in b)
    if scale_a == 0.0 or scale_b == 0.0:
        raise ValueError("cosine is undefined for the zero vector")
    a = tuple(x / scale_a for x in a)
    b = tuple(y / scale_b for y in b)
    dot = sum(x * y for x, y in zip(a, b, strict=True))
    norm_a = math.sqrt(sum(x * x for x in a))
    norm_b = math.sqrt(sum(y * y for y in b))
    if norm_a == 0.0 or norm_b == 0.0:
        raise ValueError("cosine is undefined for the zero vector")
    return max(-1.0, min(1.0, dot / (norm_a * norm_b)))


def rank_items(
    query_vector: tuple[float, ...], corpus: tuple[CorpusItem, ...]
) -> tuple[str, ...]:
    """Full ranking: cosine descending, item id ascending on ties.

    The declared tie-break means corpus input order can never change
    a score; equal-similarity items rank by id, deterministically.
    """
    query_vector = _require_vector(query_vector, "query vector")
    scored = [(cosine(query_vector, item.vector), item.item_id) for item in corpus]
    scored.sort(key=lambda pair: (-pair[0], pair[1]))
    return tuple(item_id for _, item_id in scored)


def _mean(values: list[float]) -> float:
    return sum(values) / len(values) if values else 0.0


def _query_results(case: RetrievalEvalCase) -> tuple[QueryResult, ...]:
    policy = case.policy
    by_id = {item.item_id: item for item in case.corpus}
    results: list[QueryResult] = []
    for query in case.queries:
        ranking = rank_items(query.vector, case.corpus)
        top_k = ranking[: policy.k]
        relevant = set(query.relevant_ids)
        hits = [item_id for item_id in top_k if item_id in relevant]
        recall = len(hits) / len(relevant)
        precision = len(hits) / len(top_k) if top_k else 0.0
        # Attainability: with |relevant| != K, raw recall/precision
        # have ceilings below 1 that say nothing about embedding
        # quality. Normalized scores divide by the achievable ceiling.
        achievable_recall = min(1.0, policy.k / len(relevant))
        # Denominator is the actual top-K length: when K exceeds the
        # corpus, precision is computed over fewer than K slots, and
        # normalizing by K would push normalized precision above 1.
        achievable_precision = (
            min(1.0, len(relevant) / len(top_k)) if top_k else 0.0
        )
        normalized_recall = recall / achievable_recall
        normalized_precision = (
            precision / achievable_precision if achievable_precision else 0.0
        )
        reciprocal = 0.0
        for position, item_id in enumerate(ranking, start=1):
            if item_id in relevant:
                reciprocal = 1.0 / position
                break
        margin: float | None = None
        if query.hard_negative_ids:
            margin = min(
                cosine(query.vector, by_id[item_id].vector)
                for item_id in query.relevant_ids
            ) - max(
                cosine(query.vector, by_id[item_id].vector)
                for item_id in query.hard_negative_ids
            )
        intrusions = tuple(
            item_id for item_id in top_k if item_id in set(query.hard_negative_ids)
        )
        under = 1.0 - normalized_recall > policy.max_under_retrieval_rate
        over = 1.0 - normalized_precision > policy.max_over_retrieval_rate
        # Mined hard negatives: the nearest non-relevant items,
        # whether or not anyone declared them. A mined negative
        # displaces when it sits in the top K while a relevant item
        # is left outside.
        mined = tuple(
            item_id for item_id in ranking if item_id not in relevant
        )[: policy.k]
        relevant_outside = relevant - set(top_k)
        displacements = (
            tuple(item_id for item_id in top_k if item_id in set(mined))
            if relevant_outside
            else ()
        )
        if under and over:
            balance = Balance.BOTH
        elif under:
            balance = Balance.UNDER
        elif over:
            balance = Balance.OVER
        else:
            balance = Balance.BALANCED
        results.append(
            QueryResult(
                query_id=query.query_id,
                top_k_ids=top_k,
                recall_at_k=recall,
                precision_at_k=precision,
                reciprocal_rank=reciprocal,
                hard_negative_margin=margin,
                hard_negative_intrusions=intrusions,
                balance=balance,
                normalized_recall_at_k=normalized_recall,
                normalized_precision_at_k=normalized_precision,
                mined_hard_negative_ids=mined,
                mined_displacements=displacements,
            )
        )
    return tuple(results)


def evaluate_retrieval(
    case: RetrievalEvalCase, *, require_all: bool = False
) -> RetrievalReport:
    """Run every measurable check; absent signals are named, not passed."""
    if not isinstance(case, RetrievalEvalCase):
        raise TypeError("case must be a RetrievalEvalCase")
    policy = case.policy
    checks: list[RetrievalCheck] = []

    # require_all is accepted for compatibility; absent signals are
    # UNMEASURED unconditionally, so no call path can PASS on a
    # signal that was never recorded.
    _ = require_all

    def record_absent(kind: CheckKind, detail: str) -> None:
        checks.append(RetrievalCheck(kind, RetrievalVerdict.UNMEASURED, detail))

    def coverage(covered: int) -> float:
        return covered / len(case.queries) if case.queries else 0.0

    def coverage_verdict(measured_ok: bool, covered: int) -> RetrievalVerdict:
        # A measured failure stays FAIL; a measured pass on partial
        # coverage is UNMEASURED, never a cherry-picked PASS.
        if not measured_ok:
            return RetrievalVerdict.FAIL
        if coverage(covered) < policy.min_signal_coverage:
            return RetrievalVerdict.UNMEASURED
        return RetrievalVerdict.PASS

    results = _query_results(case) if case.corpus and case.queries else ()
    by_id = {item.item_id: item for item in case.corpus}

    if not results or len(results) < policy.min_queries:
        checks.append(
            RetrievalCheck(
                CheckKind.RANKING,
                RetrievalVerdict.UNMEASURED,
                f"{len(results)} queries recorded, policy requires "
                f"at least {policy.min_queries}; means over fewer "
                "queries are not a gate",
            )
        )
        checks.append(
            RetrievalCheck(
                CheckKind.RETRIEVAL_BALANCE,
                RetrievalVerdict.UNMEASURED,
                "balance needs the same minimum query sample as ranking",
            )
        )
    else:
        mean_recall = _mean([r.recall_at_k for r in results])
        mean_normalized = _mean([r.normalized_recall_at_k for r in results])
        worst_result = min(results, key=lambda r: r.normalized_recall_at_k)
        worst_normalized = worst_result.normalized_recall_at_k
        mean_precision = _mean([r.precision_at_k for r in results])
        mean_rr = _mean([r.reciprocal_rank for r in results])
        ok = mean_normalized >= policy.min_recall_at_k and mean_rr >= policy.min_mrr
        checks.append(
            RetrievalCheck(
                CheckKind.RANKING,
                RetrievalVerdict.PASS if ok else RetrievalVerdict.FAIL,
                f"floors normalized_recall@{policy.k}>={policy.min_recall_at_k} "
                f"(raw recall divided by its achievable ceiling when "
                f"|relevant| != K) mrr>={policy.min_mrr} over "
                f"{len(results)} queries; worst query "
                f"{worst_result.query_id!r}",
                (
                    ("recall_at_k", mean_recall),
                    ("normalized_recall_at_k", mean_normalized),
                    ("worst_query_normalized_recall_at_k", worst_normalized),
                    ("precision_at_k", mean_precision),
                    ("mrr", mean_rr),
                ),
            )
        )
        under_rate = _mean([1.0 - r.normalized_recall_at_k for r in results])
        over_rate = _mean(
            [1.0 - r.normalized_precision_at_k for r in results]
        )
        # Raw rates judge the retrieved set itself (context starved
        # or flooded at the chosen K); normalized rates judge ranking
        # quality given |relevant| vs K. Both print; raw ceilings are
        # opt-in policy (default 1.0) because a raw gate is a K-choice
        # gate, not an embedding-quality gate.
        raw_under_rate = _mean([1.0 - r.recall_at_k for r in results])
        raw_over_rate = _mean([1.0 - r.precision_at_k for r in results])
        balance_ok = (
            under_rate <= policy.max_under_retrieval_rate
            and over_rate <= policy.max_over_retrieval_rate
            and raw_under_rate <= policy.max_raw_under_retrieval_rate
            and raw_over_rate <= policy.max_raw_over_retrieval_rate
        )
        counts = {balance: 0 for balance in Balance}
        for result in results:
            counts[result.balance] += 1
        checks.append(
            RetrievalCheck(
                CheckKind.RETRIEVAL_BALANCE,
                RetrievalVerdict.PASS if balance_ok else RetrievalVerdict.FAIL,
                "per-query balance "
                + " ".join(f"{b.value}={counts[b]}" for b in Balance)
                + f"; normalized ceilings under<={policy.max_under_retrieval_rate} "
                f"over<={policy.max_over_retrieval_rate}; raw rates are "
                "against the actual retrieved set at this K "
                f"(raw ceilings under<={policy.max_raw_under_retrieval_rate} "
                f"over<={policy.max_raw_over_retrieval_rate})",
                (
                    ("under_retrieval_rate", under_rate),
                    ("over_retrieval_rate", over_rate),
                    ("raw_under_retrieval_rate", raw_under_rate),
                    ("raw_over_retrieval_rate", raw_over_rate),
                ),
            )
        )

    hard_queries = [q for q in case.queries if q.hard_negative_ids]
    mined_results = [r for r in results if r.mined_hard_negative_ids]
    if not case.corpus or (not hard_queries and not mined_results):
        record_absent(
            CheckKind.HARD_NEGATIVE,
            "no declared hard negative and no non-relevant item to mine",
        )
    else:
        displacing = sum(1 for r in mined_results if r.mined_displacements)
        displacement_rate = (
            displacing / len(mined_results) if mined_results else 0.0
        )
        mined_ok = displacement_rate <= policy.max_mined_displacement_rate
        if not hard_queries:
            # Mined displacement is measured, declared separation is
            # not: no fabricated zero margin/intrusion metrics, and a
            # mined failure still FAILs instead of hiding as absent.
            checks.append(
                RetrievalCheck(
                    CheckKind.HARD_NEGATIVE,
                    RetrievalVerdict.FAIL if not mined_ok else RetrievalVerdict.UNMEASURED,
                    "no declared hard negative on any query, so declared "
                    "margin, triplet violation, and intrusion are "
                    "unmeasured (not zero); mined nearest-non-relevant "
                    f"displacement ceiling <={policy.max_mined_displacement_rate} "
                    f"over {len(mined_results)} queries",
                    (
                        ("mined_displacement_rate", displacement_rate),
                        ("hard_negative_coverage", 0.0),
                    ),
                )
            )
        else:
            margins = [
                r.hard_negative_margin
                for r in results
                if r.hard_negative_margin is not None
            ]
            violations = 0
            pairs = 0
            for query in hard_queries:
                for relevant_id in query.relevant_ids:
                    for negative_id in query.hard_negative_ids:
                        pairs += 1
                        if cosine(
                            query.vector, by_id[relevant_id].vector
                        ) <= cosine(query.vector, by_id[negative_id].vector):
                            violations += 1
            intruding_ids = [r.query_id for r in results if r.hard_negative_intrusions]
            intrusion_rate = len(intruding_ids) / len(hard_queries)
            min_margin = min(margins)
            declared_ok = (
                min_margin > policy.min_hard_negative_margin
                and intrusion_rate <= policy.max_hard_negative_intrusion_rate
            )
            checks.append(
                RetrievalCheck(
                    CheckKind.HARD_NEGATIVE,
                    coverage_verdict(declared_ok and mined_ok, len(hard_queries)),
                    f"declared margin floor >{policy.min_hard_negative_margin}, "
                    f"intrusion ceiling <={policy.max_hard_negative_intrusion_rate} "
                    f"over {len(hard_queries)} declared queries "
                    f"(coverage {coverage(len(hard_queries)):.2f}, floor "
                    f"{policy.min_signal_coverage}); intruding queries: "
                    f"{intruding_ids or 'none'}; mined "
                    f"nearest-non-relevant displacement ceiling "
                    f"<={policy.max_mined_displacement_rate} over "
                    f"{len(mined_results)} queries",
                    (
                        ("hard_negative_margin", min_margin),
                        ("triplet_violation_rate", violations / pairs if pairs else 0.0),
                        ("hard_negative_intrusion_rate", intrusion_rate),
                        ("mined_displacement_rate", displacement_rate),
                        ("hard_negative_coverage", coverage(len(hard_queries))),
                    ),
                )
            )

    paraphrase_queries = [q for q in case.queries if q.paraphrases]
    if not paraphrase_queries or not case.corpus:
        record_absent(
            CheckKind.PARAPHRASE_STABILITY, "no query declares a paraphrase"
        )
    else:
        cosines: list[float] = []
        overlaps: list[float] = []
        worst_query = ""
        worst_cosine = math.inf
        for query in paraphrase_queries:
            base_top = set(rank_items(query.vector, case.corpus)[: policy.k])
            for paraphrase in query.paraphrases:
                value = cosine(query.vector, paraphrase)
                cosines.append(value)
                if value < worst_cosine:
                    worst_cosine = value
                    worst_query = query.query_id
                para_top = set(rank_items(paraphrase, case.corpus)[: policy.k])
                union = base_top | para_top
                overlaps.append(len(base_top & para_top) / len(union) if union else 1.0)
        mean_cosine = _mean(cosines)
        mean_overlap = _mean(overlaps)
        ok = (
            mean_cosine >= policy.min_paraphrase_cosine
            and mean_overlap >= policy.min_paraphrase_overlap
        )
        checks.append(
            RetrievalCheck(
                CheckKind.PARAPHRASE_STABILITY,
                coverage_verdict(ok, len(paraphrase_queries)),
                f"floors cosine>={policy.min_paraphrase_cosine} "
                f"top-K Jaccard>={policy.min_paraphrase_overlap} over "
                f"{len(cosines)} paraphrases on {len(paraphrase_queries)} "
                f"queries (coverage {coverage(len(paraphrase_queries)):.2f}, "
                f"floor {policy.min_signal_coverage}); worst query "
                f"{worst_query!r} cosine {worst_cosine:.4f}",
                (
                    ("paraphrase_cosine", mean_cosine),
                    ("paraphrase_jaccard_at_k", mean_overlap),
                    ("paraphrase_coverage", coverage(len(paraphrase_queries))),
                ),
            )
        )

    if not case.baseline_corpus or not case.queries:
        record_absent(CheckKind.DRIFT, "no baseline snapshot recorded")
    else:
        baseline_by_id = {item.item_id: item for item in case.baseline_corpus}
        displacement_by_id = {
            item.item_id: 1.0
            - cosine(baseline_by_id[item.item_id].vector, item.vector)
            for item in case.corpus
        }
        displacements = list(displacement_by_id.values())
        mean_drift = _mean(displacements)
        max_drift = max(displacements) if displacements else 0.0
        worst_item = (
            max(displacement_by_id, key=lambda item_id: displacement_by_id[item_id])
            if displacement_by_id
            else "none"
        )
        baseline_case = RetrievalEvalCase(
            name=case.name,
            corpus=case.baseline_corpus,
            queries=case.queries,
            policy=policy,
        )
        baseline_recall = _mean(
            [r.recall_at_k for r in _query_results(baseline_case)]
        )
        current_recall = _mean([r.recall_at_k for r in results])
        recall_drop = baseline_recall - current_recall
        ok = (
            mean_drift <= policy.max_mean_drift
            and max_drift <= policy.max_item_drift
            and recall_drop <= policy.max_recall_drop
        )
        checks.append(
            RetrievalCheck(
                CheckKind.DRIFT,
                RetrievalVerdict.PASS if ok else RetrievalVerdict.FAIL,
                f"ceilings mean_drift<={policy.max_mean_drift} "
                f"max_item_drift<={policy.max_item_drift} "
                f"recall_drop<={policy.max_recall_drop}; worst item "
                f"{worst_item!r}; snapshots must "
                "share one aligned embedding space, displacement "
                "across different spaces is meaningless",
                (
                    ("embedding_drift", mean_drift),
                    ("max_item_drift", max_drift),
                    ("recall_drop", recall_drop),
                ),
            )
        )

    relevant_modalities = {
        by_id[item_id].modality
        for query in case.queries
        for item_id in query.relevant_ids
        if item_id in by_id
    }
    # Attainability: when K < |relevant| for a query, some relevant
    # modality must miss the top K even under a perfect ranking, so
    # that query cannot judge modality balance. Only queries where
    # full relevant retrieval is arithmetically possible are gated;
    # the rest count against coverage, never as a false FAIL.
    eligible_queries = [
        query for query in case.queries if len(query.relevant_ids) <= policy.k
    ]
    eligible_modalities = {
        by_id[item_id].modality
        for query in eligible_queries
        for item_id in query.relevant_ids
        if item_id in by_id
    }
    if len(relevant_modalities) < 2 or not results:
        record_absent(
            CheckKind.MODALITY,
            "relevant items span fewer than two modalities",
        )
    elif len(eligible_modalities) < 2:
        checks.append(
            RetrievalCheck(
                CheckKind.MODALITY,
                RetrievalVerdict.UNMEASURED,
                "no query with K >= |relevant| spans two relevant "
                "modalities, so modality balance is not attainable to "
                f"judge at K={policy.k} (eligible coverage "
                f"{coverage(len(eligible_queries)):.2f})",
                (("modality_coverage", coverage(len(eligible_queries))),),
            )
        )
    else:
        totals: dict[Modality, int] = {}
        retrieved: dict[Modality, int] = {}
        cross_total = 0
        cross_retrieved = 0
        result_by_query = {r.query_id: r for r in results}
        for query in eligible_queries:
            top = set(result_by_query[query.query_id].top_k_ids)
            for item_id in query.relevant_ids:
                modality = by_id[item_id].modality
                totals[modality] = totals.get(modality, 0) + 1
                if item_id in top:
                    retrieved[modality] = retrieved.get(modality, 0) + 1
                if modality is not query.modality:
                    cross_total += 1
                    if item_id in top:
                        cross_retrieved += 1
        per_modality = {
            modality: retrieved.get(modality, 0) / total
            for modality, total in totals.items()
        }
        gap = max(per_modality.values()) - min(per_modality.values())
        detail = " ".join(
            f"{modality.value}_recall={value:.4f} (n={totals[modality]})"
            for modality, value in sorted(
                per_modality.items(), key=lambda kv: kv[0].value
            )
        )
        unattainable_only = relevant_modalities - eligible_modalities
        if unattainable_only:
            detail += (
                "; modalities only in unattainable queries, not judged: "
                + ", ".join(sorted(m.value for m in unattainable_only))
            )
        detail += (
            f"; over {len(eligible_queries)} attainable queries "
            f"(K >= |relevant|, coverage "
            f"{coverage(len(eligible_queries)):.2f}, floor "
            f"{policy.min_signal_coverage})"
        )
        if cross_total == 0:
            # A measured failing gap stays FAIL; only the cross-modal
            # sub-signal is unmeasured.
            gap_ok = gap <= policy.max_modality_recall_gap
            checks.append(
                RetrievalCheck(
                    CheckKind.MODALITY,
                    RetrievalVerdict.UNMEASURED if gap_ok else RetrievalVerdict.FAIL,
                    f"{detail}; gap ceiling "
                    f"<={policy.max_modality_recall_gap}; no query has a "
                    "cross-modal relevant item, so cross-modal recall "
                    "is unmeasured, not perfect",
                    (
                        ("modality_recall_gap", gap),
                        ("modality_coverage", coverage(len(eligible_queries))),
                    ),
                )
            )
        else:
            cross_recall = cross_retrieved / cross_total
            ok = (
                gap <= policy.max_modality_recall_gap
                and cross_recall >= policy.min_cross_modal_recall
            )
            checks.append(
                RetrievalCheck(
                    CheckKind.MODALITY,
                    coverage_verdict(ok, len(eligible_queries)),
                    f"{detail}; gap ceiling "
                    f"<={policy.max_modality_recall_gap}, cross-modal "
                    f"recall floor >={policy.min_cross_modal_recall}",
                    (
                        ("modality_recall_gap", gap),
                        ("cross_modal_recall_at_k", cross_recall),
                        ("modality_coverage", coverage(len(eligible_queries))),
                    ),
                )
            )

    if len(case.corpus) < 2:
        record_absent(CheckKind.COLLAPSE, "corpus has fewer than two items")
    else:
        ordered = sorted(case.corpus, key=lambda item: item.item_id)
        sampled = ordered
        if len(ordered) > policy.collapse_max_items:
            stride = math.ceil(len(ordered) / policy.collapse_max_items)
            sampled = ordered[::stride]
        pairwise = [
            cosine(a.vector, b.vector)
            for a, b in itertools.combinations(sampled, 2)
        ]
        mean_pairwise = _mean(pairwise)
        # Mean absolute pairwise catches bimodal collapse (two opposed
        # clusters cancel in the signed mean and centroid while the
        # corpus still occupies one line).
        mean_abs_pairwise = _mean([abs(value) for value in pairwise])
        per_modality_pairwise: dict[Modality, float] = {}
        per_modality_abs_pairwise: dict[Modality, float] = {}
        for modality in Modality:
            group = [item for item in sampled if item.modality is modality]
            if len(group) >= 2:
                values = [
                    cosine(a.vector, b.vector)
                    for a, b in itertools.combinations(group, 2)
                ]
                per_modality_pairwise[modality] = _mean(values)
                # Absolute per modality too: a modality split between
                # opposed clusters cancels in its signed mean while
                # occupying one line.
                per_modality_abs_pairwise[modality] = _mean(
                    [abs(value) for value in values]
                )
        worst_modality_pairwise = (
            max(per_modality_pairwise.values()) if per_modality_pairwise else None
        )
        worst_modality_abs_pairwise = (
            max(per_modality_abs_pairwise.values())
            if per_modality_abs_pairwise
            else None
        )
        dimension = len(sampled[0].vector)
        centroid = [0.0] * dimension
        for item in sampled:
            norm = math.sqrt(sum(c * c for c in item.vector))
            for index, component in enumerate(item.vector):
                centroid[index] += component / norm
        centroid_norm = math.sqrt(sum(c * c for c in centroid)) / len(sampled)
        ok = (
            mean_pairwise <= policy.max_collapse_cosine
            and mean_abs_pairwise <= policy.max_collapse_cosine
            and (
                worst_modality_pairwise is None
                or worst_modality_pairwise <= policy.max_collapse_cosine
            )
            and (
                worst_modality_abs_pairwise is None
                or worst_modality_abs_pairwise <= policy.max_collapse_cosine
            )
        )
        collapse_metrics: list[tuple[str, float]] = [
            ("mean_pairwise_cosine", mean_pairwise),
            ("mean_abs_pairwise_cosine", mean_abs_pairwise),
        ]
        if worst_modality_pairwise is not None:
            collapse_metrics.append(
                ("worst_modality_pairwise_cosine", worst_modality_pairwise)
            )
        if worst_modality_abs_pairwise is not None:
            collapse_metrics.append(
                (
                    "worst_modality_abs_pairwise_cosine",
                    worst_modality_abs_pairwise,
                )
            )
        collapse_metrics.append(("centroid_norm", centroid_norm))
        checks.append(
            RetrievalCheck(
                CheckKind.COLLAPSE,
                RetrievalVerdict.PASS if ok else RetrievalVerdict.FAIL,
                f"mean pairwise cosine ceiling <={policy.max_collapse_cosine} "
                f"over {len(pairwise)} pairs from {len(sampled)} of "
                f"{len(case.corpus)} items (deterministic id-stride "
                "sample above the cap); mean absolute pairwise gated "
                "at the same ceiling so opposed clusters cannot cancel "
                "into a pass; per-modality worst gated at the same "
                "ceiling when a modality has two sampled items "
                "(omitted, not zero, otherwise); centroid norm is the anisotropy "
                "reading (1.0 = all vectors identical)",
                tuple(collapse_metrics),
            )
        )

    if not case.grounding:
        record_absent(
            CheckKind.GROUNDING,
            "no paired with/without-retrieval grounding recorded",
        )
    else:
        with_rate = _mean(
            [1.0 if pair.grounded_with_retrieval else 0.0 for pair in case.grounding]
        )
        without_rate = _mean(
            [
                1.0 if pair.grounded_without_retrieval else 0.0
                for pair in case.grounding
            ]
        )
        gains = sum(
            1
            for pair in case.grounding
            if pair.grounded_with_retrieval and not pair.grounded_without_retrieval
        )
        regressions = sum(
            1
            for pair in case.grounding
            if pair.grounded_without_retrieval and not pair.grounded_with_retrieval
        )
        delta = with_rate - without_rate
        regression_ids = [
            pair.query_id
            for pair in case.grounding
            if pair.grounded_without_retrieval
            and not pair.grounded_with_retrieval
        ]
        checks.append(
            RetrievalCheck(
                CheckKind.GROUNDING,
                coverage_verdict(
                    delta > policy.min_grounding_delta, len(case.grounding)
                ),
                f"grounding delta must exceed {policy.min_grounding_delta} "
                f"over {len(case.grounding)} paired queries (coverage "
                f"{coverage(len(case.grounding)):.2f}, floor "
                f"{policy.min_signal_coverage}); paired booleans assert "
                "attribution by pairing, they do not prove the "
                "retrieved context caused the answer; regression "
                f"queries: {regression_ids or 'none'}",
                (
                    ("grounding_delta", delta),
                    ("grounding_gains", float(gains)),
                    ("grounding_regressions", float(regressions)),
                    ("grounding_coverage", coverage(len(case.grounding))),
                ),
            )
        )

    if any(entry.verdict is RetrievalVerdict.FAIL for entry in checks):
        verdict = RetrievalVerdict.FAIL
    elif not checks or any(
        entry.verdict is RetrievalVerdict.UNMEASURED for entry in checks
    ):
        verdict = RetrievalVerdict.UNMEASURED
    else:
        verdict = RetrievalVerdict.PASS
    # absent_checks is canonical: every UNMEASURED check kind, in
    # check order, whichever branch produced it. Consumers never
    # need to know which branch recorded the absence.
    return RetrievalReport(
        name=case.name,
        verdict=verdict,
        checks=tuple(checks),
        queries=results,
        absent_checks=tuple(
            entry.kind
            for entry in checks
            if entry.verdict is RetrievalVerdict.UNMEASURED
        ),
    )


def _as_dict(value: object, what: str) -> dict[str, object]:
    if not isinstance(value, dict) or not all(isinstance(k, str) for k in value):
        raise TypeError(f"{what} must be a JSON object")
    return value


def _as_list(value: object, what: str) -> list[object]:
    if not isinstance(value, list):
        raise TypeError(f"{what} must be a JSON array")
    return value


def _reject_unknown(data: dict[str, object], allowed: set[str], what: str) -> None:
    unknown = set(data) - allowed
    if unknown:
        raise ValueError(f"{what} has unknown keys: {sorted(unknown)}")


def _vector_from_json(value: object, what: str) -> tuple[float, ...]:
    items = _as_list(value, what)
    numbers: list[float] = []
    for component in items:
        if isinstance(component, bool) or not isinstance(component, (int, float)):
            raise TypeError(f"{what} components must be numbers")
        numbers.append(_as_float(component, what))
    return _require_vector(tuple(numbers), what)


def _ids_from_json(value: object, what: str) -> tuple[str, ...]:
    items = _as_list(value, what)
    ids: list[str] = []
    for item in items:
        ids.append(_require_text(item, what))
    return _require_id_tuple(tuple(ids), what)


def _modality_from_json(value: object, what: str) -> Modality:
    text = _require_text(value, what)
    try:
        return Modality(text)
    except ValueError:
        raise ValueError(
            f"{what} must be one of {[m.value for m in Modality]}, got {text!r}"
        ) from None


def _item_from_json(value: object, what: str) -> CorpusItem:
    data = _as_dict(value, what)
    _reject_unknown(data, {"id", "vector", "modality"}, what)
    if "id" not in data or "vector" not in data:
        raise ValueError(f"{what} needs id and vector")
    return CorpusItem(
        item_id=_require_text(data["id"], f"{what} id"),
        vector=_vector_from_json(data["vector"], f"{what} vector"),
        modality=_modality_from_json(data.get("modality", "text"), f"{what} modality"),
    )


def _query_from_json(value: object, what: str) -> QueryCase:
    data = _as_dict(value, what)
    _reject_unknown(
        data,
        {"id", "vector", "relevant_ids", "hard_negative_ids", "paraphrases", "modality"},
        what,
    )
    for key in ("id", "vector", "relevant_ids"):
        if key not in data:
            raise ValueError(f"{what} needs {key}")
    paraphrases = tuple(
        _vector_from_json(p, f"{what} paraphrase")
        for p in _as_list(data.get("paraphrases", []), f"{what} paraphrases")
    )
    return QueryCase(
        query_id=_require_text(data["id"], f"{what} id"),
        vector=_vector_from_json(data["vector"], f"{what} vector"),
        relevant_ids=_ids_from_json(data["relevant_ids"], f"{what} relevant_ids"),
        hard_negative_ids=_ids_from_json(
            data.get("hard_negative_ids", []), f"{what} hard_negative_ids"
        ),
        paraphrases=paraphrases,
        modality=_modality_from_json(data.get("modality", "text"), f"{what} modality"),
    )


_POLICY_KEYS = {
    "k",
    "min_recall_at_k",
    "min_mrr",
    "min_hard_negative_margin",
    "max_hard_negative_intrusion_rate",
    "max_under_retrieval_rate",
    "max_over_retrieval_rate",
    "min_paraphrase_cosine",
    "min_paraphrase_overlap",
    "max_mean_drift",
    "max_recall_drop",
    "max_modality_recall_gap",
    "max_collapse_cosine",
    "min_queries",
    "collapse_max_items",
    "max_mined_displacement_rate",
    "max_item_drift",
    "min_cross_modal_recall",
    "min_grounding_delta",
    "min_signal_coverage",
    "max_raw_under_retrieval_rate",
    "max_raw_over_retrieval_rate",
}


def _policy_from_json(value: object) -> RetrievalPolicy:
    if value is None:
        return RetrievalPolicy()
    data = _as_dict(value, "policy")
    _reject_unknown(data, _POLICY_KEYS, "policy")
    defaults = RetrievalPolicy()

    def number(key: str, fallback: float) -> float:
        raw = data.get(key, fallback)
        if isinstance(raw, bool) or not isinstance(raw, (int, float)):
            raise TypeError(f"policy {key} must be a number")
        return _as_float(raw, f"policy {key}")

    def integer(key: str, fallback: int) -> int:
        raw = data.get(key, fallback)
        if isinstance(raw, bool) or not isinstance(raw, int):
            raise TypeError(f"policy {key} must be an integer")
        return raw

    return RetrievalPolicy(
        k=integer("k", defaults.k),
        min_recall_at_k=number("min_recall_at_k", defaults.min_recall_at_k),
        min_mrr=number("min_mrr", defaults.min_mrr),
        min_hard_negative_margin=number(
            "min_hard_negative_margin", defaults.min_hard_negative_margin
        ),
        max_hard_negative_intrusion_rate=number(
            "max_hard_negative_intrusion_rate",
            defaults.max_hard_negative_intrusion_rate,
        ),
        max_under_retrieval_rate=number(
            "max_under_retrieval_rate", defaults.max_under_retrieval_rate
        ),
        max_over_retrieval_rate=number(
            "max_over_retrieval_rate", defaults.max_over_retrieval_rate
        ),
        min_paraphrase_cosine=number(
            "min_paraphrase_cosine", defaults.min_paraphrase_cosine
        ),
        min_paraphrase_overlap=number(
            "min_paraphrase_overlap", defaults.min_paraphrase_overlap
        ),
        max_mean_drift=number("max_mean_drift", defaults.max_mean_drift),
        max_recall_drop=number("max_recall_drop", defaults.max_recall_drop),
        max_modality_recall_gap=number(
            "max_modality_recall_gap", defaults.max_modality_recall_gap
        ),
        max_collapse_cosine=number(
            "max_collapse_cosine", defaults.max_collapse_cosine
        ),
        max_mined_displacement_rate=number(
            "max_mined_displacement_rate", defaults.max_mined_displacement_rate
        ),
        max_item_drift=number("max_item_drift", defaults.max_item_drift),
        min_cross_modal_recall=number(
            "min_cross_modal_recall", defaults.min_cross_modal_recall
        ),
        min_grounding_delta=number(
            "min_grounding_delta", defaults.min_grounding_delta
        ),
        min_signal_coverage=number(
            "min_signal_coverage", defaults.min_signal_coverage
        ),
        max_raw_under_retrieval_rate=number(
            "max_raw_under_retrieval_rate",
            defaults.max_raw_under_retrieval_rate,
        ),
        max_raw_over_retrieval_rate=number(
            "max_raw_over_retrieval_rate",
            defaults.max_raw_over_retrieval_rate,
        ),
        min_queries=integer("min_queries", defaults.min_queries),
        collapse_max_items=integer(
            "collapse_max_items", defaults.collapse_max_items
        ),
    )


def _grounding_from_json(value: object, what: str) -> GroundingPair:
    data = _as_dict(value, what)
    _reject_unknown(
        data,
        {"query_id", "grounded_with_retrieval", "grounded_without_retrieval"},
        what,
    )
    for key in ("query_id", "grounded_with_retrieval", "grounded_without_retrieval"):
        if key not in data:
            raise ValueError(f"{what} needs {key}")
    with_retrieval = data["grounded_with_retrieval"]
    without_retrieval = data["grounded_without_retrieval"]
    if not isinstance(with_retrieval, bool) or not isinstance(without_retrieval, bool):
        raise TypeError(f"{what} grounded flags must be booleans")
    return GroundingPair(
        query_id=_require_text(data["query_id"], f"{what} query_id"),
        grounded_with_retrieval=with_retrieval,
        grounded_without_retrieval=without_retrieval,
    )


def retrieval_case_from_json(text: str) -> RetrievalEvalCase:
    """Parse a recorded retrieval case; unknown keys are refused."""
    if not isinstance(text, str):
        raise TypeError("case JSON must be a string")
    try:
        raw: object = json.loads(text)
    except json.JSONDecodeError as error:
        raise ValueError(f"invalid JSON: {error}") from error
    except RecursionError:
        raise ValueError("invalid JSON: nesting too deep") from None
    data = _as_dict(raw, "retrieval case")
    _reject_unknown(
        data,
        {"name", "corpus", "queries", "baseline_corpus", "grounding", "policy"},
        "retrieval case",
    )
    for key in ("name", "corpus", "queries"):
        if key not in data:
            raise ValueError(f"retrieval case needs {key}")
    return RetrievalEvalCase(
        name=_require_text(data["name"], "case name"),
        corpus=tuple(
            _item_from_json(item, "corpus item")
            for item in _as_list(data["corpus"], "corpus")
        ),
        queries=tuple(
            _query_from_json(query, "query")
            for query in _as_list(data["queries"], "queries")
        ),
        baseline_corpus=tuple(
            _item_from_json(item, "baseline item")
            for item in _as_list(data.get("baseline_corpus", []), "baseline_corpus")
        ),
        grounding=tuple(
            _grounding_from_json(pair, "grounding pair")
            for pair in _as_list(data.get("grounding", []), "grounding")
        ),
        policy=_policy_from_json(data.get("policy")),
    )
