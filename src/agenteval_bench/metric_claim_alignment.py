"""Metric-claim alignment gate: the metric must answer the claim (arena#88).

Retrieval metrics are not interchangeable. MRR sees only the first
relevant item, recall@k and precision@k say nothing about ranking
quality, and mAP is defined for binary relevance while graded
relevance needs nDCG. Reporting the wrong metric silently changes
what is being claimed, and nobody notices because the number still
goes up.

This gate refuses a scorecard whose metrics do not answer its stated
task claim. It does not trust the declarations: every reported value
is recomputed from the per-query ranked relevance grades, the
binary/graded kind is derived from those grades, and multi-relevant
is derived from the relevant counts. A scorecard that declares
"binary" while carrying graded scores, or quotes a value the grades
do not produce, fails by name.

Rules (each failure is a typed finding, never a bare boolean):

- Every metric declares the claim it answers, and that claim must be
  the claim the metric can answer: MRR -> first-relevant,
  mAP/nDCG -> ranking, recall/precision -> coverage.
- MRR as the only metric on a multi-relevant task fails. MRR stays
  legal for known-item (single-relevant) search; the gate enforces
  match, not one metric everywhere.
- mAP on graded relevance fails; a graded ranking claim must carry
  nDCG, a binary ranking claim must carry mAP.
- Any ``@k`` metric needs k-sensitivity disclosure: the score at
  three distinct values of k, never one cherry-picked k, and the
  disclosed ks must not all sit past the end of every ranking
  (sensitivity that cannot move is not disclosure).
- A ranking claim reported with precision/coverage only fails, a
  coverage claim without recall/precision fails, and a
  first-relevant claim without MRR fails.
- Reported values must match recomputation from the grades.

Deterministic, standard library only, no judge in the core path.
"""

from __future__ import annotations

import json
import math
from dataclasses import dataclass
from enum import Enum

VALUE_TOLERANCE = 1e-6
MIN_K_DISCLOSURE = 3
# Relevance grades are small ordinal scales (0-3, 0-4). The cap
# keeps nDCG gain 2**grade finite and refuses absurd input at the
# boundary instead of overflowing mid-audit.
MAX_GRADE = 30.0


class AlignmentError(ValueError):
    """Malformed scorecard input (bad shape, bad types, bad values)."""


class Claim(Enum):
    FIRST_RELEVANT = "first-relevant"
    RANKING = "ranking"
    COVERAGE = "coverage"


class RelevanceKind(Enum):
    BINARY = "binary"
    GRADED = "graded"


class MetricName(Enum):
    MRR = "mrr"
    MAP = "map"
    NDCG = "ndcg"
    RECALL = "recall"
    PRECISION = "precision"


# The one claim each metric can answer. This table is the gate.
METRIC_CLAIM: dict[MetricName, Claim] = {
    MetricName.MRR: Claim.FIRST_RELEVANT,
    MetricName.MAP: Claim.RANKING,
    MetricName.NDCG: Claim.RANKING,
    MetricName.RECALL: Claim.COVERAGE,
    MetricName.PRECISION: Claim.COVERAGE,
}

# Metrics defined at a cutoff; each needs three-k disclosure.
AT_K_METRICS = frozenset(
    {MetricName.NDCG, MetricName.RECALL, MetricName.PRECISION}
)


class Verdict(Enum):
    PASS = "pass"
    FAIL = "fail"
    UNKNOWN = "unknown"


class FindingKind(Enum):
    RELEVANCE_KIND_MISMATCH = "relevance_kind_mismatch"
    MULTI_RELEVANT_MISMATCH = "multi_relevant_mismatch"
    METRIC_CLAIM_MISMATCH = "metric_claim_mismatch"
    MRR_ONLY_ON_MULTI_RELEVANT = "mrr_only_on_multi_relevant"
    MAP_ON_GRADED = "map_on_graded"
    K_SENSITIVITY_UNDISCLOSED = "k_sensitivity_undisclosed"
    K_SENSITIVITY_VACUOUS = "k_sensitivity_vacuous"
    RANKING_CLAIM_WITHOUT_RANKING_METRIC = (
        "ranking_claim_without_ranking_metric"
    )
    COVERAGE_CLAIM_WITHOUT_COVERAGE_METRIC = (
        "coverage_claim_without_coverage_metric"
    )
    FIRST_RELEVANT_CLAIM_WITHOUT_MRR = "first_relevant_claim_without_mrr"
    VALUE_MISMATCH = "value_mismatch"
    DUPLICATE_METRIC = "duplicate_metric"
    NO_RELEVANT_ITEMS = "no_relevant_items"
    NO_QUERIES = "no_queries"
    NO_METRICS = "no_metrics"
    ZERO_RELEVANT_QUERIES_EXCLUDED = "zero_relevant_queries_excluded"


@dataclass(frozen=True)
class Query:
    """One query: ranked relevance grades plus the relevant total.

    ``ranked_grades`` is the system's ranking, best first.
    ``total_relevant`` counts every relevant item in the pool, so
    recall and AP denominators cannot be shrunk to the retrieved set.
    ``pool_grades`` is the full pool's grades (the ideal ranking is
    its descending sort); required when nDCG is reported, because
    nDCG against a truncated ideal overstates quality.
    """

    query_id: str
    ranked_grades: tuple[float, ...]
    total_relevant: int
    pool_grades: tuple[float, ...] | None = None

    def __post_init__(self) -> None:
        if not self.query_id:
            raise AlignmentError("query_id must be non-empty")
        for grade in self.ranked_grades:
            _check_grade(grade, self.query_id)
        retrieved = sum(1 for g in self.ranked_grades if g > 0)
        if self.total_relevant < retrieved:
            raise AlignmentError(
                f"query {self.query_id}: total_relevant "
                f"{self.total_relevant} is below the {retrieved} "
                "relevant items in the ranking"
            )
        if self.pool_grades is not None:
            for grade in self.pool_grades:
                _check_grade(grade, self.query_id)
            pool_relevant = sum(1 for g in self.pool_grades if g > 0)
            if pool_relevant != self.total_relevant:
                raise AlignmentError(
                    f"query {self.query_id}: pool holds "
                    f"{pool_relevant} relevant items but "
                    f"total_relevant says {self.total_relevant}"
                )
            # The ranking must be drawn from the pool: every ranked
            # grade multiset must fit inside the pool multiset.
            remaining = list(self.pool_grades)
            for grade in self.ranked_grades:
                if grade not in remaining:
                    raise AlignmentError(
                        f"query {self.query_id}: ranked grade {grade} "
                        "is not in the pool grades"
                    )
                remaining.remove(grade)


def _check_grade(grade: float, query_id: str) -> None:
    if isinstance(grade, bool) or not isinstance(grade, (int, float)):
        raise AlignmentError(
            f"query {query_id}: grade {grade!r} is not a number"
        )
    if not math.isfinite(grade) or grade < 0 or grade > MAX_GRADE:
        raise AlignmentError(
            f"query {query_id}: grade {grade!r} must be finite and "
            f"in [0, {MAX_GRADE:g}]"
        )


@dataclass(frozen=True)
class ReportedMetric:
    name: MetricName
    claim: Claim
    value: float
    k: int | None = None

    def __post_init__(self) -> None:
        if isinstance(self.value, bool) or not isinstance(
            self.value, (int, float)
        ):
            raise AlignmentError(f"metric {self.name.value}: value not numeric")
        if not math.isfinite(self.value) or not 0.0 <= self.value <= 1.0:
            raise AlignmentError(
                f"metric {self.name.value}: value {self.value} outside [0, 1]"
            )
        if self.name in AT_K_METRICS:
            if self.k is None or isinstance(self.k, bool) or self.k < 1:
                raise AlignmentError(
                    f"metric {self.name.value} is an @k metric and "
                    "must declare a positive integer k"
                )
        elif self.k is not None:
            raise AlignmentError(
                f"metric {self.name.value} takes no k; declaring one "
                "misstates what was measured"
            )

    @property
    def label(self) -> str:
        if self.k is None:
            return self.name.value
        return f"{self.name.value}@{self.k}"


@dataclass(frozen=True)
class Scorecard:
    name: str
    task_claim: Claim
    relevance_kind: RelevanceKind
    multi_relevant: bool
    queries: tuple[Query, ...]
    metrics: tuple[ReportedMetric, ...]

    def __post_init__(self) -> None:
        if not self.name:
            raise AlignmentError("scorecard name must be non-empty")
        ids = [q.query_id for q in self.queries]
        if len(set(ids)) != len(ids):
            raise AlignmentError("duplicate query_id in scorecard")


@dataclass(frozen=True)
class Finding:
    kind: FindingKind
    detail: str

    def to_dict(self) -> dict[str, str]:
        return {"kind": self.kind.value, "detail": self.detail}


@dataclass(frozen=True)
class Report:
    scorecard: str
    verdict: Verdict
    findings: tuple[Finding, ...]
    checks: int
    derived_relevance_kind: RelevanceKind | None
    derived_multi_relevant: bool
    recomputed: tuple[tuple[str, float], ...]

    @property
    def violation_rate(self) -> float:
        if self.checks == 0:
            return 0.0
        return len(self.findings) / self.checks

    def to_dict(self) -> dict[str, object]:
        return {
            "scorecard": self.scorecard,
            "verdict": self.verdict.value,
            "findings": [f.to_dict() for f in self.findings],
            "checks": self.checks,
            "derived_relevance_kind": (
                self.derived_relevance_kind.value
                if self.derived_relevance_kind is not None
                else None
            ),
            "derived_multi_relevant": self.derived_multi_relevant,
            "recomputed": [
                {"metric": label, "value": value}
                for label, value in self.recomputed
            ],
            "violation_rate": self.violation_rate,
        }


def _derived_kind(queries: tuple[Query, ...]) -> RelevanceKind | None:
    grades = [g for q in queries for g in q.ranked_grades]
    grades += [
        g for q in queries if q.pool_grades for g in q.pool_grades
    ]
    if not grades:
        return None
    if any(g not in (0.0, 1.0) for g in grades):
        return RelevanceKind.GRADED
    return RelevanceKind.BINARY


def _mean(values: list[float]) -> float:
    return sum(values) / len(values)


def compute_metric(
    name: MetricName, queries: tuple[Query, ...], k: int | None = None
) -> float:
    """Recompute one metric from the grades.

    Precision is defined for every query and is averaged over all
    of them, zero-relevant included. MRR, mAP, recall, and nDCG are
    undefined on a zero-relevant query; audit_scorecard fails a
    card that reports them while carrying such queries, so the
    exclusion here is never silent.
    """
    scored = [q for q in queries if q.total_relevant > 0]
    if name is MetricName.PRECISION:
        if k is None:
            raise AlignmentError("metric precision needs a k")
        if not queries:
            raise AlignmentError("no queries; precision undefined")
        return _mean(
            [
                sum(1 for g in q.ranked_grades[:k] if g > 0) / k
                for q in queries
            ]
        )
    if not scored:
        raise AlignmentError("no query has a relevant item; metric undefined")
    if name is MetricName.MRR:
        values = []
        for q in scored:
            rr = 0.0
            for rank, grade in enumerate(q.ranked_grades, start=1):
                if grade > 0:
                    rr = 1.0 / rank
                    break
            values.append(rr)
        return _mean(values)
    if name is MetricName.MAP:
        values = []
        for q in scored:
            hits = 0
            precision_sum = 0.0
            for rank, grade in enumerate(q.ranked_grades, start=1):
                if grade > 0:
                    hits += 1
                    precision_sum += hits / rank
            values.append(precision_sum / q.total_relevant)
        return _mean(values)
    if k is None:
        raise AlignmentError(f"metric {name.value} needs a k")
    if name is MetricName.RECALL:
        return _mean(
            [
                sum(1 for g in q.ranked_grades[:k] if g > 0)
                / q.total_relevant
                for q in scored
            ]
        )
    if name is MetricName.NDCG:
        values = []
        for q in scored:
            if q.pool_grades is None:
                raise AlignmentError(
                    f"query {q.query_id}: nDCG needs pool_grades; an "
                    "ideal built from the retrieved ranking alone "
                    "overstates quality"
                )
            ideal = sorted(q.pool_grades, reverse=True)[:k]
            idcg = sum(
                (2.0**g - 1.0) / math.log2(rank + 1)
                for rank, g in enumerate(ideal, start=1)
            )
            if idcg == 0.0:
                continue
            dcg = sum(
                (2.0**g - 1.0) / math.log2(rank + 1)
                for rank, g in enumerate(q.ranked_grades[:k], start=1)
            )
            values.append(dcg / idcg)
        if not values:
            raise AlignmentError("nDCG undefined: every ideal gain is zero")
        return _mean(values)
    raise AlignmentError(f"unknown metric {name!r}")


def audit_scorecard(card: Scorecard) -> Report:
    findings: list[Finding] = []
    checks = 0

    def check(condition: bool, kind: FindingKind, detail: str) -> None:
        nonlocal checks
        checks += 1
        if not condition:
            findings.append(Finding(kind=kind, detail=detail))

    derived_kind = _derived_kind(card.queries)
    derived_multi = any(q.total_relevant > 1 for q in card.queries)
    names = [m.name for m in card.metrics]
    name_set = set(names)

    check(
        bool(card.queries),
        FindingKind.NO_QUERIES,
        "scorecard carries no queries; nothing can be recomputed",
    )
    check(
        bool(card.metrics),
        FindingKind.NO_METRICS,
        "scorecard reports no metrics",
    )
    has_relevant = any(q.total_relevant > 0 for q in card.queries)
    check(
        has_relevant,
        FindingKind.NO_RELEVANT_ITEMS,
        "no query has a relevant item; every retrieval metric is "
        "undefined on this scorecard",
    )

    zero_relevant = [q.query_id for q in card.queries if q.total_relevant == 0]
    excluding = sorted(
        {
            m.name.value
            for m in card.metrics
            if m.name is not MetricName.PRECISION
        }
    )
    check(
        not (zero_relevant and excluding),
        FindingKind.ZERO_RELEVANT_QUERIES_EXCLUDED,
        f"queries {zero_relevant} have no relevant items but "
        f"{excluding} would silently exclude them from the mean; "
        "split the card or drop those queries explicitly",
    )

    # Declarations are checked against the grades, never trusted.
    if derived_kind is not None:
        check(
            derived_kind is card.relevance_kind,
            FindingKind.RELEVANCE_KIND_MISMATCH,
            f"declared relevance {card.relevance_kind.value} but the "
            f"grades are {derived_kind.value}",
        )
    check(
        derived_multi == card.multi_relevant,
        FindingKind.MULTI_RELEVANT_MISMATCH,
        f"declared multi_relevant={card.multi_relevant} but the "
        f"relevant counts say {derived_multi}",
    )

    seen: set[tuple[MetricName, int | None]] = set()
    for metric in card.metrics:
        key = (metric.name, metric.k)
        check(
            key not in seen,
            FindingKind.DUPLICATE_METRIC,
            f"metric {metric.label} reported more than once",
        )
        seen.add(key)
        check(
            METRIC_CLAIM[metric.name] is metric.claim,
            FindingKind.METRIC_CLAIM_MISMATCH,
            f"{metric.label} declares claim {metric.claim.value} but "
            f"it can only answer {METRIC_CLAIM[metric.name].value}",
        )

    effective_kind = (
        RelevanceKind.GRADED
        if RelevanceKind.GRADED in (card.relevance_kind, derived_kind)
        else RelevanceKind.BINARY
    )
    check(
        not (
            name_set == {MetricName.MRR} and derived_multi
        ),
        FindingKind.MRR_ONLY_ON_MULTI_RELEVANT,
        "MRR is the only metric on a multi-relevant task; it sees "
        "the first relevant item and ignores the rest",
    )
    check(
        not (
            MetricName.MAP in name_set
            and effective_kind is RelevanceKind.GRADED
        ),
        FindingKind.MAP_ON_GRADED,
        "mAP reported on graded relevance; mAP is defined for "
        "binary relevance, graded ranking needs nDCG",
    )

    # k-sensitivity: three distinct ks per @k metric family, and the
    # disclosure must be able to move.
    longest = max((len(q.ranked_grades) for q in card.queries), default=0)
    for name in sorted(AT_K_METRICS & name_set, key=lambda n: n.value):
        ks = sorted({m.k for m in card.metrics if m.name is name and m.k})
        check(
            len(ks) >= MIN_K_DISCLOSURE,
            FindingKind.K_SENSITIVITY_UNDISCLOSED,
            f"{name.value} disclosed at k={ks}; an @k metric needs "
            f"the score at {MIN_K_DISCLOSURE} values of k, never one",
        )
        if len(ks) >= MIN_K_DISCLOSURE:
            check(
                ks[0] < longest,
                FindingKind.K_SENSITIVITY_VACUOUS,
                f"{name.value} ks {ks} all sit at or past the "
                f"longest ranking ({longest}); the disclosed scores "
                "cannot differ, so the disclosure is vacuous",
            )

    # The task claim must be answered by a metric that can answer it.
    if card.task_claim is Claim.RANKING:
        required = (
            MetricName.NDCG
            if effective_kind is RelevanceKind.GRADED
            else MetricName.MAP
        )
        check(
            required in name_set,
            FindingKind.RANKING_CLAIM_WITHOUT_RANKING_METRIC,
            f"ranking claim on {effective_kind.value} relevance "
            f"without {required.value}; precision/coverage numbers "
            "say nothing about ranking quality",
        )
    elif card.task_claim is Claim.COVERAGE:
        check(
            bool(name_set & {MetricName.RECALL, MetricName.PRECISION}),
            FindingKind.COVERAGE_CLAIM_WITHOUT_COVERAGE_METRIC,
            "coverage claim without recall or precision",
        )
    elif card.task_claim is Claim.FIRST_RELEVANT:
        check(
            MetricName.MRR in name_set,
            FindingKind.FIRST_RELEVANT_CLAIM_WITHOUT_MRR,
            "first-relevant claim without MRR",
        )
        check(
            not derived_multi,
            FindingKind.MRR_ONLY_ON_MULTI_RELEVANT,
            "first-relevant claim on a multi-relevant task; the "
            "task makes a ranking or coverage claim, not a "
            "known-item claim",
        )

    # Every reported value is recomputed from the grades.
    recomputed: list[tuple[str, float]] = []
    if has_relevant:
        for metric in card.metrics:
            try:
                value = compute_metric(metric.name, card.queries, metric.k)
            except AlignmentError as exc:
                checks += 1
                findings.append(
                    Finding(
                        kind=FindingKind.VALUE_MISMATCH,
                        detail=f"{metric.label}: {exc}",
                    )
                )
                continue
            recomputed.append((metric.label, value))
            check(
                abs(value - metric.value) <= VALUE_TOLERANCE,
                FindingKind.VALUE_MISMATCH,
                f"{metric.label} reported {metric.value:.6f} but the "
                f"grades recompute to {value:.6f}",
            )

    unknown_kinds = {
        FindingKind.NO_QUERIES,
        FindingKind.NO_RELEVANT_ITEMS,
    }
    if any(f.kind in unknown_kinds for f in findings):
        verdict = Verdict.UNKNOWN
    elif findings:
        verdict = Verdict.FAIL
    else:
        verdict = Verdict.PASS
    return Report(
        scorecard=card.name,
        verdict=verdict,
        findings=tuple(findings),
        checks=checks,
        derived_relevance_kind=derived_kind,
        derived_multi_relevant=derived_multi,
        recomputed=tuple(recomputed),
    )


def _require_keys(
    obj: dict[str, object], keys: set[str], where: str
) -> None:
    if set(obj) != keys:
        raise AlignmentError(
            f"{where}: keys {sorted(obj)} do not match {sorted(keys)}"
        )


def _as_str(value: object, where: str) -> str:
    if not isinstance(value, str) or not value:
        raise AlignmentError(f"{where} must be a non-empty string")
    return value


def _as_bool(value: object, where: str) -> bool:
    if not isinstance(value, bool):
        raise AlignmentError(f"{where} must be a boolean")
    return value


def _as_grades(value: object, where: str) -> tuple[float, ...]:
    if not isinstance(value, list):
        raise AlignmentError(f"{where} must be a list of grades")
    grades: list[float] = []
    for item in value:
        if isinstance(item, bool) or not isinstance(item, (int, float)):
            raise AlignmentError(f"{where}: grade {item!r} is not a number")
        grades.append(float(item))
    return tuple(grades)


def case_from_json(text: str) -> Scorecard:
    try:
        raw = json.loads(text)
    except json.JSONDecodeError as exc:
        raise AlignmentError(f"invalid JSON: {exc}") from exc
    if not isinstance(raw, dict):
        raise AlignmentError("scorecard must be a JSON object")
    _require_keys(
        raw,
        {
            "name",
            "task_claim",
            "relevance_kind",
            "multi_relevant",
            "queries",
            "metrics",
        },
        "scorecard",
    )
    try:
        task_claim = Claim(_as_str(raw["task_claim"], "task_claim"))
        relevance_kind = RelevanceKind(
            _as_str(raw["relevance_kind"], "relevance_kind")
        )
    except ValueError as exc:
        raise AlignmentError(str(exc)) from exc
    raw_queries = raw["queries"]
    if not isinstance(raw_queries, list):
        raise AlignmentError("queries must be a list")
    queries: list[Query] = []
    for entry in raw_queries:
        if not isinstance(entry, dict):
            raise AlignmentError("each query must be an object")
        keys = set(entry)
        if keys not in (
            {"query_id", "ranked_grades", "total_relevant"},
            {
                "query_id",
                "ranked_grades",
                "total_relevant",
                "pool_grades",
            },
        ):
            raise AlignmentError(
                f"query keys {sorted(keys)} do not match the schema"
            )
        total = entry["total_relevant"]
        if isinstance(total, bool) or not isinstance(total, int) or total < 0:
            raise AlignmentError("total_relevant must be an integer >= 0")
        queries.append(
            Query(
                query_id=_as_str(entry["query_id"], "query_id"),
                ranked_grades=_as_grades(
                    entry["ranked_grades"], "ranked_grades"
                ),
                total_relevant=total,
                pool_grades=(
                    _as_grades(entry["pool_grades"], "pool_grades")
                    if "pool_grades" in entry
                    else None
                ),
            )
        )
    raw_metrics = raw["metrics"]
    if not isinstance(raw_metrics, list):
        raise AlignmentError("metrics must be a list")
    metrics: list[ReportedMetric] = []
    for entry in raw_metrics:
        if not isinstance(entry, dict):
            raise AlignmentError("each metric must be an object")
        keys = set(entry)
        if keys not in (
            {"name", "claim", "value"},
            {"name", "claim", "value", "k"},
        ):
            raise AlignmentError(
                f"metric keys {sorted(keys)} do not match the schema"
            )
        try:
            name = MetricName(_as_str(entry["name"], "metric name"))
            claim = Claim(_as_str(entry["claim"], "metric claim"))
        except ValueError as exc:
            raise AlignmentError(str(exc)) from exc
        value = entry["value"]
        if isinstance(value, bool) or not isinstance(value, (int, float)):
            raise AlignmentError("metric value must be a number")
        k = entry.get("k")
        if k is not None and (isinstance(k, bool) or not isinstance(k, int)):
            raise AlignmentError("metric k must be an integer")
        metrics.append(
            ReportedMetric(
                name=name, claim=claim, value=float(value), k=k
            )
        )
    return Scorecard(
        name=_as_str(raw["name"], "name"),
        task_claim=task_claim,
        relevance_kind=relevance_kind,
        multi_relevant=_as_bool(raw["multi_relevant"], "multi_relevant"),
        queries=tuple(queries),
        metrics=tuple(metrics),
    )


def render_summary(report: Report) -> str:
    lines = [
        f"metric-claim-alignment verdict: {report.verdict.value}",
        (f"  SCORECARD name={report.scorecard} checks={report.checks} "
        f"findings={len(report.findings)} "
        f"derived_relevance="
        f"{report.derived_relevance_kind.value if report.derived_relevance_kind else 'none'} "
        f"derived_multi_relevant={report.derived_multi_relevant}"),
    ]
    for label, value in report.recomputed:
        lines.append(f"  RECOMPUTED metric={label} value={value:.6f}")
    for finding in report.findings:
        lines.append(
            f"  FINDING kind={finding.kind.value} {finding.detail}"
        )
    return "\n".join(lines)
