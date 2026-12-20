"""Query-expansion attribution eval (arena#86).

Query expansion is a silent semantic shift: it broadens scope, the
retrieved set changes, and aggregate hit rate never says what the
expansion itself added. A strategy can post a great hit rate while
its expansion contributes pure distractors that the generator happens
to ignore, at real latency and index-noise cost. This module
attributes retrieval outcomes to the expansion step, deterministically,
from retrieval sets plus relevance labels. No judge is involved.

Per case and strategy, against the raw-query retrieved set:

1. Expansion-introduced chunks: expanded minus raw (set difference).
2. Expansion-attribution precision: the relevant fraction of the
   introduced chunks. Pooled (micro) over the suite for the gate and
   the ranking; the per-case macro mean is reported beside it so a
   few large cases cannot hide many bad ones.
3. Expansion coverage delta: relevant chunks the raw query missed
   that expansion recovered, minus relevant chunks expansion
   displaced out of the raw set. Net, not gross: recovering two and
   evicting three is a loss, and the report says so.

Rules enforced here:

- Three named strategies, always: keyword-expansion, LLM-rewrite,
  pseudo-relevance-feedback. A case missing one, or naming a fourth,
  is malformed, so the ranking can never quietly drop a loser.
- The suite is at least 50 cases (fixed, not per-case configurable)
  and must contain distractor-heavy cases where some strategy's
  per-case introduced precision falls below the floor on a
  non-trivial introduced set. A suite where expansion never hurts
  cannot prove the gate can trip, so it is UNKNOWN, never a pass.
- Introducing nothing is not precision. A strategy whose total
  introduced count is below the evidence minimum has no measured
  precision: it ranks last and the verdict is UNKNOWN, so a strategy
  cannot win by refusing to expand.
- The gate is the introduced-precision floor applied to every
  strategy's pooled precision, plus a net-coverage rule: a strategy
  whose net coverage delta is negative FAILs even at high precision,
  because it evicted more relevant chunks than it recovered.
- Ranking is deterministic: pooled precision descending, then net
  coverage delta descending, then strategy name. Same sets and
  labels, same ranking, every run.

Honesty limits: relevance labels are taken as ground truth; label
noise moves every number here. Attribution is set-level, not
rank-level: a relevant chunk introduced at rank 50 counts the same
as at rank 1, so this complements, and does not replace, rank
metrics. The recorded retrieval sets are validated, not the
retriever that produced them.
"""

from __future__ import annotations

import json
import math
from dataclasses import dataclass
from enum import Enum

__all__ = [
    "MIN_CASES",
    "MIN_INTRODUCED",
    "CaseAttribution",
    "ExpansionCase",
    "ExpansionError",
    "ExpansionFinding",
    "ExpansionReport",
    "ExpansionSuite",
    "FindingKind",
    "Strategy",
    "StrategyReport",
    "Thresholds",
    "Verdict",
    "audit_suite",
    "case_from_json",
    "render_summary",
]

# Acceptance constants (arena#86): fixed in code so a suite cannot
# weaken its own evidence bar.
MIN_CASES = 50
MIN_INTRODUCED = 25
# A per-case hurt signal needs a non-trivial introduced set, so one
# stray distractor in one case cannot satisfy the distractor-heavy
# requirement.
MIN_HURT_INTRODUCED = 3


class ExpansionError(ValueError):
    """Raised when an expansion-attribution suite is malformed."""


class Verdict(Enum):
    PASS = "pass"
    FAIL = "fail"
    UNKNOWN = "unknown"


class Strategy(Enum):
    KEYWORD = "keyword-expansion"
    LLM_REWRITE = "llm-rewrite"
    PSEUDO_RELEVANCE = "pseudo-relevance-feedback"


class FindingKind(Enum):
    PRECISION_BELOW_FLOOR = "precision_below_floor"
    NEGATIVE_COVERAGE_DELTA = "negative_coverage_delta"
    INSUFFICIENT_CASES = "insufficient_cases"
    INSUFFICIENT_INTRODUCED = "insufficient_introduced"
    NO_DISTRACTOR_HEAVY_CASE = "no_distractor_heavy_case"
    GATE_TRIPPED_ON_HURT_CASES = "gate_tripped_on_hurt_cases"
    RANKING_COMPUTED = "ranking_computed"


_FAIL_KINDS = frozenset(
    {FindingKind.PRECISION_BELOW_FLOOR, FindingKind.NEGATIVE_COVERAGE_DELTA}
)
_UNKNOWN_KINDS = frozenset(
    {
        FindingKind.INSUFFICIENT_CASES,
        FindingKind.INSUFFICIENT_INTRODUCED,
        FindingKind.NO_DISTRACTOR_HEAVY_CASE,
    }
)


def _check_ids(name: str, ids: tuple[str, ...]) -> None:
    if any(not isinstance(i, str) or not i.strip() for i in ids):
        raise ExpansionError(f"{name} must contain non-empty chunk ids")
    if len(set(ids)) != len(ids):
        raise ExpansionError(f"{name} contains duplicate chunk ids")


@dataclass(frozen=True)
class Thresholds:
    precision_floor: float = 0.5

    def __post_init__(self) -> None:
        if isinstance(self.precision_floor, bool) or not isinstance(
            self.precision_floor, (int, float)
        ):
            raise ExpansionError("precision_floor must be a number")
        if not math.isfinite(self.precision_floor) or not (
            0.0 < self.precision_floor <= 1.0
        ):
            raise ExpansionError("precision_floor must be in (0, 1]")


@dataclass(frozen=True)
class ExpansionCase:
    case_id: str
    relevant: tuple[str, ...]
    raw_retrieved: tuple[str, ...]
    expanded: tuple[tuple[Strategy, tuple[str, ...]], ...]

    def __post_init__(self) -> None:
        if not isinstance(self.case_id, str) or not self.case_id.strip():
            raise ExpansionError("case_id must be a non-empty string")
        _check_ids("relevant", self.relevant)
        _check_ids("raw_retrieved", self.raw_retrieved)
        if not self.relevant:
            raise ExpansionError(
                f"case {self.case_id}: relevant labels are empty; "
                "coverage is unmeasurable"
            )
        seen = [s for s, _ in self.expanded]
        if sorted(seen, key=lambda s: s.value) != sorted(
            Strategy, key=lambda s: s.value
        ):
            raise ExpansionError(
                f"case {self.case_id}: expanded must carry exactly the "
                "three named strategies, once each"
            )
        for strategy, ids in self.expanded:
            _check_ids(f"expanded[{strategy.value}]", ids)

    def expanded_for(self, strategy: Strategy) -> tuple[str, ...]:
        for name, ids in self.expanded:
            if name is strategy:
                return ids
        raise ExpansionError(f"case {self.case_id}: missing {strategy.value}")


@dataclass(frozen=True)
class ExpansionSuite:
    suite_id: str
    cases: tuple[ExpansionCase, ...]
    thresholds: Thresholds = Thresholds()

    def __post_init__(self) -> None:
        if not isinstance(self.suite_id, str) or not self.suite_id.strip():
            raise ExpansionError("suite_id must be a non-empty string")
        ids = [c.case_id for c in self.cases]
        if len(set(ids)) != len(ids):
            raise ExpansionError("duplicate case_id in suite")


@dataclass(frozen=True)
class CaseAttribution:
    case_id: str
    strategy: Strategy
    introduced: int
    introduced_relevant: int
    recovered: int
    displaced_relevant: int

    @property
    def precision(self) -> float | None:
        if self.introduced == 0:
            return None
        return self.introduced_relevant / self.introduced

    @property
    def coverage_delta(self) -> int:
        return self.recovered - self.displaced_relevant

    def to_dict(self) -> dict[str, object]:
        return {
            "case_id": self.case_id,
            "strategy": self.strategy.value,
            "introduced": self.introduced,
            "introduced_relevant": self.introduced_relevant,
            "precision": self.precision,
            "recovered": self.recovered,
            "displaced_relevant": self.displaced_relevant,
            "coverage_delta": self.coverage_delta,
        }


@dataclass(frozen=True)
class StrategyReport:
    strategy: Strategy
    introduced: int
    introduced_relevant: int
    recovered: int
    displaced_relevant: int
    macro_precision: float | None
    cases_with_introduced: int
    hurt_cases: int
    raw_recall: float
    expanded_recall: float

    @property
    def precision(self) -> float | None:
        if self.introduced == 0:
            return None
        return self.introduced_relevant / self.introduced

    @property
    def coverage_delta(self) -> int:
        return self.recovered - self.displaced_relevant

    def to_dict(self) -> dict[str, object]:
        return {
            "strategy": self.strategy.value,
            "introduced": self.introduced,
            "introduced_relevant": self.introduced_relevant,
            "precision": self.precision,
            "macro_precision": self.macro_precision,
            "cases_with_introduced": self.cases_with_introduced,
            "recovered": self.recovered,
            "displaced_relevant": self.displaced_relevant,
            "coverage_delta": self.coverage_delta,
            "hurt_cases": self.hurt_cases,
            "raw_recall": self.raw_recall,
            "expanded_recall": self.expanded_recall,
        }


@dataclass(frozen=True)
class ExpansionFinding:
    kind: FindingKind
    detail: str

    def to_dict(self) -> dict[str, object]:
        return {"kind": self.kind.value, "detail": self.detail}


@dataclass(frozen=True)
class ExpansionReport:
    suite_id: str
    verdict: Verdict
    case_count: int
    precision_floor: float
    strategies: tuple[StrategyReport, ...]
    ranking: tuple[Strategy, ...]
    distractor_heavy_cases: int
    findings: tuple[ExpansionFinding, ...]

    @property
    def min_precision(self) -> float:
        values = [s.precision for s in self.strategies if s.precision is not None]
        return min(values) if values else 0.0

    def to_dict(self) -> dict[str, object]:
        return {
            "suite_id": self.suite_id,
            "verdict": self.verdict.value,
            "case_count": self.case_count,
            "precision_floor": self.precision_floor,
            "strategies": [s.to_dict() for s in self.strategies],
            "ranking": [s.value for s in self.ranking],
            "distractor_heavy_cases": self.distractor_heavy_cases,
            "min_precision": self.min_precision,
            "findings": [f.to_dict() for f in self.findings],
        }


def _attribute(case: ExpansionCase, strategy: Strategy) -> CaseAttribution:
    relevant = set(case.relevant)
    raw = set(case.raw_retrieved)
    expanded = set(case.expanded_for(strategy))
    introduced = expanded - raw
    displaced = raw - expanded
    return CaseAttribution(
        case_id=case.case_id,
        strategy=strategy,
        introduced=len(introduced),
        introduced_relevant=len(introduced & relevant),
        recovered=len(introduced & relevant),
        displaced_relevant=len(displaced & relevant),
    )


def audit_suite(suite: ExpansionSuite) -> ExpansionReport:
    floor = suite.thresholds.precision_floor
    findings: list[ExpansionFinding] = []
    per_strategy: dict[Strategy, list[CaseAttribution]] = {
        s: [] for s in Strategy
    }
    hurt_case_ids: set[str] = set()
    total_relevant = 0
    raw_relevant_hits = 0
    expanded_hits: dict[Strategy, int] = {s: 0 for s in Strategy}
    for case in suite.cases:
        relevant = set(case.relevant)
        total_relevant += len(relevant)
        raw_relevant_hits += len(set(case.raw_retrieved) & relevant)
        for strategy in Strategy:
            expanded_hits[strategy] += len(
                set(case.expanded_for(strategy)) & relevant
            )
            attr = _attribute(case, strategy)
            per_strategy[strategy].append(attr)
            precision = attr.precision
            if (
                precision is not None
                and attr.introduced >= MIN_HURT_INTRODUCED
                and precision < floor
            ):
                hurt_case_ids.add(case.case_id)

    reports: list[StrategyReport] = []
    for strategy in Strategy:
        attrs = per_strategy[strategy]
        precisions = [a.precision for a in attrs if a.precision is not None]
        reports.append(
            StrategyReport(
                strategy=strategy,
                introduced=sum(a.introduced for a in attrs),
                introduced_relevant=sum(a.introduced_relevant for a in attrs),
                recovered=sum(a.recovered for a in attrs),
                displaced_relevant=sum(a.displaced_relevant for a in attrs),
                macro_precision=(
                    sum(precisions) / len(precisions) if precisions else None
                ),
                cases_with_introduced=len(precisions),
                hurt_cases=sum(
                    1
                    for a in attrs
                    if a.precision is not None
                    and a.introduced >= MIN_HURT_INTRODUCED
                    and a.precision < floor
                ),
                raw_recall=(
                    raw_relevant_hits / total_relevant if total_relevant else 0.0
                ),
                expanded_recall=(
                    expanded_hits[strategy] / total_relevant
                    if total_relevant
                    else 0.0
                ),
            )
        )

    if len(suite.cases) < MIN_CASES:
        findings.append(
            ExpansionFinding(
                FindingKind.INSUFFICIENT_CASES,
                f"{len(suite.cases)} cases, need at least {MIN_CASES}",
            )
        )
    if not hurt_case_ids:
        findings.append(
            ExpansionFinding(
                FindingKind.NO_DISTRACTOR_HEAVY_CASE,
                "no case where a strategy introduced at least "
                f"{MIN_HURT_INTRODUCED} chunks below the precision "
                "floor; the gate was never shown able to trip",
            )
        )
    else:
        findings.append(
            ExpansionFinding(
                FindingKind.GATE_TRIPPED_ON_HURT_CASES,
                f"{len(hurt_case_ids)} distractor-heavy cases where "
                "expansion hurt at case level",
            )
        )
    for report in reports:
        if report.introduced < MIN_INTRODUCED:
            findings.append(
                ExpansionFinding(
                    FindingKind.INSUFFICIENT_INTRODUCED,
                    f"{report.strategy.value}: {report.introduced} "
                    f"introduced chunks, need at least {MIN_INTRODUCED}; "
                    "introducing nothing is not precision",
                )
            )
            continue
        precision = report.precision
        if precision is not None and precision < floor:
            findings.append(
                ExpansionFinding(
                    FindingKind.PRECISION_BELOW_FLOOR,
                    f"{report.strategy.value}: pooled introduced "
                    f"precision {precision:.4f} below floor {floor:.4f} "
                    f"({report.introduced_relevant}/{report.introduced})",
                )
            )
        if report.coverage_delta < 0:
            findings.append(
                ExpansionFinding(
                    FindingKind.NEGATIVE_COVERAGE_DELTA,
                    f"{report.strategy.value}: net coverage delta "
                    f"{report.coverage_delta} (recovered "
                    f"{report.recovered}, displaced relevant "
                    f"{report.displaced_relevant})",
                )
            )

    def rank_key(report: StrategyReport) -> tuple[float, int, str]:
        precision = report.precision
        # Unmeasured precision ranks below every measured one.
        return (
            -(precision if precision is not None else -1.0),
            -report.coverage_delta,
            report.strategy.value,
        )

    ranking = tuple(r.strategy for r in sorted(reports, key=rank_key))
    findings.append(
        ExpansionFinding(
            FindingKind.RANKING_COMPUTED,
            "ranking by pooled introduced precision: "
            + " > ".join(s.value for s in ranking),
        )
    )
    kinds = {f.kind for f in findings}
    if kinds & _FAIL_KINDS:
        verdict = Verdict.FAIL
    elif kinds & _UNKNOWN_KINDS:
        verdict = Verdict.UNKNOWN
    else:
        verdict = Verdict.PASS
    return ExpansionReport(
        suite_id=suite.suite_id,
        verdict=verdict,
        case_count=len(suite.cases),
        precision_floor=floor,
        strategies=tuple(reports),
        ranking=ranking,
        distractor_heavy_cases=len(hurt_case_ids),
        findings=tuple(findings),
    )


def _ids(value: object, name: str) -> tuple[str, ...]:
    if not isinstance(value, list) or not all(
        isinstance(v, str) for v in value
    ):
        raise ExpansionError(f"{name} must be a list of chunk id strings")
    return tuple(value)


def case_from_json(text: str) -> ExpansionSuite:
    try:
        data = json.loads(text)
    except json.JSONDecodeError as e:
        raise ExpansionError(f"invalid JSON: {e}") from e
    if not isinstance(data, dict):
        raise ExpansionError("suite must be a JSON object")
    unknown = set(data) - {"suite_id", "thresholds", "cases"}
    if unknown:
        raise ExpansionError(f"unknown suite keys: {sorted(unknown)}")
    thresholds = Thresholds()
    raw_thresholds = data.get("thresholds", {})
    if not isinstance(raw_thresholds, dict):
        raise ExpansionError("thresholds must be an object")
    unknown_t = set(raw_thresholds) - {"precision_floor"}
    if unknown_t:
        raise ExpansionError(f"unknown threshold keys: {sorted(unknown_t)}")
    if "precision_floor" in raw_thresholds:
        thresholds = Thresholds(
            precision_floor=raw_thresholds["precision_floor"]
        )
    raw_cases = data.get("cases")
    if not isinstance(raw_cases, list):
        raise ExpansionError("cases must be a list")
    cases: list[ExpansionCase] = []
    for raw_case in raw_cases:
        if not isinstance(raw_case, dict):
            raise ExpansionError("each case must be an object")
        unknown_c = set(raw_case) - {
            "case_id",
            "relevant",
            "raw_retrieved",
            "expanded",
        }
        if unknown_c:
            raise ExpansionError(f"unknown case keys: {sorted(unknown_c)}")
        expanded_raw = raw_case.get("expanded")
        if not isinstance(expanded_raw, dict):
            raise ExpansionError("expanded must be an object keyed by strategy")
        expanded: list[tuple[Strategy, tuple[str, ...]]] = []
        for key, value in expanded_raw.items():
            try:
                strategy = Strategy(key)
            except ValueError as e:
                raise ExpansionError(f"unknown strategy: {key!r}") from e
            expanded.append((strategy, _ids(value, f"expanded[{key}]")))
        cases.append(
            ExpansionCase(
                case_id=raw_case.get("case_id", ""),
                relevant=_ids(raw_case.get("relevant"), "relevant"),
                raw_retrieved=_ids(
                    raw_case.get("raw_retrieved"), "raw_retrieved"
                ),
                expanded=tuple(expanded),
            )
        )
    return ExpansionSuite(
        suite_id=data.get("suite_id", ""),
        cases=tuple(cases),
        thresholds=thresholds,
    )


def render_summary(report: ExpansionReport) -> str:
    lines = [
        f"expansion-attribution verdict: {report.verdict.value}",
        (
            f"  SUITE suite={report.suite_id} cases={report.case_count} "
            f"floor={report.precision_floor:.4f} "
            f"distractor_heavy={report.distractor_heavy_cases}"
        ),
    ]
    by_strategy = {r.strategy: r for r in report.strategies}
    for rank, strategy in enumerate(report.ranking, start=1):
        r = by_strategy[strategy]
        precision = f"{r.precision:.4f}" if r.precision is not None else "none"
        macro = (
            f"{r.macro_precision:.4f}"
            if r.macro_precision is not None
            else "none"
        )
        lines.append(
            f"  RANK rank={rank} strategy={strategy.value} "
            f"precision={precision} macro={macro} "
            f"introduced={r.introduced} "
            f"introduced_relevant={r.introduced_relevant} "
            f"coverage_delta={r.coverage_delta} "
            f"hurt_cases={r.hurt_cases} "
            f"raw_recall={r.raw_recall:.4f} "
            f"expanded_recall={r.expanded_recall:.4f}"
        )
    for finding in report.findings:
        lines.append(f"  FINDING kind={finding.kind.value} {finding.detail}")
    return "\n".join(lines)
