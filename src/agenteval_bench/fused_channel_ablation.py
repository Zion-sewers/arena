"""Fused-channel ablation eval: no dead channels (arena#89).

A fused retrieval or scoring system merges independent channels
(visual ANN plus text search, candidate generators plus a ranker,
ensemble judges, multi-retriever RAG) in a weighted-sum fusion
layer. Fusion has a standard failure mode: one channel can go dead
(a stale index, a drifted embedding space, a silently broken text
pipeline) and the aggregate score hides it. The fused number dips
slightly instead of saying half the system is off.

This battery refuses to report only the aggregate. From recorded
per-candidate channel scores plus relevance grades it recomputes,
deterministically and with no judge in the core path:

1. The fused nDCG@k, and the fused score with each channel ablated
   (zeroed out). The difference is the channel's marginal
   contribution, named per channel: "text channel contributed
   0.000000, dead" is a finding; "fused nDCG dipped" is not.
2. A dead-channel tripwire: ablating a live channel must degrade
   the fused score by more than the declared epsilon. A channel
   whose removal changes nothing fails the gate by name.
3. The exact Shapley value of each channel over all channel
   subsets, so attribution separates three cases a leave-one-out
   number alone confuses:
   - DEAD: marginal and Shapley both at or below epsilon. The
     channel earns no net credit in any coalition; it is
     decoration.
   - REDUNDANT: marginal at or below epsilon but Shapley above it.
     A duplicate or backup channel: removing it alone changes
     nothing because its twin covers it, yet it carries real
     signal. Undeclared redundancy fails (the eval cannot see a
     channel the system pays for). A channel declared as an
     intentional backup passes only if it is an effective backup:
     under some single other channel's failure, ablating it must
     degrade that coalition by more than epsilon. Solo-coalition
     credit alone does not prove failover, because rank-based
     value is invariant to a negligible weight that can never
     express itself in the served fusion.
   - HARMFUL: marginal below minus epsilon. Removing the channel
     improves the fused score; fusion is paying to be hurt.
   Shapley values sum to fused minus empty (all channels zeroed),
   so the attribution accounts for the whole headline number
   above the no-signal baseline.

Coalition value is expected nDCG under uniform tie-breaking:
candidates tied on fused score contribute their mean gain at each
rank they could occupy. The empty coalition therefore scores the
random-ranking expectation, never a candidate-id ordering, so
renaming ids cannot change any classification, a constant channel
has exactly zero Shapley value, and input order can never inflate
a score. This is scoring-layer fusion over a shared recorded
pool: a channel whose contribution is candidate generation or
recall outside the pool is invisible here, and the ideal is built
from pool grades, so the pool must be the pool the claim is about.

Declarations are not trusted: a reported fused nDCG is recomputed
from the scores and grades, and a mismatch fails by name. Exact
Shapley needs every subset, so a case is
capped at ten channels; past that the attribution this battery
promises is not computable exactly and the case is refused rather
than approximated silently.

Evidence level: adaptation. The two-channel plus fusion shape is
the standard serving architecture; the dead-channel failure mode
and this battery are the construction built on it.
"""

from __future__ import annotations

import json
import math
from dataclasses import dataclass
from enum import Enum
from itertools import combinations

VALUE_TOLERANCE = 1e-6
# Exact Shapley evaluates all 2**n subsets. Ten channels is 1024
# subset scorings, still instant; beyond that, refuse instead of
# sampling and calling the estimate exact.
MAX_CHANNELS = 10
# A marginal measured on one or two queries is an anecdote, not a
# channel property. Below this the verdict is UNKNOWN, never PASS.
MIN_QUERIES = 3
# Same grade cap as the metric-claim gate: keeps 2**grade finite.
MAX_GRADE = 30.0
# Magnitude bounds keep every fused sum finite and exact enough to
# rank: ten channels at these caps sum below 1e13, far from
# overflow. Scores outside this are a recording or scale error,
# refused at the boundary instead of collapsing the ranking to
# tie order through inf or NaN.
MAX_WEIGHT = 1e6
MAX_ABS_SCORE = 1e6
# Volume caps bound worst-case work: 1024 subset scorings over at
# most this many recorded candidate rows.
MAX_QUERIES = 10_000
MAX_TOTAL_CANDIDATES = 100_000


class AblationError(ValueError):
    """Malformed fused-channel case (bad shape, types, values)."""


class Verdict(Enum):
    PASS = "pass"
    FAIL = "fail"
    UNKNOWN = "unknown"


class ChannelClass(Enum):
    LIVE = "live"
    DEAD = "dead"
    REDUNDANT = "redundant"
    HARMFUL = "harmful"


class FindingKind(Enum):
    DEAD_CHANNEL = "dead_channel"
    REDUNDANT_CHANNEL_UNDECLARED = "redundant_channel_undeclared"
    REDUNDANT_BACKUP_INEFFECTIVE = "redundant_backup_ineffective"
    FUSED_BELOW_RANDOM_BASELINE = "fused_below_random_baseline"
    HARMFUL_CHANNEL = "harmful_channel"
    ZERO_WEIGHT_CHANNEL = "zero_weight_channel"
    REPORTED_VALUE_MISMATCH = "reported_value_mismatch"
    NO_RELEVANT_ITEMS = "no_relevant_items"
    TOO_FEW_QUERIES = "too_few_queries"
    ZERO_RELEVANT_QUERIES_EXCLUDED = "zero_relevant_queries_excluded"
    K_BEYOND_CANDIDATES = "k_beyond_candidates"


def _check_number(value: float, where: str) -> None:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise AblationError(f"{where}: {value!r} is not a number")
    try:
        finite = math.isfinite(value)
    except OverflowError:
        finite = False
    if not finite:
        raise AblationError(f"{where}: {value!r} is not finite")


def _check_name(value: str, where: str) -> None:
    # Names are rendered into summary rows; control characters,
    # whitespace, or "=" would let a name forge extra rows or
    # tokens in the text report.
    if not value or any(
        ord(ch) <= 32 or ord(ch) == 127 or ch == "=" for ch in value
    ):
        raise AblationError(
            f"{where} must be non-empty with no whitespace, "
            "control characters, or '='"
        )


@dataclass(frozen=True)
class Channel:
    name: str
    weight: float
    declared_backup: bool = False

    def __post_init__(self) -> None:
        _check_name(self.name, "channel name")
        _check_number(self.weight, f"channel {self.name} weight")
        if self.weight > MAX_WEIGHT:
            raise AblationError(
                f"channel {self.name}: weight {self.weight} exceeds "
                f"the magnitude cap {MAX_WEIGHT:g}; rescale the "
                "fusion weights instead of overflowing the sum"
            )
        if self.weight < 0:
            raise AblationError(
                f"channel {self.name}: weight {self.weight} is negative; "
                "an inverted channel must be transformed upstream, "
                "not hidden in a fusion weight"
            )


@dataclass(frozen=True)
class Candidate:
    candidate_id: str
    grade: float
    # (channel name, recorded score) pairs, sorted by channel name.
    scores: tuple[tuple[str, float], ...]

    def __post_init__(self) -> None:
        _check_name(self.candidate_id, "candidate_id")
        _check_number(self.grade, f"candidate {self.candidate_id} grade")
        if not 0.0 <= self.grade <= MAX_GRADE:
            raise AblationError(
                f"candidate {self.candidate_id}: grade {self.grade} "
                f"outside [0, {MAX_GRADE:g}]"
            )
        names = [name for name, _ in self.scores]
        if len(set(names)) != len(names):
            raise AblationError(
                f"candidate {self.candidate_id}: duplicate channel score"
            )
        for name, score in self.scores:
            _check_name(name, "score channel name")
            _check_number(
                score, f"candidate {self.candidate_id} channel {name} score"
            )
            if abs(score) > MAX_ABS_SCORE:
                raise AblationError(
                    f"candidate {self.candidate_id} channel {name}: "
                    f"score {score} exceeds the magnitude cap "
                    f"{MAX_ABS_SCORE:g}; normalize the channel scale "
                    "instead of overflowing the fused sum"
                )

    def score(self, channel: str) -> float:
        for name, value in self.scores:
            if name == channel:
                return value
        raise AblationError(
            f"candidate {self.candidate_id} has no score for "
            f"channel {channel}"
        )


@dataclass(frozen=True)
class Query:
    query_id: str
    candidates: tuple[Candidate, ...]

    def __post_init__(self) -> None:
        _check_name(self.query_id, "query_id")
        if len(self.candidates) < 2:
            raise AblationError(
                f"query {self.query_id}: at least two candidates are "
                "needed for a ranking to mean anything"
            )
        ids = [c.candidate_id for c in self.candidates]
        if len(set(ids)) != len(ids):
            raise AblationError(
                f"query {self.query_id}: duplicate candidate_id"
            )


@dataclass(frozen=True)
class Case:
    name: str
    k: int
    epsilon: float
    channels: tuple[Channel, ...]
    queries: tuple[Query, ...]
    reported_fused_ndcg: float | None = None

    def __post_init__(self) -> None:
        _check_name(self.name, "case name")
        if isinstance(self.k, bool) or not isinstance(self.k, int) or self.k < 1:
            raise AblationError("k must be a positive integer")
        _check_number(self.epsilon, "epsilon")
        if not VALUE_TOLERANCE < self.epsilon < 1.0:
            raise AblationError(
                f"epsilon {self.epsilon} must be in "
                f"({VALUE_TOLERANCE:g}, 1); below the recompute "
                "tolerance a live/dead distinction is float noise, "
                "and epsilon is the smallest nDCG degradation that "
                "counts as a channel being alive"
            )
        if len(self.channels) < 2:
            raise AblationError(
                "a fused system has at least two channels; a single "
                "channel has nothing to hide behind"
            )
        if len(self.channels) > MAX_CHANNELS:
            raise AblationError(
                f"{len(self.channels)} channels exceeds the exact "
                f"Shapley cap of {MAX_CHANNELS}; refusing to sample "
                "and call the attribution exact"
            )
        names = [c.name for c in self.channels]
        if len(set(names)) != len(names):
            raise AblationError("duplicate channel name")
        query_ids = [q.query_id for q in self.queries]
        if len(set(query_ids)) != len(query_ids):
            raise AblationError("duplicate query_id")
        if len(self.queries) > MAX_QUERIES:
            raise AblationError(
                f"{len(self.queries)} queries exceeds the cap "
                f"{MAX_QUERIES}; split the case"
            )
        total_candidates = sum(len(q.candidates) for q in self.queries)
        if total_candidates > MAX_TOTAL_CANDIDATES:
            raise AblationError(
                f"{total_candidates} candidate rows exceeds the cap "
                f"{MAX_TOTAL_CANDIDATES}; split the case"
            )
        expected = set(names)
        for query in self.queries:
            for candidate in query.candidates:
                scored = {name for name, _ in candidate.scores}
                if scored != expected:
                    raise AblationError(
                        f"query {query.query_id} candidate "
                        f"{candidate.candidate_id}: scored channels "
                        f"{sorted(scored)} do not match declared "
                        f"channels {sorted(expected)}; a channel "
                        "missing from the recording cannot be ablated"
                    )
        if self.reported_fused_ndcg is not None:
            _check_number(self.reported_fused_ndcg, "reported_fused_ndcg")
            if not 0.0 <= self.reported_fused_ndcg <= 1.0:
                raise AblationError("reported_fused_ndcg outside [0, 1]")


@dataclass(frozen=True)
class ChannelReport:
    name: str
    weight: float
    declared_backup: bool
    ablated_ndcg: float
    marginal: float
    solo_ndcg: float
    shapley: float
    # Best marginal under a single other channel's failure: the
    # failover-effectiveness measure a declared backup must pass.
    backup_effective_marginal: float
    classification: ChannelClass
    constant: bool
    per_query_marginal: tuple[float, ...]

    @property
    def queries_helped(self) -> int:
        return sum(1 for m in self.per_query_marginal if m > 1e-12)

    @property
    def queries_hurt(self) -> int:
        return sum(1 for m in self.per_query_marginal if m < -1e-12)

    def to_dict(self) -> dict[str, object]:
        return {
            "channel": self.name,
            "weight": self.weight,
            "declared_backup": self.declared_backup,
            "ablated_ndcg": self.ablated_ndcg,
            "marginal": self.marginal,
            "solo_ndcg": self.solo_ndcg,
            "shapley": self.shapley,
            "backup_effective_marginal": self.backup_effective_marginal,
            "classification": self.classification.value,
            "constant": self.constant,
            "per_query_marginal": list(self.per_query_marginal),
            "queries_helped": self.queries_helped,
            "queries_hurt": self.queries_hurt,
        }


@dataclass(frozen=True)
class Finding:
    kind: FindingKind
    detail: str

    def to_dict(self) -> dict[str, str]:
        return {"kind": self.kind.value, "detail": self.detail}


@dataclass(frozen=True)
class Report:
    case: str
    verdict: Verdict
    findings: tuple[Finding, ...]
    checks: int
    k: int
    epsilon: float
    queries: int
    fused_ndcg: float | None
    empty_ndcg: float | None
    channels: tuple[ChannelReport, ...]

    @property
    def violation_rate(self) -> float:
        if self.checks == 0:
            return 0.0
        return len(self.findings) / self.checks

    def to_dict(self) -> dict[str, object]:
        return {
            "case": self.case,
            "verdict": self.verdict.value,
            "findings": [f.to_dict() for f in self.findings],
            "checks": self.checks,
            "k": self.k,
            "epsilon": self.epsilon,
            "queries": self.queries,
            "fused_ndcg": self.fused_ndcg,
            "empty_ndcg": self.empty_ndcg,
            "channels": [c.to_dict() for c in self.channels],
            "violation_rate": self.violation_rate,
        }


def _query_ndcg(case: Case, query: Query, active: frozenset[str]) -> float:
    """Expected nDCG@k of one query, active channels fused.

    Ties contribute their mean gain at every rank the tied group
    could occupy under uniform tie-breaking, so the value depends
    on channel signal only: never on candidate ids, input order,
    or set iteration order. The fused sum runs in declared channel
    order with math.fsum, so cancellation cannot flip a ranking
    between processes.
    """
    scored: list[tuple[float, float]] = []
    for cand in query.candidates:
        fused = math.fsum(
            channel.weight * cand.score(channel.name)
            for channel in case.channels
            if channel.name in active
        )
        if not math.isfinite(fused):
            raise AblationError(
                f"query {query.query_id} candidate "
                f"{cand.candidate_id}: fused score is not finite"
            )
        scored.append((fused, math.pow(2.0, cand.grade) - 1.0))
    scored.sort(key=lambda item: -item[0])
    ideal = sorted((c.grade for c in query.candidates), reverse=True)[: case.k]
    idcg = math.fsum(
        (math.pow(2.0, grade) - 1.0) / math.log2(rank + 1)
        for rank, grade in enumerate(ideal, start=1)
    )
    if idcg == 0.0:
        raise AblationError(
            f"query {query.query_id}: no relevant candidate; nDCG undefined"
        )
    dcg = 0.0
    rank = 1
    index = 0
    while index < len(scored) and rank <= case.k:
        end = index
        while end < len(scored) and scored[end][0] == scored[index][0]:
            end += 1
        group = scored[index:end]
        mean_gain = math.fsum(gain for _, gain in group) / len(group)
        dcg += mean_gain * math.fsum(
            1.0 / math.log2(r + 1)
            for r in range(rank, min(rank + len(group), case.k + 1))
        )
        rank += len(group)
        index = end
    return dcg / idcg


def subset_ndcg(case: Case, active: frozenset[str]) -> float:
    """Mean nDCG@k over queries with the given channels active.

    Queries with no relevant candidate are undefined and raise;
    audit_case turns their presence into a named finding instead of
    silently dropping them from the mean.
    """
    unknown = active - {c.name for c in case.channels}
    if unknown:
        raise AblationError(f"unknown channels in subset: {sorted(unknown)}")
    scored = [
        q for q in case.queries if any(c.grade > 0 for c in q.candidates)
    ]
    if not scored:
        raise AblationError("no query has a relevant candidate")
    total = math.fsum(_query_ndcg(case, q, active) for q in scored)
    return total / len(scored)


def _shapley(
    names: tuple[str, ...], values: dict[frozenset[str], float]
) -> dict[str, float]:
    n = len(names)
    result: dict[str, float] = {}
    for name in names:
        others = tuple(other for other in names if other != name)
        total = 0.0
        for size in range(n):
            weight = (
                math.factorial(size)
                * math.factorial(n - size - 1)
                / math.factorial(n)
            )
            for subset in combinations(others, size):
                base = frozenset(subset)
                total += weight * (values[base | {name}] - values[base])
        result[name] = total
    return result


def _is_constant(case: Case, channel: str) -> bool:
    """True when the channel scores every candidate alike per query.

    A per-query constant adds the same weighted amount to every
    candidate, so it cannot move any ranking: dead by construction,
    whatever its values look like in aggregate.
    """
    for query in case.queries:
        scores = {cand.score(channel) for cand in query.candidates}
        if len(scores) > 1:
            return False
    return True


def audit_case(case: Case) -> Report:
    findings: list[Finding] = []
    checks = 0

    def check(condition: bool, kind: FindingKind, detail: str) -> None:
        nonlocal checks
        checks += 1
        if not condition:
            findings.append(Finding(kind=kind, detail=detail))

    names = tuple(c.name for c in case.channels)
    relevant_queries = [
        q for q in case.queries if any(c.grade > 0 for c in q.candidates)
    ]
    zero_relevant = [
        q.query_id
        for q in case.queries
        if not any(c.grade > 0 for c in q.candidates)
    ]
    check(
        bool(relevant_queries),
        FindingKind.NO_RELEVANT_ITEMS,
        "no query has a relevant candidate; nDCG is undefined and "
        "no channel attribution can be measured",
    )
    check(
        len(case.queries) >= MIN_QUERIES,
        FindingKind.TOO_FEW_QUERIES,
        f"{len(case.queries)} queries is below the minimum "
        f"{MIN_QUERIES}; a marginal on so few queries is an "
        "anecdote, not a channel property",
    )
    check(
        not zero_relevant,
        FindingKind.ZERO_RELEVANT_QUERIES_EXCLUDED,
        f"queries {zero_relevant} have no relevant candidate and "
        "would be silently excluded from every mean; split the "
        "case or drop those queries explicitly",
    )
    longest = max((len(q.candidates) for q in case.queries), default=0)
    check(
        case.k <= longest,
        FindingKind.K_BEYOND_CANDIDATES,
        f"k={case.k} sits past the longest candidate list "
        f"({longest}); the cutoff cannot bind, so the declared "
        "nDCG@k is not what was measured",
    )

    fused: float | None = None
    empty: float | None = None
    channel_reports: list[ChannelReport] = []
    if relevant_queries:
        # Every subset exactly once: fused, ablated, solo, empty,
        # and the Shapley coalitions all read from this table.
        values: dict[frozenset[str], float] = {}
        for size in range(len(names) + 1):
            for subset in combinations(names, size):
                key = frozenset(subset)
                values[key] = subset_ndcg(case, key)
        full = frozenset(names)
        fused = values[full]
        empty = values[frozenset()]
        shapley = _shapley(names, values)

        check(
            fused - empty > case.epsilon,
            FindingKind.FUSED_BELOW_RANDOM_BASELINE,
            f"fused nDCG@{case.k} {fused:.6f} does not beat the "
            f"random-ranking baseline {empty:.6f} by more than "
            f"epsilon {case.epsilon:g}; no channel attribution can "
            "certify a fusion that ranks at or below chance",
        )
        if case.reported_fused_ndcg is not None:
            check(
                abs(fused - case.reported_fused_ndcg) <= VALUE_TOLERANCE,
                FindingKind.REPORTED_VALUE_MISMATCH,
                f"reported fused nDCG@{case.k} "
                f"{case.reported_fused_ndcg:.6f} but the recorded "
                f"scores recompute to {fused:.6f}",
            )

        for channel in case.channels:
            ablated = values[full - {channel.name}]
            marginal = fused - ablated
            solo = values[frozenset({channel.name})]
            phi = shapley[channel.name]
            backup_effective = max(
                values[full - {other}]
                - values[full - {other, channel.name}]
                for other in names
                if other != channel.name
            )
            constant = _is_constant(case, channel.name)
            if marginal < -case.epsilon:
                classification = ChannelClass.HARMFUL
            elif marginal > case.epsilon:
                classification = ChannelClass.LIVE
            elif phi > case.epsilon:
                classification = ChannelClass.REDUNDANT
            else:
                classification = ChannelClass.DEAD
            per_query = tuple(
                _query_ndcg(case, q, full)
                - _query_ndcg(case, q, full - {channel.name})
                for q in relevant_queries
            )
            channel_reports.append(
                ChannelReport(
                    name=channel.name,
                    weight=channel.weight,
                    declared_backup=channel.declared_backup,
                    ablated_ndcg=ablated,
                    marginal=marginal,
                    solo_ndcg=solo,
                    shapley=phi,
                    backup_effective_marginal=backup_effective,
                    classification=classification,
                    constant=constant,
                    per_query_marginal=per_query,
                )
            )
            attribution = (
                f"{channel.name} channel contributed {marginal:.6f} "
                f"(marginal), shapley {phi:.6f}, solo nDCG@{case.k} "
                f"{solo:.6f}, ablated fused {ablated:.6f} vs fused "
                f"{fused:.6f}, epsilon {case.epsilon:g}"
            )
            if channel.weight == 0.0:
                check(
                    False,
                    FindingKind.ZERO_WEIGHT_CHANNEL,
                    f"{attribution}: weight is zero, so the channel "
                    "is dead by construction while still listed as "
                    "part of the fused system",
                )
            elif classification is ChannelClass.DEAD:
                suffix = (
                    "; scores are constant within every query, so it "
                    "cannot move any ranking"
                    if constant
                    else ""
                )
                check(
                    False,
                    FindingKind.DEAD_CHANNEL,
                    f"{attribution}, dead: ablating it does not "
                    f"degrade the fused score by more than epsilon "
                    f"and it earns no net credit in any coalition{suffix}",
                )
            elif classification is ChannelClass.HARMFUL:
                check(
                    False,
                    FindingKind.HARMFUL_CHANNEL,
                    f"{attribution}, harmful: ablating it improves "
                    "the fused score by more than epsilon; fusion "
                    "is paying to be hurt",
                )
            elif classification is ChannelClass.REDUNDANT:
                if not channel.declared_backup:
                    check(
                        False,
                        FindingKind.REDUNDANT_CHANNEL_UNDECLARED,
                        f"{attribution}, redundant: ablating it alone "
                        "changes nothing because another channel covers "
                        "it, yet it carries real signal; declare it an "
                        "intentional backup or remove it, an undeclared "
                        "redundant channel is one the eval cannot see",
                    )
                else:
                    check(
                        backup_effective > case.epsilon,
                        FindingKind.REDUNDANT_BACKUP_INEFFECTIVE,
                        f"{attribution}, redundant declared backup "
                        f"but ineffective: best marginal under a "
                        f"single other channel's failure is "
                        f"{backup_effective:.6f}, at or below epsilon; "
                        "solo credit does not prove failover when the "
                        "channel's weight or scale can never express "
                        "itself in the served fusion",
                    )
            else:
                check(True, FindingKind.DEAD_CHANNEL, attribution)

    unknown_kinds = {
        FindingKind.NO_RELEVANT_ITEMS,
        FindingKind.TOO_FEW_QUERIES,
    }
    if any(f.kind in unknown_kinds for f in findings):
        verdict = Verdict.UNKNOWN
    elif findings:
        verdict = Verdict.FAIL
    else:
        verdict = Verdict.PASS
    return Report(
        case=case.name,
        verdict=verdict,
        findings=tuple(findings),
        checks=checks,
        k=case.k,
        epsilon=case.epsilon,
        queries=len(case.queries),
        fused_ndcg=fused,
        empty_ndcg=empty,
        channels=tuple(channel_reports),
    )


def _require_keys(obj: dict[str, object], keys: set[str], where: str) -> None:
    if set(obj) != keys:
        raise AblationError(
            f"{where}: keys {sorted(obj)} do not match {sorted(keys)}"
        )


def _as_str(value: object, where: str) -> str:
    if not isinstance(value, str) or not value:
        raise AblationError(f"{where} must be a non-empty string")
    return value


def _as_number(value: object, where: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise AblationError(f"{where} must be a number")
    try:
        return float(value)
    except OverflowError as exc:
        raise AblationError(f"{where} is too large to represent") from exc


def _no_duplicate_keys(pairs: list[tuple[str, object]]) -> dict[str, object]:
    obj: dict[str, object] = {}
    for key, value in pairs:
        if key in obj:
            raise AblationError(f"duplicate JSON key {key!r}")
        obj[key] = value
    return obj


def case_from_json(text: str) -> Case:
    try:
        raw = json.loads(text, object_pairs_hook=_no_duplicate_keys)
    except json.JSONDecodeError as exc:
        raise AblationError(f"invalid JSON: {exc}") from exc
    if not isinstance(raw, dict):
        raise AblationError("case must be a JSON object")
    keys = set(raw)
    base = {"name", "k", "epsilon", "channels", "queries"}
    if keys not in (base, base | {"reported_fused_ndcg"}):
        raise AblationError(
            f"case keys {sorted(keys)} do not match the schema"
        )
    raw_channels = raw["channels"]
    if not isinstance(raw_channels, list):
        raise AblationError("channels must be a list")
    channels: list[Channel] = []
    for entry in raw_channels:
        if not isinstance(entry, dict):
            raise AblationError("each channel must be an object")
        entry_keys = set(entry)
        if entry_keys not in (
            {"name", "weight"},
            {"name", "weight", "declared_backup"},
        ):
            raise AblationError(
                f"channel keys {sorted(entry_keys)} do not match "
                "the schema"
            )
        backup = entry.get("declared_backup", False)
        if not isinstance(backup, bool):
            raise AblationError("declared_backup must be a boolean")
        channels.append(
            Channel(
                name=_as_str(entry["name"], "channel name"),
                weight=_as_number(entry["weight"], "channel weight"),
                declared_backup=backup,
            )
        )
    raw_queries = raw["queries"]
    if not isinstance(raw_queries, list):
        raise AblationError("queries must be a list")
    queries: list[Query] = []
    for entry in raw_queries:
        if not isinstance(entry, dict):
            raise AblationError("each query must be an object")
        _require_keys(entry, {"query_id", "candidates"}, "query")
        raw_candidates = entry["candidates"]
        if not isinstance(raw_candidates, list):
            raise AblationError("candidates must be a list")
        candidates: list[Candidate] = []
        for cand in raw_candidates:
            if not isinstance(cand, dict):
                raise AblationError("each candidate must be an object")
            _require_keys(
                cand, {"candidate_id", "grade", "scores"}, "candidate"
            )
            raw_scores = cand["scores"]
            if not isinstance(raw_scores, dict):
                raise AblationError("scores must be an object")
            scores = tuple(
                sorted(
                    (
                        _as_str(name, "score channel name"),
                        _as_number(value, f"score for channel {name}"),
                    )
                    for name, value in raw_scores.items()
                )
            )
            candidates.append(
                Candidate(
                    candidate_id=_as_str(
                        cand["candidate_id"], "candidate_id"
                    ),
                    grade=_as_number(cand["grade"], "candidate grade"),
                    scores=scores,
                )
            )
        queries.append(
            Query(
                query_id=_as_str(entry["query_id"], "query_id"),
                candidates=tuple(candidates),
            )
        )
    k = raw["k"]
    if isinstance(k, bool) or not isinstance(k, int):
        raise AblationError("k must be an integer")
    reported = raw.get("reported_fused_ndcg")
    return Case(
        name=_as_str(raw["name"], "name"),
        k=k,
        epsilon=_as_number(raw["epsilon"], "epsilon"),
        channels=tuple(channels),
        queries=tuple(queries),
        reported_fused_ndcg=(
            _as_number(reported, "reported_fused_ndcg")
            if reported is not None
            else None
        ),
    )


def render_summary(report: Report) -> str:
    fused = (
        f"{report.fused_ndcg:.6f}" if report.fused_ndcg is not None else "none"
    )
    empty = (
        f"{report.empty_ndcg:.6f}" if report.empty_ndcg is not None else "none"
    )
    lines = [
        f"fused-channel-ablation verdict: {report.verdict.value}",
        (
            f"  CASE name={report.case} checks={report.checks} "
            f"findings={len(report.findings)} queries={report.queries} "
            f"k={report.k} epsilon={report.epsilon:g} "
            f"fused_ndcg={fused} empty_ndcg={empty}"
        ),
    ]
    for channel in report.channels:
        lines.append(
            f"  CHANNEL name={channel.name} "
            f"class={channel.classification.value} "
            f"marginal={channel.marginal:.6f} "
            f"shapley={channel.shapley:.6f} "
            f"backup_effective={channel.backup_effective_marginal:.6f} "
            f"solo_ndcg={channel.solo_ndcg:.6f} "
            f"ablated_ndcg={channel.ablated_ndcg:.6f} "
            f"weight={channel.weight:g} "
            f"declared_backup={channel.declared_backup} "
            f"constant={channel.constant} "
            f"helped={channel.queries_helped} "
            f"hurt={channel.queries_hurt}"
        )
    for finding in report.findings:
        lines.append(f"  FINDING kind={finding.kind.value} {finding.detail}")
    return "\n".join(lines)
