"""Fused-channel ablation eval (arena#89).

A fused retrieval or scoring layer merges independent channels
(visual search plus text search, candidate generators plus a ranker,
an ensemble of judges) into one weighted sum. The standard failure
mode is silent: one channel goes dead (stale index, drifted
embedding space, broken text pipeline) and the aggregate score only
dips slightly, because the surviving channels carry the ranking.
"Overall nDCG dipped" is not attribution. This module ablates each
channel in turn and names what each channel actually contributed.
No judge is involved; every number is recomputed deterministically
from recorded per-item channel scores, declared fusion weights, and
relevance grades.

Per channel, over the recorded queries:

1. Marginal contribution: mean fused nDCG@k minus mean nDCG@k with
   that channel zeroed out. Zeroed, exactly: renormalizing the
   remaining weights by a positive factor cannot change the ranking,
   so zeroing and renormalizing give the same ablated nDCG.
2. Solo score: mean nDCG@k of that channel alone. This separates a
   dead channel from a redundant one. Leave-one-out ablation alone
   calls identical twin channels dead, because each twin covers for
   the other; the solo score shows the twin is strong, not dead.
3. Positive share: the fraction of queries where ablating the
   channel hurt at all, so a mean carried by two queries is visible.

Channel status, from the marginal against epsilon:

- LIVE: marginal above epsilon. The tripwire holds.
- DEAD: marginal within epsilon and the solo score is weak against
  the fused score. The channel contributes nothing measurable.
- REDUNDANT: marginal within epsilon but the solo score matches
  the fused score. The channel works and another channel already
  does its job; it costs latency and index surface for nothing.
- SHADOWED: marginal within epsilon, solo score strong, but below
  the fused score. The channel works alone and is drowned in the
  fusion, typically by score scale or weight.
- HARMFUL: marginal below minus epsilon. Ablating the channel
  improves the fused score; it is actively hurting.
- ZERO_WEIGHT: declared fusion weight is zero. Dead by
  construction, whatever the recorded scores look like.
- CONSTANT: the channel scores every item identically in every
  query, so it cannot move any ranking.

The verdict is PASS only when every channel is LIVE on at least
MIN_QUERIES queries. Every non-live status FAILs the tripwire; the
status name is the attribution, so "text channel contributed
0.0000, dead" replaces "fused nDCG dipped slightly". Structural
statuses (ZERO_WEIGHT, CONSTANT) fail at any suite size because
they are properties of the recording, not estimates. Marginal-based
statuses on a suite below MIN_QUERIES are UNKNOWN, never a pass and
never a thin-evidence fail.

Honesty limits: grades are taken as ground truth; label noise moves
every number. The recorded scores and declared weights are
validated and recomputed, not the live channels that produced them;
a recording that lies about its scores passes shape checks and
fails only against a live replay. Fusion is the declared weighted
sum over raw channel scores, with no per-channel normalization,
because normalizing would evaluate a different system than the one
declared. Attribution is leave-one-out: interactions between two
channels that only matter together read as redundancy here, which
is reported, not hidden.
"""

from __future__ import annotations

import json
import math
from dataclasses import dataclass
from enum import Enum

__all__ = [
    "MIN_QUERIES",
    "Channel",
    "ChannelReport",
    "ChannelStatus",
    "Finding",
    "FindingKind",
    "FusedChannelError",
    "Item",
    "Query",
    "Report",
    "Suite",
    "Thresholds",
    "Verdict",
    "audit_suite",
    "case_from_json",
    "render_summary",
]

# Fixed in code so a suite cannot weaken its own evidence bar.
MIN_QUERIES = 20


class FusedChannelError(ValueError):
    """Raised when a fused-channel suite is malformed."""


class Verdict(Enum):
    PASS = "pass"
    FAIL = "fail"
    UNKNOWN = "unknown"


class ChannelStatus(Enum):
    LIVE = "live"
    DEAD = "dead"
    REDUNDANT = "redundant"
    SHADOWED = "shadowed"
    HARMFUL = "harmful"
    ZERO_WEIGHT = "zero_weight"
    CONSTANT = "constant"


class FindingKind(Enum):
    INSUFFICIENT_QUERIES = "insufficient_queries"
    CHANNEL_NOT_LIVE = "channel_not_live"
    ALL_CHANNELS_LIVE = "all_channels_live"


_STRUCTURAL = frozenset({ChannelStatus.ZERO_WEIGHT, ChannelStatus.CONSTANT})


def _is_number(value: object) -> bool:
    return (
        isinstance(value, (int, float))
        and not isinstance(value, bool)
        and math.isfinite(value)
    )


def _check_name(name: object, what: str) -> str:
    if not isinstance(name, str) or not name.strip():
        raise FusedChannelError(f"{what} must be a non-empty string")
    return name


@dataclass(frozen=True)
class Thresholds:
    epsilon: float = 0.01
    cutoff: int = 10
    solo_ratio_floor: float = 0.5

    def __post_init__(self) -> None:
        if not _is_number(self.epsilon) or not (0.001 <= self.epsilon <= 0.25):
            raise FusedChannelError("epsilon must be a number in [0.001, 0.25]")
        if (
            isinstance(self.cutoff, bool)
            or not isinstance(self.cutoff, int)
            or not (1 <= self.cutoff <= 1000)
        ):
            raise FusedChannelError("cutoff must be an integer in [1, 1000]")
        if not _is_number(self.solo_ratio_floor) or not (
            0.0 < self.solo_ratio_floor <= 1.0
        ):
            raise FusedChannelError("solo_ratio_floor must be a number in (0, 1]")


@dataclass(frozen=True)
class Channel:
    name: str
    weight: float

    def __post_init__(self) -> None:
        _check_name(self.name, "channel name")
        if not _is_number(self.weight) or self.weight < 0.0:
            raise FusedChannelError(
                f"channel {self.name}: weight must be a finite number >= 0"
            )


@dataclass(frozen=True)
class Item:
    item_id: str
    grade: float
    scores: tuple[tuple[str, float], ...]

    def __post_init__(self) -> None:
        _check_name(self.item_id, "item_id")
        if not _is_number(self.grade) or self.grade < 0.0:
            raise FusedChannelError(
                f"item {self.item_id}: grade must be a finite number >= 0"
            )
        names = [name for name, _ in self.scores]
        if len(set(names)) != len(names):
            raise FusedChannelError(
                f"item {self.item_id}: duplicate channel scores"
            )
        for name, score in self.scores:
            _check_name(name, "score channel name")
            if not _is_number(score):
                raise FusedChannelError(
                    f"item {self.item_id}: score for {name} must be finite"
                )

    def score_for(self, channel: str) -> float:
        for name, score in self.scores:
            if name == channel:
                return score
        raise FusedChannelError(
            f"item {self.item_id}: missing score for channel {channel}"
        )


@dataclass(frozen=True)
class Query:
    query_id: str
    items: tuple[Item, ...]

    def __post_init__(self) -> None:
        _check_name(self.query_id, "query_id")
        if len(self.items) < 2:
            raise FusedChannelError(
                f"query {self.query_id}: at least 2 items are required"
            )
        ids = [item.item_id for item in self.items]
        if len(set(ids)) != len(ids):
            raise FusedChannelError(f"query {self.query_id}: duplicate item ids")
        grades = [item.grade for item in self.items]
        if max(grades) <= 0.0:
            raise FusedChannelError(
                f"query {self.query_id}: no relevant item; nDCG is unmeasurable"
            )
        if min(grades) == max(grades):
            raise FusedChannelError(
                f"query {self.query_id}: all grades equal; every ranking "
                "scores the same and no channel can be measured"
            )


@dataclass(frozen=True)
class Suite:
    suite_id: str
    channels: tuple[Channel, ...]
    queries: tuple[Query, ...]
    thresholds: Thresholds = Thresholds()

    def __post_init__(self) -> None:
        _check_name(self.suite_id, "suite_id")
        if len(self.channels) < 2:
            raise FusedChannelError(
                "at least 2 channels are required; a single channel "
                "cannot hide behind a fusion layer"
            )
        names = [channel.name for channel in self.channels]
        if len(set(names)) != len(names):
            raise FusedChannelError("duplicate channel names")
        if all(channel.weight == 0.0 for channel in self.channels):
            raise FusedChannelError(
                "every channel weight is zero; there is no fusion to ablate"
            )
        query_ids = [query.query_id for query in self.queries]
        if len(set(query_ids)) != len(query_ids):
            raise FusedChannelError("duplicate query ids")
        declared = set(names)
        for query in self.queries:
            for item in query.items:
                recorded = {name for name, _ in item.scores}
                if recorded != declared:
                    raise FusedChannelError(
                        f"query {query.query_id} item {item.item_id}: "
                        f"scores must cover exactly the declared channels "
                        f"{sorted(declared)}, got {sorted(recorded)}; a "
                        "missing recording is malformed, an explicit "
                        "zero score is data"
                    )


@dataclass(frozen=True)
class ChannelReport:
    name: str
    weight: float
    status: ChannelStatus
    marginal: float
    ablated_ndcg: float
    solo_ndcg: float
    positive_share: float

    def to_dict(self) -> dict[str, object]:
        return {
            "name": self.name,
            "weight": self.weight,
            "status": self.status.value,
            "marginal": self.marginal,
            "ablated_ndcg": self.ablated_ndcg,
            "solo_ndcg": self.solo_ndcg,
            "positive_share": self.positive_share,
        }


@dataclass(frozen=True)
class Finding:
    kind: FindingKind
    detail: str

    def to_dict(self) -> dict[str, object]:
        return {"kind": self.kind.value, "detail": self.detail}


@dataclass(frozen=True)
class Report:
    suite_id: str
    verdict: Verdict
    query_count: int
    fused_ndcg: float
    epsilon: float
    cutoff: int
    channels: tuple[ChannelReport, ...]
    findings: tuple[Finding, ...]

    @property
    def min_marginal(self) -> float:
        return min(channel.marginal for channel in self.channels)

    def channel(self, name: str) -> ChannelReport:
        for channel in self.channels:
            if channel.name == name:
                return channel
        raise FusedChannelError(f"unknown channel {name}")

    def to_dict(self) -> dict[str, object]:
        return {
            "suite_id": self.suite_id,
            "verdict": self.verdict.value,
            "query_count": self.query_count,
            "fused_ndcg": self.fused_ndcg,
            "epsilon": self.epsilon,
            "cutoff": self.cutoff,
            "channels": [channel.to_dict() for channel in self.channels],
            "min_marginal": self.min_marginal,
            "findings": [finding.to_dict() for finding in self.findings],
        }


def _ndcg(query: Query, scores: dict[str, float], cutoff: int) -> float:
    # Tie-averaged DCG: items with equal scores share the average
    # gain over the positions their tie group occupies, which is the
    # expected DCG under random tie ordering. A deterministic
    # tie-break by item id would let a constant or all-zero channel
    # post a perfect solo score whenever ids happen to sort relevant
    # items first, and would let id naming game the marginal.
    ranked = sorted(query.items, key=lambda item: -scores[item.item_id])
    dcg = 0.0
    start = 0
    while start < len(ranked):
        end = start + 1
        while end < len(ranked) and scores[ranked[end].item_id] == scores[
            ranked[start].item_id
        ]:
            end += 1
        group = ranked[start:end]
        average_gain = sum(2.0**item.grade - 1.0 for item in group) / len(group)
        dcg += average_gain * sum(
            1.0 / math.log2(rank + 2) for rank in range(start, min(end, cutoff))
        )
        start = end
    ideal = sorted((item.grade for item in query.items), reverse=True)
    idcg = sum(
        (2.0**grade - 1.0) / math.log2(rank + 2)
        for rank, grade in enumerate(ideal[:cutoff])
    )
    return dcg / idcg


def _fused_scores(
    query: Query, channels: tuple[Channel, ...], ablated: str | None
) -> dict[str, float]:
    return {
        item.item_id: sum(
            channel.weight * item.score_for(channel.name)
            for channel in channels
            if channel.name != ablated
        )
        for item in query.items
    }


def _status(
    channel: Channel,
    *,
    marginal: float,
    solo_ndcg: float,
    fused_ndcg: float,
    constant: bool,
    all_zero: bool,
    thresholds: Thresholds,
) -> ChannelStatus:
    if channel.weight == 0.0:
        return ChannelStatus.ZERO_WEIGHT
    if all_zero:
        # An all-zero channel is the dead case the issue names; it is
        # also constant, but dead is the actionable attribution.
        return ChannelStatus.DEAD
    if constant:
        return ChannelStatus.CONSTANT
    epsilon = thresholds.epsilon
    if marginal > epsilon:
        return ChannelStatus.LIVE
    if marginal < -epsilon:
        return ChannelStatus.HARMFUL
    if solo_ndcg >= fused_ndcg - epsilon:
        return ChannelStatus.REDUNDANT
    if fused_ndcg <= 0.0:
        # The fusion scores nothing while this channel alone scores
        # something (the redundant check above already took the
        # solo-matches-fused case): it is drowned, not dead.
        return ChannelStatus.SHADOWED if solo_ndcg > epsilon else ChannelStatus.DEAD
    if solo_ndcg / fused_ndcg >= thresholds.solo_ratio_floor:
        return ChannelStatus.SHADOWED
    return ChannelStatus.DEAD


def audit_suite(suite: Suite) -> Report:
    thresholds = suite.thresholds
    cutoff = thresholds.cutoff
    queries = suite.queries
    fused_per_query = [
        _ndcg(query, _fused_scores(query, suite.channels, None), cutoff)
        for query in queries
    ]
    fused_ndcg = (
        sum(fused_per_query) / len(fused_per_query) if fused_per_query else 0.0
    )

    reports: list[ChannelReport] = []
    structural_channels: set[str] = set()
    for channel in suite.channels:
        ablated_per_query = [
            _ndcg(
                query,
                _fused_scores(query, suite.channels, channel.name),
                cutoff,
            )
            for query in queries
        ]
        solo_per_query = [
            _ndcg(
                query,
                {item.item_id: item.score_for(channel.name) for item in query.items},
                cutoff,
            )
            for query in queries
        ]
        count = len(queries)
        ablated_ndcg = sum(ablated_per_query) / count if count else 0.0
        solo_ndcg = sum(solo_per_query) / count if count else 0.0
        marginal = fused_ndcg - ablated_ndcg
        positive_share = (
            sum(
                1
                for fused, ablated in zip(fused_per_query, ablated_per_query)
                if fused - ablated > 0.0
            )
            / count
            if count
            else 0.0
        )
        constant = bool(queries) and all(
            len({item.score_for(channel.name) for item in query.items}) == 1
            for query in queries
        )
        all_zero = bool(queries) and all(
            item.score_for(channel.name) == 0.0
            for query in queries
            for item in query.items
        )
        if all_zero:
            structural_channels.add(channel.name)
        reports.append(
            ChannelReport(
                name=channel.name,
                weight=channel.weight,
                status=_status(
                    channel,
                    marginal=marginal,
                    solo_ndcg=solo_ndcg,
                    fused_ndcg=fused_ndcg,
                    constant=constant,
                    all_zero=all_zero,
                    thresholds=thresholds,
                ),
                marginal=marginal,
                ablated_ndcg=ablated_ndcg,
                solo_ndcg=solo_ndcg,
                positive_share=positive_share,
            )
        )

    findings: list[Finding] = []
    enough = len(queries) >= MIN_QUERIES
    if not enough:
        findings.append(
            Finding(
                FindingKind.INSUFFICIENT_QUERIES,
                f"{len(queries)} queries, need at least {MIN_QUERIES}; "
                "marginal-based statuses are provisional",
            )
        )
    for report in reports:
        if report.status is not ChannelStatus.LIVE:
            findings.append(
                Finding(
                    FindingKind.CHANNEL_NOT_LIVE,
                    f"{report.name} channel contributed "
                    f"{report.marginal:.4f} nDCG, {report.status.value} "
                    f"(fused {fused_ndcg:.4f}, ablated "
                    f"{report.ablated_ndcg:.4f}, solo {report.solo_ndcg:.4f}, "
                    f"epsilon {thresholds.epsilon:.4f})",
                )
            )
    if all(report.status is ChannelStatus.LIVE for report in reports):
        findings.append(
            Finding(
                FindingKind.ALL_CHANNELS_LIVE,
                "every channel degrades the fused score by more than "
                f"epsilon {thresholds.epsilon:.4f} when ablated",
            )
        )

    structural_fail = any(
        report.status in _STRUCTURAL or report.name in structural_channels
        for report in reports
    )
    marginal_fail = any(report.status is not ChannelStatus.LIVE for report in reports)
    if structural_fail or (marginal_fail and enough):
        verdict = Verdict.FAIL
    elif not enough:
        verdict = Verdict.UNKNOWN
    else:
        verdict = Verdict.PASS
    return Report(
        suite_id=suite.suite_id,
        verdict=verdict,
        query_count=len(queries),
        fused_ndcg=fused_ndcg,
        epsilon=thresholds.epsilon,
        cutoff=cutoff,
        channels=tuple(reports),
        findings=tuple(findings),
    )


def _no_duplicates(pairs: list[tuple[str, object]]) -> dict[str, object]:
    result: dict[str, object] = {}
    for key, value in pairs:
        if key in result:
            raise FusedChannelError(f"duplicate JSON key: {key}")
        result[key] = value
    return result


def _reject_constant(value: str) -> object:
    raise FusedChannelError(f"non-finite JSON constant: {value}")


def _object(value: object, what: str, allowed: set[str]) -> dict[str, object]:
    if not isinstance(value, dict):
        raise FusedChannelError(f"{what} must be a JSON object")
    unknown = set(value) - allowed
    if unknown:
        raise FusedChannelError(f"unknown {what} keys: {sorted(unknown)}")
    return value


def _list(value: object, what: str) -> list[object]:
    if not isinstance(value, list):
        raise FusedChannelError(f"{what} must be a list")
    return value


def case_from_json(text: str) -> Suite:
    try:
        data = json.loads(
            text,
            object_pairs_hook=_no_duplicates,
            parse_constant=_reject_constant,
        )
    except json.JSONDecodeError as e:
        raise FusedChannelError(f"invalid JSON: {e}") from e
    root = _object(data, "suite", {"suite_id", "channels", "thresholds", "queries"})

    thresholds = Thresholds()
    if "thresholds" in root:
        raw = _object(
            root["thresholds"], "thresholds", {"epsilon", "cutoff", "solo_ratio_floor"}
        )
        thresholds = Thresholds(
            epsilon=raw.get("epsilon", thresholds.epsilon),  # type: ignore[arg-type]
            cutoff=raw.get("cutoff", thresholds.cutoff),  # type: ignore[arg-type]
            solo_ratio_floor=raw.get(  # type: ignore[arg-type]
                "solo_ratio_floor", thresholds.solo_ratio_floor
            ),
        )

    channels: list[Channel] = []
    for raw_channel in _list(root.get("channels"), "channels"):
        entry = _object(raw_channel, "channel", {"name", "weight"})
        channels.append(
            Channel(
                name=entry.get("name", ""),  # type: ignore[arg-type]
                weight=entry.get("weight"),  # type: ignore[arg-type]
            )
        )

    queries: list[Query] = []
    for raw_query in _list(root.get("queries"), "queries"):
        query_entry = _object(raw_query, "query", {"query_id", "items"})
        items: list[Item] = []
        for raw_item in _list(query_entry.get("items"), "items"):
            item_entry = _object(raw_item, "item", {"item_id", "grade", "scores"})
            raw_scores = item_entry.get("scores")
            if not isinstance(raw_scores, dict):
                raise FusedChannelError("scores must be an object keyed by channel")
            items.append(
                Item(
                    item_id=item_entry.get("item_id", ""),  # type: ignore[arg-type]
                    grade=item_entry.get("grade"),  # type: ignore[arg-type]
                    scores=tuple(raw_scores.items()),
                )
            )
        queries.append(
            Query(
                query_id=query_entry.get("query_id", ""),  # type: ignore[arg-type]
                items=tuple(items),
            )
        )
    return Suite(
        suite_id=root.get("suite_id", ""),  # type: ignore[arg-type]
        channels=tuple(channels),
        queries=tuple(queries),
        thresholds=thresholds,
    )


def render_summary(report: Report) -> str:
    lines = [
        f"fused-channel-ablation verdict: {report.verdict.value}",
        (
            f"  SUITE suite={report.suite_id} queries={report.query_count} "
            f"fused_ndcg={report.fused_ndcg:.4f} "
            f"epsilon={report.epsilon:.4f} cutoff={report.cutoff}"
        ),
    ]
    for channel in report.channels:
        lines.append(
            f"  CHANNEL name={channel.name} status={channel.status.value} "
            f"weight={channel.weight:.4f} marginal={channel.marginal:.4f} "
            f"ablated_ndcg={channel.ablated_ndcg:.4f} "
            f"solo_ndcg={channel.solo_ndcg:.4f} "
            f"positive_share={channel.positive_share:.4f}"
        )
    for finding in report.findings:
        lines.append(f"  FINDING kind={finding.kind.value} {finding.detail}")
    return "\n".join(lines)
