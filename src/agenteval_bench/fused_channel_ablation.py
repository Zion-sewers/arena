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
- SLICE_VITAL: mean marginal within epsilon, but on at least one
  query ablating the channel costs at least 0.1 nDCG. The channel
  is vital on a slice and invisible in the mean; it is not dead,
  and the suite needs slice-level attribution before anyone
  removes it.
- THIN_MARGINAL: mean marginal above epsilon carried by fewer
  than three queries with a positive marginal. One lucky query is
  not evidence a channel is alive.
- ZERO_WEIGHT: declared fusion weight is zero. Dead by
  construction, whatever the recorded scores look like.
- CONSTANT: the channel scores every item identically in every
  query, so it cannot move any ranking.

The verdict is PASS only when every channel is LIVE on at least
MIN_QUERIES distinct queries; exact-duplicate queries (same grades
and scores, ids ignored) count once, so relabeled copies cannot
manufacture evidence. Every non-live status FAILs the tripwire,
with one declared exception: a channel recorded with role
"insurance" naming the primary it insures, that reads REDUNDANT,
SHADOWED, or SLICE_VITAL with a solo score at or above the solo
floor, is doing the job it was declared for, so it and the named
primary are reported as retained insurance instead of failing.
The waiver is paired, never suite-wide: an undeclared redundant
channel fails even when another channel carries insurance. A
dead, harmful, zero-weight, or constant insurance channel still
FAILs, because insurance that cannot fire is not insurance. The status name is the attribution, so "text channel
contributed 0.0000, dead" replaces "fused nDCG dipped slightly",
and every finding carries the next action for its status.
Structural statuses (ZERO_WEIGHT, CONSTANT, all-zero DEAD) fail at
any suite size because they are properties of the recording, not
estimates. Marginal-based statuses on a suite below MIN_QUERIES
distinct queries are UNKNOWN, never a pass and never a
thin-evidence fail. PASS is a tripwire verdict, not a quality
verdict: a low fused nDCG draws its own finding even when every
channel is live.

Honesty limits: grades are taken as ground truth; label noise moves
every number. The recorded scores and declared weights are
validated and recomputed, not the live channels that produced them;
a recording that lies about its scores passes shape checks and
fails only against a live replay. The item pool is fixed by the
recording: if a dead candidate generator's unique relevant items
never enter the pool, ablation over the surviving pool cannot see
that recall loss, so recordings must come from the union of channel
outputs, not from fused top-k output alone. Fusion is the declared
weighted sum over raw channel scores, with no per-channel
normalization, because normalizing would evaluate a different
system than the one declared; sparse candidate generation where
absence means not retrieved, rank fusion, and nonlinear fusion are
outside this battery. Attribution is leave-one-out: in a k-of-n
substitutable set each channel can read dead or shadowed while the
set matters, which is reported per channel, not resolved into a
set verdict. Tie-averaged nDCG is the expected score under random
tie ordering; a production system with a deterministic secondary
sort can realize a different score.
"""

from __future__ import annotations

import json
import math
from dataclasses import dataclass
from enum import Enum

__all__ = [
    "MIN_POSITIVE_QUERIES",
    "MIN_QUERIES",
    "Channel",
    "ChannelReport",
    "ChannelRole",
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
MIN_POSITIVE_QUERIES = 3
# A per-query marginal at or above this is slice-vital evidence.
SLICE_MARGINAL = 0.1
# Magnitude bounds keep the arithmetic closed: without them finite
# inputs overflow to inf/NaN in the fused sum and the verdict flips
# with item order. Grades are relevance labels, scores and weights
# are fusion inputs; all three live far inside these bounds in any
# real recording.
MAX_GRADE = 10.0
MAX_SCORE = 1e6
MAX_WEIGHT = 1e6
MAX_CHANNELS = 64
MAX_QUERIES = 10000
MAX_ITEMS_PER_QUERY = 1000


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
    SLICE_VITAL = "slice_vital"
    THIN_MARGINAL = "thin_marginal"


class ChannelRole(Enum):
    PRIMARY = "primary"
    INSURANCE = "insurance"


class FindingKind(Enum):
    INSUFFICIENT_QUERIES = "insufficient_queries"
    CHANNEL_NOT_LIVE = "channel_not_live"
    CHANNEL_INSURANCE_RETAINED = "channel_insurance_retained"
    ALL_CHANNELS_LIVE = "all_channels_live"
    LOW_FUSED_SCORE = "low_fused_score"


_STRUCTURAL = frozenset({ChannelStatus.ZERO_WEIGHT, ChannelStatus.CONSTANT})


def _is_number(value: object) -> bool:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return False
    try:
        return math.isfinite(value)
    except OverflowError:
        # A several-hundred-digit JSON integer is finite in theory
        # and unusable here; it is bad input, not a crash.
        return False


def _check_name(name: object, what: str) -> str:
    if not isinstance(name, str) or not name.strip():
        raise FusedChannelError(f"{what} must be a non-empty string")
    if any(ord(char) < 32 or ord(char) == 127 for char in name):
        raise FusedChannelError(
            f"{what} must not contain control characters; a newline in "
            "a name can spoof a verdict line in text output"
        )
    return name


@dataclass(frozen=True)
class Thresholds:
    epsilon: float = 0.01
    cutoff: int = 10
    solo_ratio_floor: float = 0.5

    def __post_init__(self) -> None:
        if not _is_number(self.epsilon) or not (0.001 <= self.epsilon <= 0.05):
            raise FusedChannelError("epsilon must be a number in [0.001, 0.05]")
        if (
            isinstance(self.cutoff, bool)
            or not isinstance(self.cutoff, int)
            or not (1 <= self.cutoff <= 1000)
        ):
            raise FusedChannelError("cutoff must be an integer in [1, 1000]")
        # Lower-bounded at the default: a suite may raise the bar
        # for shadowed or retained insurance, never lower it to
        # excuse a channel that cannot carry the ranking.
        if not _is_number(self.solo_ratio_floor) or not (
            0.5 <= self.solo_ratio_floor <= 1.0
        ):
            raise FusedChannelError(
                "solo_ratio_floor must be a number in [0.5, 1]"
            )


@dataclass(frozen=True)
class Channel:
    name: str
    weight: float
    role: ChannelRole = ChannelRole.PRIMARY
    insures: str | None = None

    def __post_init__(self) -> None:
        _check_name(self.name, "channel name")
        if not _is_number(self.weight) or not (0.0 <= self.weight <= MAX_WEIGHT):
            raise FusedChannelError(
                f"channel {self.name}: weight must be a finite number "
                f"in [0, {MAX_WEIGHT:g}]"
            )
        if not isinstance(self.role, ChannelRole):
            raise FusedChannelError(f"channel {self.name}: unknown role")
        if self.role is ChannelRole.INSURANCE:
            _check_name(self.insures, f"channel {self.name} insures")
            if self.insures == self.name:
                raise FusedChannelError(
                    f"channel {self.name}: insurance cannot insure itself"
                )
        elif self.insures is not None:
            raise FusedChannelError(
                f"channel {self.name}: only an insurance channel "
                "may name a primary it insures"
            )


@dataclass(frozen=True)
class Item:
    item_id: str
    grade: float
    scores: tuple[tuple[str, float], ...]

    def __post_init__(self) -> None:
        _check_name(self.item_id, "item_id")
        if not _is_number(self.grade) or not (0.0 <= self.grade <= MAX_GRADE):
            raise FusedChannelError(
                f"item {self.item_id}: grade must be a finite number "
                f"in [0, {MAX_GRADE:g}]"
            )
        names = [name for name, _ in self.scores]
        if len(set(names)) != len(names):
            raise FusedChannelError(
                f"item {self.item_id}: duplicate channel scores"
            )
        for name, score in self.scores:
            _check_name(name, "score channel name")
            if not _is_number(score) or abs(score) > MAX_SCORE:
                raise FusedChannelError(
                    f"item {self.item_id}: score for {name} must be "
                    f"finite with magnitude at most {MAX_SCORE:g}"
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
        if len(self.items) > MAX_ITEMS_PER_QUERY:
            raise FusedChannelError(
                f"query {self.query_id}: at most "
                f"{MAX_ITEMS_PER_QUERY} items are supported"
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
        if len(self.channels) > MAX_CHANNELS:
            raise FusedChannelError(f"at most {MAX_CHANNELS} channels are supported")
        if not self.queries:
            raise FusedChannelError("at least 1 query is required")
        if len(self.queries) > MAX_QUERIES:
            raise FusedChannelError(
                f"at most {MAX_QUERIES} queries are supported"
            )
        primaries = {
            channel.name
            for channel in self.channels
            if channel.role is ChannelRole.PRIMARY
        }
        if not primaries:
            raise FusedChannelError(
                "at least one primary channel is required; insurance "
                "with nothing to insure is not a fusion"
            )
        for channel in self.channels:
            if (
                channel.role is ChannelRole.INSURANCE
                and channel.insures not in primaries
            ):
                raise FusedChannelError(
                    f"channel {channel.name}: insures "
                    f"{channel.insures!r}, which is not a declared "
                    "primary channel"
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
    role: ChannelRole
    insures: str | None
    status: ChannelStatus
    marginal: float
    ablated_ndcg: float
    solo_ndcg: float
    positive_share: float
    positive_count: int
    marginal_min: float
    marginal_max: float
    marginal_max_query: str

    def to_dict(self) -> dict[str, object]:
        return {
            "name": self.name,
            "weight": self.weight,
            "role": self.role.value,
            "insures": self.insures,
            "status": self.status.value,
            "marginal": self.marginal,
            "ablated_ndcg": self.ablated_ndcg,
            "solo_ndcg": self.solo_ndcg,
            "positive_share": self.positive_share,
            "positive_count": self.positive_count,
            "marginal_min": self.marginal_min,
            "marginal_max": self.marginal_max,
            "marginal_max_query": self.marginal_max_query,
        }


@dataclass(frozen=True)
class Finding:
    kind: FindingKind
    detail: str
    channel: str | None = None
    status: ChannelStatus | None = None

    def to_dict(self) -> dict[str, object]:
        return {
            "kind": self.kind.value,
            "detail": self.detail,
            "channel": self.channel,
            "status": self.status.value if self.status is not None else None,
        }


@dataclass(frozen=True)
class Report:
    suite_id: str
    verdict: Verdict
    query_count: int
    distinct_query_count: int
    fused_ndcg: float
    epsilon: float
    cutoff: int
    solo_ratio_floor: float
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
            "distinct_query_count": self.distinct_query_count,
            "fused_ndcg": self.fused_ndcg,
            "epsilon": self.epsilon,
            "cutoff": self.cutoff,
            "solo_ratio_floor": self.solo_ratio_floor,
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
    scores = {
        item.item_id: sum(
            channel.weight * item.score_for(channel.name)
            for channel in channels
            if channel.name != ablated
        )
        for item in query.items
    }
    if not all(math.isfinite(score) for score in scores.values()):
        raise FusedChannelError(
            f"query {query.query_id}: fused scores overflowed; "
            "score and weight magnitudes are too large to fuse"
        )
    return scores


def _status(
    channel: Channel,
    *,
    marginal: float,
    marginal_max: float,
    positive_count: int,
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
    if marginal < -epsilon:
        return ChannelStatus.HARMFUL
    if marginal > epsilon:
        if positive_count < MIN_POSITIVE_QUERIES:
            return ChannelStatus.THIN_MARGINAL
        return ChannelStatus.LIVE
    if marginal_max >= SLICE_MARGINAL:
        return ChannelStatus.SLICE_VITAL
    if solo_ndcg <= epsilon:
        # Scores nothing alone and adds nothing fused. This check
        # comes before redundancy so a collapsed fusion (fused and
        # solo both near zero) reads dead, never redundant.
        return ChannelStatus.DEAD
    if solo_ndcg >= fused_ndcg - epsilon:
        return ChannelStatus.REDUNDANT
    if solo_ndcg >= thresholds.solo_ratio_floor:
        return ChannelStatus.SHADOWED
    return ChannelStatus.DEAD


_ACTIONS: dict[ChannelStatus, str] = {
    ChannelStatus.DEAD: "inspect the channel pipeline and index; "
    "it contributes nothing measurable",
    ChannelStatus.REDUNDANT: "remove it, or declare role insurance "
    "if the duplication is deliberate",
    ChannelStatus.SHADOWED: "check score scale and fusion weight; "
    "the channel works alone and is drowned in the fusion",
    ChannelStatus.HARMFUL: "fix or remove it; the fused score "
    "improves without it",
    ChannelStatus.ZERO_WEIGHT: "raise the weight above zero or "
    "remove the channel from the declared fusion",
    ChannelStatus.CONSTANT: "inspect the channel output; constant "
    "scores cannot move any ranking",
    ChannelStatus.SLICE_VITAL: "keep it and add slice-level "
    "attribution; the mean hides the queries it carries",
    ChannelStatus.THIN_MARGINAL: "collect more queries where the "
    "channel matters; the mean is carried by too few queries",
    ChannelStatus.LIVE: "no action",
}

def _query_signature(
    query: Query,
) -> tuple[tuple[float, tuple[tuple[str, float], ...]], ...]:
    return tuple(
        sorted((item.grade, tuple(sorted(item.scores))) for item in query.items)
    )


def audit_suite(suite: Suite) -> Report:
    thresholds = suite.thresholds
    cutoff = thresholds.cutoff
    # Statistics run over distinct queries only. Counting duplicates
    # toward the mean or the positive count while excluding them
    # from the evidence gate would let relabeled copies weight the
    # marginal and defeat the thin-marginal guard.
    seen_signatures: set[tuple[tuple[float, tuple[tuple[str, float], ...]], ...]] = set()
    distinct_queries: list[Query] = []
    for query in suite.queries:
        signature = _query_signature(query)
        if signature not in seen_signatures:
            seen_signatures.add(signature)
            distinct_queries.append(query)
    queries = tuple(distinct_queries)
    distinct_query_count = len(queries)
    fused_per_query = [
        _ndcg(query, _fused_scores(query, suite.channels, None), cutoff)
        for query in queries
    ]
    fused_ndcg = sum(fused_per_query) / len(fused_per_query)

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
        ablated_ndcg = sum(ablated_per_query) / count
        solo_ndcg = sum(solo_per_query) / count
        marginal = fused_ndcg - ablated_ndcg
        per_query_marginals = [
            fused - ablated
            for fused, ablated in zip(fused_per_query, ablated_per_query)
        ]
        # Magnitude, not sign: a query counts toward liveness only
        # when ablating the channel costs more than epsilon there.
        # Counting sign alone lets one large query plus two
        # epsilon-positive queries pass as live.
        positive_count = sum(
            1 for value in per_query_marginals if value > thresholds.epsilon
        )
        constant = all(
            len({item.score_for(channel.name) for item in query.items}) == 1
            for query in queries
        )
        all_zero = all(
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
                role=channel.role,
                insures=channel.insures,
                status=_status(
                    channel,
                    marginal=marginal,
                    marginal_max=max(per_query_marginals),
                    positive_count=positive_count,
                    solo_ndcg=solo_ndcg,
                    fused_ndcg=fused_ndcg,
                    constant=constant,
                    all_zero=all_zero,
                    thresholds=thresholds,
                ),
                marginal=marginal,
                ablated_ndcg=ablated_ndcg,
                solo_ndcg=solo_ndcg,
                positive_share=positive_count / count,
                positive_count=positive_count,
                marginal_min=min(per_query_marginals),
                marginal_max=max(per_query_marginals),
                marginal_max_query=queries[
                    per_query_marginals.index(max(per_query_marginals))
                ].query_id,
            )
        )

    retained_statuses = (
        ChannelStatus.REDUNDANT,
        ChannelStatus.SHADOWED,
        ChannelStatus.SLICE_VITAL,
    )
    # Paired waiver: an insurance channel that can actually fire
    # (solo at or above the floor) excuses itself and the one
    # primary it names. Nothing else is excused, so an undeclared
    # redundant channel fails even in a suite with insurance.
    excused: set[str] = set()
    for report in reports:
        if (
            report.role is ChannelRole.INSURANCE
            and report.status in retained_statuses
            and report.solo_ndcg >= thresholds.solo_ratio_floor
            and report.marginal >= -0.01
            and report.insures is not None
        ):
            excused.add(report.name)
            excused.add(report.insures)

    def _retained(report: ChannelReport) -> bool:
        return report.name in excused and report.status in retained_statuses

    findings: list[Finding] = []
    enough = distinct_query_count >= MIN_QUERIES
    if not enough:
        findings.append(
            Finding(
                FindingKind.INSUFFICIENT_QUERIES,
                f"{distinct_query_count} distinct queries "
                f"({len(queries)} recorded), need at least "
                f"{MIN_QUERIES}; marginal-based statuses are provisional",
            )
        )
    for report in reports:
        if report.status is ChannelStatus.LIVE:
            continue
        if _retained(report):
            findings.append(
                Finding(
                    FindingKind.CHANNEL_INSURANCE_RETAINED,
                    f"{report.name} channel contributed "
                    f"{report.marginal:.4f} nDCG, {report.status.value}, "
                    "retained as declared insurance; it must still "
                    "fire if the primary channel dies",
                    channel=report.name,
                    status=report.status,
                )
            )
            continue
        findings.append(
            Finding(
                FindingKind.CHANNEL_NOT_LIVE,
                f"{report.name} channel contributed "
                f"{report.marginal:.4f} nDCG, {report.status.value} "
                f"(fused {fused_ndcg:.4f}, ablated "
                f"{report.ablated_ndcg:.4f}, solo {report.solo_ndcg:.4f}, "
                f"epsilon {thresholds.epsilon:.4f}); "
                f"action: {_ACTIONS[report.status]}",
                channel=report.name,
                status=report.status,
            )
        )
    if enough and all(
        report.status is ChannelStatus.LIVE or _retained(report)
        for report in reports
    ):
        retained_names = sorted(
            report.name for report in reports if _retained(report)
        )
        detail = (
            "every primary channel degrades the fused score by "
            f"more than epsilon {thresholds.epsilon:.4f} when "
            f"ablated, on at least {MIN_POSITIVE_QUERIES} queries each"
        )
        if retained_names:
            detail = (
                "every primary channel is live or excused by its "
                "declared insurance; retained channels: "
                + ", ".join(retained_names)
            )
        findings.append(Finding(FindingKind.ALL_CHANNELS_LIVE, detail))
    if fused_ndcg < 0.5:
        findings.append(
            Finding(
                FindingKind.LOW_FUSED_SCORE,
                f"fused nDCG {fused_ndcg:.4f} is low; this verdict "
                "gates channel liveness, not fused quality",
            )
        )

    structural_fail = any(
        report.status in _STRUCTURAL or report.name in structural_channels
        for report in reports
    )
    marginal_fail = any(
        report.status is not ChannelStatus.LIVE and not _retained(report)
        for report in reports
    )
    if structural_fail or (marginal_fail and enough):
        verdict = Verdict.FAIL
    elif not enough:
        verdict = Verdict.UNKNOWN
    else:
        verdict = Verdict.PASS
    return Report(
        suite_id=suite.suite_id,
        verdict=verdict,
        query_count=len(suite.queries),
        distinct_query_count=distinct_query_count,
        fused_ndcg=fused_ndcg,
        epsilon=thresholds.epsilon,
        cutoff=cutoff,
        solo_ratio_floor=thresholds.solo_ratio_floor,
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
    except (ValueError, RecursionError) as e:
        # JSONDecodeError, the integer digit limit, and deep
        # nesting all land here; bad input is exit 2, never a
        # traceback.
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
        entry = _object(raw_channel, "channel", {"name", "weight", "role", "insures"})
        raw_role = entry.get("role", ChannelRole.PRIMARY.value)
        try:
            role = ChannelRole(raw_role)
        except ValueError as e:
            raise FusedChannelError(f"unknown channel role: {raw_role!r}") from e
        channels.append(
            Channel(
                name=entry.get("name", ""),  # type: ignore[arg-type]
                weight=entry.get("weight"),  # type: ignore[arg-type]
                role=role,
                insures=entry.get("insures"),  # type: ignore[arg-type]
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
    qualifier = (
        " (channel liveness only)" if report.verdict is Verdict.PASS else ""
    )
    lines = [
        f"fused-channel-ablation verdict: {report.verdict.value}{qualifier}",
        (
            f"  SUITE suite={report.suite_id} queries={report.query_count} "
            f"distinct={report.distinct_query_count} "
            f"fused_ndcg={report.fused_ndcg:.4f} "
            f"epsilon={report.epsilon:.4f} cutoff={report.cutoff} "
            f"solo_ratio_floor={report.solo_ratio_floor:.4f}"
        ),
    ]
    for channel in report.channels:
        lines.append(
            f"  CHANNEL name={channel.name} status={channel.status.value} "
            f"role={channel.role.value} "
            f"weight={channel.weight:.4f} marginal={channel.marginal:.4f} "
            f"ablated_ndcg={channel.ablated_ndcg:.4f} "
            f"solo_ndcg={channel.solo_ndcg:.4f} "
            f"positive_share={channel.positive_share:.4f} "
            f"positive_count={channel.positive_count} "
            f"marginal_min={channel.marginal_min:.4f} "
            f"marginal_max={channel.marginal_max:.4f} "
            f"marginal_max_query={channel.marginal_max_query}"
        )
    for finding in report.findings:
        lines.append(f"  FINDING kind={finding.kind.value} {finding.detail}")
    lines.append(
        "  NOTE recorded scores recomputed, not live channels; fixed "
        "item pool, candidate-recall loss outside the pool is invisible"
    )
    return "\n".join(lines)
