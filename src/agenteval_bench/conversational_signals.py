"""Conversational failure signals mined into eval inputs (arena issue #60).

Source: Chip Huyen, *AI Engineering* ch.10, monitoring and user feedback
(established). The conversational interface makes feedback easy to give but
hard to extract. This module extracts it as typed events and feeds it into
the eval pipeline, so monitoring signals become gate inputs instead of
free-text dumps nobody aggregates.

What this module is
-------------------
1. :func:`extract_signals` consumes typed :class:`Conversation` values
   (parsed strictly from JSON by :func:`conversations_from_json`) and emits
   :class:`SignalEvent` values of seven kinds: early termination, error
   correction, rephrase, action correction, distrust query, user edit, and
   complaint (with a closed complaint cluster). Every event carries its
   conversation id, turn index, and segment keys (user, release,
   prompt/chain version, time bucket). An event without provenance cannot
   be constructed.
2. Every kind has a declared mapping (:data:`SIGNAL_MAPPING`) to an eval
   metric and a gate input, plus a spot-vs-exhaustive checking policy.
   A signal that can trigger a gate must be checked exhaustively; that
   invariant is enforced at construction time, not documented and hoped
   for. :func:`audit_extraction` refuses a mapping that leaves any kind
   unmapped, so eval and monitoring cannot drift apart silently.
3. User edits are preference pairs: original text is the losing side, the
   edited text is the winning side, the preceding user turn is the query.
   Edits are never silently dropped: an edit with empty edited text is a
   parse error, and the audit recounts edits in the input against pairs
   in the output and fails on any mismatch.
4. Metrics break down by user, release, prompt/chain version, and time
   bucket (:func:`segment_counts`). A conversation missing a segment value
   does not get silently pooled into a global number: the report names the
   missing dimensions as incomplete segmentation.

Detection boundary (read this before claiming otherwise)
---------------------------------------------------------
The built-in detectors are deterministic hand-coded rules anchored to turn
starts and user role, so benign near-misses ("No problem, thanks") do not
fire. Hand-coded rules are a floor, not a ceiling: callers with a learned
model inject it through the ``classifier`` seam of :func:`extract_signals`,
and its verdicts merge with the rule verdicts. Distrust queries are kept
distinct from error corrections on purpose: "are you sure?" signals
missing detail or general distrust, not necessarily wrongness, so it feeds
a citation/coverage metric and never triggers a correctness gate.

Complementary to tracebench (issue #41), which mines structured traces;
this module mines conversational implicit feedback.
"""

from __future__ import annotations

import json
import re
from collections.abc import Callable, Iterable, Mapping
from dataclasses import dataclass
from enum import Enum

__all__ = [
    "SIGNAL_MAPPING",
    "CheckPolicy",
    "ComplaintCluster",
    "Conversation",
    "EvalGateInput",
    "ExtractionAudit",
    "ExtractionResult",
    "PreferencePair",
    "Role",
    "SegmentReport",
    "SignalEvent",
    "SignalKind",
    "SignalMapping",
    "Turn",
    "audit_extraction",
    "conversations_from_json",
    "extract_signals",
    "segment_counts",
    "to_eval_inputs",
]


class Role(Enum):
    USER = "user"
    ASSISTANT = "assistant"
    SYSTEM = "system"


class SignalKind(Enum):
    EARLY_TERMINATION = "early-termination"
    ERROR_CORRECTION = "error-correction"
    REPHRASE = "rephrase"
    ACTION_CORRECTION = "action-correction"
    DISTRUST_QUERY = "distrust-query"
    USER_EDIT = "user-edit"
    COMPLAINT = "complaint"


class CheckPolicy(Enum):
    """Spot check (sampled) vs exhaustive check (every occurrence)."""

    SPOT = "spot"
    EXHAUSTIVE = "exhaustive"


class ComplaintCluster(Enum):
    """Closed complaint taxonomy; deterministic keyword assignment."""

    WRONG_ANSWER = "wrong-answer"
    IGNORED_INSTRUCTION = "ignored-instruction"
    TOO_SLOW = "too-slow"
    UNCLEAR = "unclear"
    OTHER = "other"


@dataclass(frozen=True)
class SignalMapping:
    """Declared eval/monitoring alignment for one signal kind."""

    kind: SignalKind
    eval_metric: str
    gate_input: str
    check_policy: CheckPolicy
    can_trigger_gate: bool
    rationale: str

    def __post_init__(self) -> None:
        if not self.eval_metric.strip() or not self.gate_input.strip():
            raise ValueError(f"{self.kind.value}: mapping needs metric and gate input")
        if self.can_trigger_gate and self.check_policy is not CheckPolicy.EXHAUSTIVE:
            raise ValueError(
                f"{self.kind.value}: gate-triggering signals require exhaustive checking"
            )


SIGNAL_MAPPING: Mapping[SignalKind, SignalMapping] = {
    SignalKind.EARLY_TERMINATION: SignalMapping(
        kind=SignalKind.EARLY_TERMINATION,
        eval_metric="stop_generation_rate",
        gate_input="early_termination_rate",
        check_policy=CheckPolicy.EXHAUSTIVE,
        can_trigger_gate=True,
        rationale="User stopped generation or left mid-answer; direct failure evidence.",
    ),
    SignalKind.ERROR_CORRECTION: SignalMapping(
        kind=SignalKind.ERROR_CORRECTION,
        eval_metric="correction_rate",
        gate_input="error_correction_rate",
        check_policy=CheckPolicy.EXHAUSTIVE,
        can_trigger_gate=True,
        rationale="User states the answer was wrong; feeds correctness gate.",
    ),
    SignalKind.REPHRASE: SignalMapping(
        kind=SignalKind.REPHRASE,
        eval_metric="rephrase_rate",
        gate_input="rephrase_rate",
        check_policy=CheckPolicy.SPOT,
        can_trigger_gate=False,
        rationale="User restates the request; comprehension signal, sampled review.",
    ),
    SignalKind.ACTION_CORRECTION: SignalMapping(
        kind=SignalKind.ACTION_CORRECTION,
        eval_metric="action_correction_rate",
        gate_input="action_correction_rate",
        check_policy=CheckPolicy.SPOT,
        can_trigger_gate=False,
        rationale="User adds a step the agent missed; coverage signal, sampled review.",
    ),
    SignalKind.DISTRUST_QUERY: SignalMapping(
        kind=SignalKind.DISTRUST_QUERY,
        eval_metric="distrust_query_rate",
        gate_input="citation_coverage_input",
        check_policy=CheckPolicy.SPOT,
        can_trigger_gate=False,
        rationale="Distrust signals missing detail, not necessarily wrongness.",
    ),
    SignalKind.USER_EDIT: SignalMapping(
        kind=SignalKind.USER_EDIT,
        eval_metric="edit_rate",
        gate_input="preference_pair_count",
        check_policy=CheckPolicy.EXHAUSTIVE,
        can_trigger_gate=True,
        rationale="Each edit is a preference pair for judge calibration; never dropped.",
    ),
    SignalKind.COMPLAINT: SignalMapping(
        kind=SignalKind.COMPLAINT,
        eval_metric="complaint_rate_by_cluster",
        gate_input="complaint_cluster_counts",
        check_policy=CheckPolicy.SPOT,
        can_trigger_gate=False,
        rationale="Clustered complaints feed eval case mining, sampled review.",
    ),
}


@dataclass(frozen=True)
class Turn:
    index: int
    role: Role
    text: str
    timestamp: str = ""
    stopped_generation: bool = False
    edited_text: str | None = None

    def __post_init__(self) -> None:
        if self.index < 0:
            raise ValueError("turn index must be >= 0")
        if self.edited_text is not None and not self.edited_text.strip():
            raise ValueError("user edit with empty edited text would be dropped; refusing")
        if self.edited_text is not None and not self.text.strip():
            raise ValueError("user edit of an empty original has no losing side; refusing")


@dataclass(frozen=True)
class Conversation:
    conversation_id: str
    turns: tuple[Turn, ...]
    user_id: str = ""
    release: str = ""
    prompt_version: str = ""

    def __post_init__(self) -> None:
        if not self.conversation_id.strip():
            raise ValueError("conversation_id is required provenance")
        indices = [t.index for t in self.turns]
        if indices != sorted(indices) or len(set(indices)) != len(indices):
            raise ValueError(f"{self.conversation_id}: turn indices must be unique, ascending")
        seen_user = False
        for turn in self.turns:
            if turn.edited_text is not None and not seen_user:
                raise ValueError(
                    f"{self.conversation_id}: user edit at turn {turn.index} has no "
                    "preceding user turn, so its preference pair would have no query"
                )
            if turn.role is Role.USER and turn.text.strip():
                seen_user = True

    def missing_segments(self) -> tuple[str, ...]:
        missing = []
        if not self.user_id.strip():
            missing.append("user")
        if not self.release.strip():
            missing.append("release")
        if not self.prompt_version.strip():
            missing.append("prompt_version")
        if not any(t.timestamp.strip() for t in self.turns):
            missing.append("time")
        return tuple(missing)


@dataclass(frozen=True)
class SignalEvent:
    kind: SignalKind
    conversation_id: str
    turn_index: int
    user_id: str
    release: str
    prompt_version: str
    time_bucket: str
    evidence: str
    cluster: ComplaintCluster | None = None

    def __post_init__(self) -> None:
        if not self.conversation_id.strip() or self.turn_index < 0:
            raise ValueError("signal event needs conversation and turn provenance")
        if self.kind is SignalKind.COMPLAINT and self.cluster is None:
            raise ValueError("complaint events must carry a cluster")
        if self.kind is not SignalKind.COMPLAINT and self.cluster is not None:
            raise ValueError("only complaint events carry a cluster")

    @property
    def mapping(self) -> SignalMapping:
        return SIGNAL_MAPPING[self.kind]


@dataclass(frozen=True)
class PreferencePair:
    """One user edit: original loses, edited wins, for judge calibration."""

    conversation_id: str
    turn_index: int
    query: str
    losing: str
    winning: str

    def __post_init__(self) -> None:
        if not self.query.strip():
            raise ValueError("preference pair needs the query it answers")
        if not self.losing.strip() or not self.winning.strip():
            raise ValueError("preference pair needs both sides")
        if self.losing == self.winning:
            raise ValueError("preference pair sides must differ")


@dataclass(frozen=True)
class ExtractionResult:
    events: tuple[SignalEvent, ...]
    preference_pairs: tuple[PreferencePair, ...]
    conversation_count: int

    def count(self, kind: SignalKind) -> int:
        return sum(1 for e in self.events if e.kind is kind)


@dataclass(frozen=True)
class EvalGateInput:
    """One signal kind aggregated into an eval metric / gate input."""

    kind: SignalKind
    eval_metric: str
    gate_input: str
    check_policy: CheckPolicy
    can_trigger_gate: bool
    event_count: int
    rate_per_conversation: float


@dataclass(frozen=True)
class SegmentReport:
    """Counts broken down by segment dimension, with incompleteness named.

    ``by_kind`` is the per-metric breakdown: kind -> dimension ->
    segment value -> count, so every metric (not just the event total)
    is breakable by user, release, prompt version, and time.
    ``complaint_clusters`` carries the per-cluster counts the
    complaint metric name promises.
    """

    by_user: Mapping[str, int]
    by_release: Mapping[str, int]
    by_prompt_version: Mapping[str, int]
    by_time_bucket: Mapping[str, int]
    incomplete_dimensions: tuple[str, ...]
    by_kind: Mapping[SignalKind, Mapping[str, Mapping[str, int]]]
    complaint_clusters: Mapping[ComplaintCluster, int]

    @property
    def complete(self) -> bool:
        return not self.incomplete_dimensions


@dataclass(frozen=True)
class ExtractionAudit:
    ok: bool
    findings: tuple[str, ...]


# --- strict parsing at the boundary (no Any past this point) ---


def _require_str(obj: Mapping[str, object], field: str, ctx: str) -> str:
    value = obj.get(field)
    if not isinstance(value, str):
        raise TypeError(f"{ctx}: field {field!r} must be a string")
    return value


def _optional_str(obj: Mapping[str, object], field: str, ctx: str) -> str:
    value = obj.get(field, "")
    if not isinstance(value, str):
        raise TypeError(f"{ctx}: field {field!r} must be a string")
    return value


_TURN_FIELDS = frozenset(
    {"index", "role", "text", "timestamp", "stopped_generation", "edited_text"}
)
_CONVERSATION_FIELDS = frozenset(
    {"conversation_id", "turns", "user_id", "release", "prompt_version"}
)


def _turn_from_dict(raw: object, ctx: str) -> Turn:
    if not isinstance(raw, dict):
        raise TypeError(f"{ctx}: turn must be an object")
    obj: Mapping[str, object] = raw
    unknown = set(obj) - _TURN_FIELDS
    if unknown:
        raise ValueError(f"{ctx}: unknown turn fields {sorted(unknown)} would be dropped")
    index = obj.get("index")
    if not isinstance(index, int) or isinstance(index, bool):
        raise TypeError(f"{ctx}: turn index must be an integer")
    role_raw = _require_str(obj, "role", ctx)
    try:
        role = Role(role_raw)
    except ValueError:
        raise ValueError(f"{ctx}: unknown role {role_raw!r}") from None
    stopped = obj.get("stopped_generation", False)
    if not isinstance(stopped, bool):
        raise TypeError(f"{ctx}: stopped_generation must be a boolean")
    edited = obj.get("edited_text")
    if edited is not None and not isinstance(edited, str):
        raise TypeError(f"{ctx}: edited_text must be a string")
    return Turn(
        index=index,
        role=role,
        text=_require_str(obj, "text", ctx),
        timestamp=_optional_str(obj, "timestamp", ctx),
        stopped_generation=stopped,
        edited_text=edited,
    )


def conversations_from_json(text: str) -> tuple[Conversation, ...]:
    """Parse a JSON list of conversations into typed values, or raise."""
    raw: object = json.loads(text)
    if not isinstance(raw, list):
        raise TypeError("conversations payload must be a JSON list")
    conversations: list[Conversation] = []
    seen: set[str] = set()
    for i, item in enumerate(raw):
        ctx = f"conversation[{i}]"
        if not isinstance(item, dict):
            raise TypeError(f"{ctx}: must be an object")
        obj: Mapping[str, object] = item
        unknown = set(obj) - _CONVERSATION_FIELDS
        if unknown:
            raise ValueError(
                f"{ctx}: unknown conversation fields {sorted(unknown)} would be dropped"
            )
        cid = _require_str(obj, "conversation_id", ctx)
        if cid in seen:
            raise ValueError(f"{ctx}: duplicate conversation_id {cid!r}")
        seen.add(cid)
        turns_raw = obj.get("turns")
        if not isinstance(turns_raw, list):
            raise TypeError(f"{ctx}: turns must be a list")
        conversations.append(
            Conversation(
                conversation_id=cid,
                turns=tuple(_turn_from_dict(t, ctx) for t in turns_raw),
                user_id=_optional_str(obj, "user_id", ctx),
                release=_optional_str(obj, "release", ctx),
                prompt_version=_optional_str(obj, "prompt_version", ctx),
            )
        )
    return tuple(conversations)


# --- deterministic detectors (anchored, user-role only where textual) ---

_TOKEN_RE = re.compile(r"[a-z0-9']+")

_ERROR_CORRECTION_PREFIXES = (
    "no,", "no.", "nope", "i meant", "that's wrong", "that is wrong",
    "wrong,", "incorrect", "actually no", "not what i asked",
)
_ACTION_CORRECTION_MARKERS = (
    "you should also", "also check", "you forgot", "you missed",
    "don't forget to", "make sure to also",
)
_DISTRUST_MARKERS = (
    "are you sure", "show me the sources", "show your sources",
    "prove it", "where did you get that", "cite your source",
)
_COMPLAINT_MARKERS: tuple[tuple[str, ComplaintCluster], ...] = (
    ("wrong answer", ComplaintCluster.WRONG_ANSWER),
    ("completely wrong", ComplaintCluster.WRONG_ANSWER),
    ("ignored my", ComplaintCluster.IGNORED_INSTRUCTION),
    ("didn't listen", ComplaintCluster.IGNORED_INSTRUCTION),
    ("too slow", ComplaintCluster.TOO_SLOW),
    ("taking forever", ComplaintCluster.TOO_SLOW),
    ("makes no sense", ComplaintCluster.UNCLEAR),
    ("incomprehensible", ComplaintCluster.UNCLEAR),
    ("useless", ComplaintCluster.OTHER),
    ("terrible", ComplaintCluster.OTHER),
    ("frustrating", ComplaintCluster.OTHER),
)
_REPHRASE_PREFIXES = ("let me rephrase", "to rephrase", "in other words,")
_BENIGN_NO_PREFIXES = (
    "no, thanks", "no thanks", "no, thank you", "no, that is all",
    "no, that's all", "no, that will be all", "no problem",
)
REPHRASE_JACCARD_THRESHOLD = 0.6


def _tokens(text: str) -> frozenset[str]:
    return frozenset(_TOKEN_RE.findall(text.lower()))


def _jaccard(a: frozenset[str], b: frozenset[str]) -> float:
    if not a or not b:
        return 0.0
    return len(a & b) / len(a | b)


def _time_bucket(timestamp: str) -> str:
    # ISO date prefix is the bucket; anything else is unsegmentable time.
    if len(timestamp) >= 10 and timestamp[4] == "-" and timestamp[7] == "-":
        return timestamp[:10]
    return ""


Classifier = Callable[[Conversation, Turn], Iterable[SignalKind]]


def extract_signals(
    conversations: Iterable[Conversation],
    classifier: Classifier | None = None,
) -> ExtractionResult:
    """Extract typed signal events plus preference pairs from conversations.

    ``classifier`` is the learned-model seam: it receives each turn and
    returns extra kinds; its verdicts merge with the hand-coded rules.
    """
    convs = tuple(conversations)
    events: list[SignalEvent] = []
    pairs: list[PreferencePair] = []

    for conv in convs:
        prev_user: Turn | None = None
        last_user_text = ""
        for turn in conv.turns:
            kinds: list[tuple[SignalKind, ComplaintCluster | None]] = []
            lowered = turn.text.strip().lower()

            if turn.stopped_generation:
                kinds.append((SignalKind.EARLY_TERMINATION, None))
            if turn.edited_text is not None and turn.edited_text != turn.text:
                kinds.append((SignalKind.USER_EDIT, None))
                pairs.append(
                    PreferencePair(
                        conversation_id=conv.conversation_id,
                        turn_index=turn.index,
                        query=last_user_text,
                        losing=turn.text,
                        winning=turn.edited_text,
                    )
                )
            if turn.role is Role.USER:
                if lowered.startswith(_BENIGN_NO_PREFIXES):
                    pass  # polite decline, not a correction
                elif lowered.startswith(_ERROR_CORRECTION_PREFIXES):
                    kinds.append((SignalKind.ERROR_CORRECTION, None))
                if any(m in lowered for m in _ACTION_CORRECTION_MARKERS):
                    kinds.append((SignalKind.ACTION_CORRECTION, None))
                if any(m in lowered for m in _DISTRUST_MARKERS):
                    kinds.append((SignalKind.DISTRUST_QUERY, None))
                for marker, cluster in _COMPLAINT_MARKERS:
                    if marker in lowered:
                        kinds.append((SignalKind.COMPLAINT, cluster))
                        break
                if lowered.startswith(_REPHRASE_PREFIXES) or (
                    prev_user is not None
                    and _jaccard(_tokens(prev_user.text), _tokens(turn.text))
                    >= REPHRASE_JACCARD_THRESHOLD
                ):
                    kinds.append((SignalKind.REPHRASE, None))
            if classifier is not None:
                for kind in classifier(conv, turn):
                    if kind is SignalKind.COMPLAINT:
                        kinds.append((kind, ComplaintCluster.OTHER))
                    elif kind is SignalKind.USER_EDIT:
                        continue  # edits come from data, never from a classifier
                    else:
                        kinds.append((kind, None))

            seen_kinds: set[SignalKind] = set()
            for kind, cluster in kinds:
                if kind in seen_kinds:
                    continue
                seen_kinds.add(kind)
                events.append(
                    SignalEvent(
                        kind=kind,
                        conversation_id=conv.conversation_id,
                        turn_index=turn.index,
                        user_id=conv.user_id,
                        release=conv.release,
                        prompt_version=conv.prompt_version,
                        time_bucket=_time_bucket(turn.timestamp),
                        evidence=turn.text[:200],
                        cluster=cluster,
                    )
                )
            if turn.role is Role.USER:
                prev_user = turn
                last_user_text = turn.text

    return ExtractionResult(
        events=tuple(events),
        preference_pairs=tuple(pairs),
        conversation_count=len(convs),
    )


def to_eval_inputs(result: ExtractionResult) -> tuple[EvalGateInput, ...]:
    """Aggregate every kind into its declared eval metric / gate input."""
    denom = max(result.conversation_count, 1)
    return tuple(
        EvalGateInput(
            kind=kind,
            eval_metric=mapping.eval_metric,
            gate_input=mapping.gate_input,
            check_policy=mapping.check_policy,
            can_trigger_gate=mapping.can_trigger_gate,
            event_count=result.count(kind),
            rate_per_conversation=result.count(kind) / denom,
        )
        for kind, mapping in SIGNAL_MAPPING.items()
    )


def segment_counts(
    conversations: Iterable[Conversation], result: ExtractionResult
) -> SegmentReport:
    """Break event counts down by user, release, prompt version, and time.

    Missing segment values are named incomplete instead of pooled silently.
    """
    incomplete: set[str] = set()
    for conv in conversations:
        incomplete.update(conv.missing_segments())
    if any(not e.time_bucket for e in result.events):
        incomplete.add("time")

    def tally(key: Callable[[SignalEvent], str]) -> dict[str, int]:
        counts: dict[str, int] = {}
        for event in result.events:
            value = key(event) or "<missing>"
            counts[value] = counts.get(value, 0) + 1
        return counts

    dimensions: dict[str, Callable[[SignalEvent], str]] = {
        "user": lambda e: e.user_id,
        "release": lambda e: e.release,
        "prompt_version": lambda e: e.prompt_version,
        "time": lambda e: e.time_bucket,
    }
    by_kind: dict[SignalKind, dict[str, dict[str, int]]] = {}
    for kind in SignalKind:
        kind_events = [e for e in result.events if e.kind is kind]
        per_dimension: dict[str, dict[str, int]] = {}
        for dim, key in dimensions.items():
            counts: dict[str, int] = {}
            for event in kind_events:
                value = key(event) or "<missing>"
                counts[value] = counts.get(value, 0) + 1
            per_dimension[dim] = counts
        by_kind[kind] = per_dimension
    clusters: dict[ComplaintCluster, int] = {}
    for event in result.events:
        if event.cluster is not None:
            clusters[event.cluster] = clusters.get(event.cluster, 0) + 1
    return SegmentReport(
        by_user=tally(lambda e: e.user_id),
        by_release=tally(lambda e: e.release),
        by_prompt_version=tally(lambda e: e.prompt_version),
        by_time_bucket=tally(lambda e: e.time_bucket),
        incomplete_dimensions=tuple(sorted(incomplete)),
        by_kind=by_kind,
        complaint_clusters=clusters,
    )


def audit_extraction(
    conversations: Iterable[Conversation],
    result: ExtractionResult,
    mapping: Mapping[SignalKind, SignalMapping] = SIGNAL_MAPPING,
) -> ExtractionAudit:
    """Verify no edit was dropped and every kind maps to eval + gate input."""
    findings: list[str] = []
    convs = tuple(conversations)
    if not convs:
        findings.append("empty corpus: no conversations mined, rates are unmeasured")
    # Content-level edit preservation: every edit in the input must
    # appear as exactly the pair it defines (query, losing, winning),
    # and every pair must trace to a real edit. A count match with
    # fabricated or swapped pairs fails here.
    expected: list[tuple[str, int, str, str, str]] = []
    for conv in convs:
        last_user = ""
        for turn in conv.turns:
            if turn.edited_text is not None and turn.edited_text != turn.text:
                expected.append(
                    (conv.conversation_id, turn.index, last_user, turn.text, turn.edited_text)
                )
            if turn.role is Role.USER:
                last_user = turn.text
    actual = [
        (pair.conversation_id, pair.turn_index, pair.query, pair.losing, pair.winning)
        for pair in result.preference_pairs
    ]
    if sorted(expected) != sorted(actual):
        findings.append(
            f"user edits not preserved: {len(expected)} edits in input, "
            f"{len(actual)} preference pairs out, content mismatch"
        )
    edit_events = {
        (e.conversation_id, e.turn_index)
        for e in result.events
        if e.kind is SignalKind.USER_EDIT
    }
    expected_events = {(cid, idx) for cid, idx, *_ in expected}
    if edit_events != expected_events:
        findings.append("user-edit events do not match the edits in the input")
    for kind in SignalKind:
        entry = mapping.get(kind)
        if entry is None:
            findings.append(f"{kind.value}: no eval metric / gate input mapping")
        elif entry.can_trigger_gate and entry.check_policy is not CheckPolicy.EXHAUSTIVE:
            findings.append(f"{kind.value}: gate-triggering but not exhaustive")
    known = {c.conversation_id for c in convs}
    for event in result.events:
        if event.conversation_id not in known:
            findings.append(f"event references unknown conversation {event.conversation_id}")
            break
    return ExtractionAudit(ok=not findings, findings=tuple(findings))
