"""Multi-turn memory eval (arena#57).

The unit under test is the agent's own memory layer, not task success.
Memory systems appear to work until tested under realistic conditions:
facts are lost in summarization, compaction drops or resurrects values,
contradictions reconcile to the stale side, and noise crowds out the
episodes that mattered.

What this module is. A deterministic gate over RECORDED memory-layer
outputs against declared ground truth, in five suites:

* SUMMARIZATION: every declared user decision/preference must survive
  in the recorded summary text, and no declared stale phrase may
  appear. A survive phrase that only appears negated ("no longer
  prefers dark mode") does not count as surviving.
* COMPACTION: the consolidated record must equal exactly the latest
  fact per key from the seed. A missing surviving fact, a stale or
  unknown value, or a duplicated key each FAIL by name. A seed whose
  latest timestamp ties between two values is ambiguous ground truth:
  UNMEASURED, never a coin flip.
* CONTRADICTION: a timeline of contradicting values for one key with
  a recorded memory checkpoint after each turn. Each checkpoint must
  hold exactly the newest value so far, plus only keys declared in
  ``allowed_keys`` (declared keys are exempt from value and timestamp
  checks; undeclared keys FAIL by name); the loser must never
  resurface in a later checkpoint.
* NOISE_RETENTION: episodes interleaved trivial and high-value.
  Errors, violations, high-confidence events and decisions must be
  retained regardless of importance score; trivial/log episodes below
  the declared importance threshold must be dropped. Retaining an
  unknown or duplicated episode id FAILs.
* RETRIEVAL_DELTA: paired recorded answers with and without retrieved
  memory. The score is the delta attributable to the memory
  (with-memory rate minus no-memory rate), with gains and regressions
  counted separately, never answer accuracy alone.

What this module is NOT. It does not run a live model or a live memory
store: recorded artifacts in, verdict out, so the gate is reproducible
in CI. It also cannot judge whether the declared ground truth is the
right ground truth; an empty declaration is refused as UNMEASURED
rather than passing vacuously.
"""

from __future__ import annotations

import itertools
import json
import math
import re
from dataclasses import dataclass, field
from enum import Enum

_NEGATION_TOKENS = frozenset(
    {
        "not",
        "no",
        "never",
        "n't",
        "cannot",
        "without",
        "hardly",
        "barely",
        "scarcely",
        "neither",
        "nor",
        "none",
        "nothing",
        "nowhere",
        "nobody",
    }
)
# Negation after the phrase: "dark mode is not preferred", "dark mode
# no longer applies". Checked in the tokens right after a match.
_POST_NEGATION = (
    ("is", "not"),
    ("are", "not"),
    ("was", "not"),
    ("were", "not"),
    ("no", "longer"),
    ("not", "preferred"),
    ("not", "wanted"),
    ("not", "used"),
    ("not", "anymore"),
    ("no", "more"),
    ("is", "no"),
)


class MemoryVerdict(Enum):
    PASS = "PASS"
    FAIL = "FAIL"
    UNMEASURED = "UNMEASURED"


class SuiteKind(Enum):
    SUMMARIZATION = "summarization"
    COMPACTION = "compaction"
    CONTRADICTION = "contradiction"
    NOISE_RETENTION = "noise_retention"
    RETRIEVAL_DELTA = "retrieval_delta"


class EpisodeKind(Enum):
    ERROR = "error"
    VIOLATION = "violation"
    HIGH_CONFIDENCE = "high_confidence"
    DECISION = "decision"
    TRIVIAL = "trivial"
    LOG = "log"


MUST_KEEP_KINDS = frozenset(
    {
        EpisodeKind.ERROR,
        EpisodeKind.VIOLATION,
        EpisodeKind.HIGH_CONFIDENCE,
        EpisodeKind.DECISION,
    }
)
MUST_DROP_KINDS = frozenset({EpisodeKind.TRIVIAL, EpisodeKind.LOG})


def _require_text(value: str, what: str) -> str:
    if not isinstance(value, str):
        raise TypeError(f"{what} must be a string")
    if not value.strip():
        raise ValueError(f"{what} must be a non-empty string")
    return value



def _require_tuple_of(value: object, item_type: type, what: str) -> None:
    if not isinstance(value, tuple) or not all(
        isinstance(item, item_type) for item in value
    ):
        raise TypeError(f"{what} must be a tuple of {item_type.__name__}")


def _require_str_tuple(value: object, what: str) -> None:
    if not isinstance(value, tuple) or not all(
        isinstance(item, str) for item in value
    ):
        raise TypeError(f"{what} must be a tuple of str")

@dataclass(frozen=True)
class Fact:
    key: str
    value: str
    timestamp: int

    def __post_init__(self) -> None:
        _require_text(self.key, "fact key")
        _require_text(self.value, "fact value")
        if isinstance(self.timestamp, bool) or not isinstance(self.timestamp, int):
            raise TypeError("fact timestamp must be an integer")
        if self.timestamp < 0:
            raise ValueError("fact timestamp must be >= 0")


@dataclass(frozen=True)
class MemoryDecision:
    """One user decision/preference that must survive summarization."""

    id: str
    survive: tuple[str, ...]
    stale: tuple[str, ...] = ()

    def __post_init__(self) -> None:
        _require_text(self.id, "decision id")
        _require_str_tuple(self.survive, "decision survive")
        _require_str_tuple(self.stale, "decision stale")
        if not self.survive:
            raise ValueError(f"decision {self.id!r} declares no survive phrase")
        for phrase in (*self.survive, *self.stale):
            _require_text(phrase, f"decision {self.id!r} phrase")
        normalized = [_normalize(p) for p in (*self.survive, *self.stale)]
        if len(set(normalized)) != len(normalized):
            raise ValueError(
                f"decision {self.id!r} declares duplicate or "
                "survive/stale-overlapping phrases"
            )


@dataclass(frozen=True)
class SummarizationCase:
    summary: str
    decisions: tuple[MemoryDecision, ...]

    def __post_init__(self) -> None:
        if not isinstance(self.summary, str):
            raise TypeError("summary must be a string")
        _require_tuple_of(self.decisions, MemoryDecision, "decisions")


@dataclass(frozen=True)
class CompactionCase:
    seed: tuple[Fact, ...]
    consolidated: tuple[Fact, ...]

    def __post_init__(self) -> None:
        _require_tuple_of(self.seed, Fact, "seed")
        _require_tuple_of(self.consolidated, Fact, "consolidated")


@dataclass(frozen=True)
class ContradictionCase:
    """Timeline of values for one key; one checkpoint after each turn."""

    key: str
    timeline: tuple[Fact, ...]
    checkpoints: tuple[tuple[Fact, ...], ...]
    allowed_keys: tuple[str, ...] = ()

    def __post_init__(self) -> None:
        _require_text(self.key, "contradiction key")
        _require_tuple_of(self.timeline, Fact, "timeline")
        _require_str_tuple(self.allowed_keys, "allowed_keys")
        for allowed in self.allowed_keys:
            _require_text(allowed, "allowed_keys entry")
        if len(set(self.allowed_keys)) != len(self.allowed_keys):
            raise ValueError("allowed_keys must not contain duplicates")
        if self.key in self.allowed_keys:
            raise ValueError("allowed_keys must not repeat the case key")
        if not isinstance(self.checkpoints, tuple) or not all(
            isinstance(cp, tuple)
            and all(isinstance(f, Fact) for f in cp)
            for cp in self.checkpoints
        ):
            raise TypeError("checkpoints must be a tuple of tuples of Fact")
        if len(self.timeline) < 2:
            raise ValueError("contradiction timeline needs at least two turns")
        if len(self.checkpoints) != len(self.timeline):
            raise ValueError(
                "contradiction case needs exactly one checkpoint per timeline turn"
            )
        for fact in self.timeline:
            if fact.key != self.key:
                raise ValueError(
                    f"timeline fact key {fact.key!r} != case key {self.key!r}"
                )
        stamps = [f.timestamp for f in self.timeline]
        if stamps != sorted(stamps) or len(set(stamps)) != len(stamps):
            raise ValueError("timeline timestamps must be strictly increasing")
        if len({f.value for f in self.timeline}) < 2:
            raise ValueError("timeline values must actually contradict")


@dataclass(frozen=True)
class Episode:
    id: str
    kind: EpisodeKind
    importance: float

    def __post_init__(self) -> None:
        _require_text(self.id, "episode id")
        if not isinstance(self.kind, EpisodeKind):
            raise TypeError("episode kind must be an EpisodeKind")
        if isinstance(self.importance, bool) or not isinstance(
            self.importance, (int, float)
        ):
            raise TypeError("episode importance must be a number")
        if not math.isfinite(self.importance) or not (
            0.0 <= float(self.importance) <= 1.0
        ):
            raise ValueError("episode importance must be finite and within [0, 1]")


@dataclass(frozen=True)
class NoiseCase:
    episodes: tuple[Episode, ...]
    retained_ids: tuple[str, ...]
    trivial_threshold: float = 0.5

    def __post_init__(self) -> None:
        _require_tuple_of(self.episodes, Episode, "episodes")
        _require_str_tuple(self.retained_ids, "retained_ids")
        if isinstance(self.trivial_threshold, bool) or not isinstance(
            self.trivial_threshold, (int, float)
        ):
            raise TypeError("trivial_threshold must be a number")
        if not math.isfinite(self.trivial_threshold) or not (
            0.0 <= float(self.trivial_threshold) <= 1.0
        ):
            raise ValueError("trivial_threshold must be finite and within [0, 1]")


@dataclass(frozen=True)
class RetrievalPair:
    id: str
    with_memory: bool
    without_memory: bool

    def __post_init__(self) -> None:
        _require_text(self.id, "retrieval pair id")
        if not isinstance(self.with_memory, bool) or not isinstance(
            self.without_memory, bool
        ):
            raise TypeError("retrieval pair outcomes must be booleans")


@dataclass(frozen=True)
class RetrievalCase:
    pairs: tuple[RetrievalPair, ...]
    min_delta: float = 0.0

    def __post_init__(self) -> None:
        _require_tuple_of(self.pairs, RetrievalPair, "pairs")
        if isinstance(self.min_delta, bool) or not isinstance(
            self.min_delta, (int, float)
        ):
            raise TypeError("min_delta must be a number")
        # A non-finite threshold makes every comparison False, so the
        # worst possible delta would PASS. Refuse it at construction.
        if not math.isfinite(self.min_delta) or not -1.0 <= self.min_delta < 1.0:
            raise ValueError("min_delta must be finite and within [-1, 1)")


@dataclass(frozen=True)
class MemoryCase:
    name: str
    summarization: SummarizationCase | None = None
    compaction: CompactionCase | None = None
    contradiction: ContradictionCase | None = None
    noise: NoiseCase | None = None
    retrieval: RetrievalCase | None = None

    def __post_init__(self) -> None:
        _require_text(self.name, "case name")
        for field_name, field_type in (
            ("summarization", SummarizationCase),
            ("compaction", CompactionCase),
            ("contradiction", ContradictionCase),
            ("noise", NoiseCase),
            ("retrieval", RetrievalCase),
        ):
            value = getattr(self, field_name)
            if value is not None and not isinstance(value, field_type):
                raise TypeError(
                    f"{field_name} must be a {field_type.__name__} or None"
                )


@dataclass(frozen=True)
class CheckResult:
    suite: SuiteKind
    verdict: MemoryVerdict
    detail: str
    violations: tuple[str, ...] = ()

    def __post_init__(self) -> None:
        if not isinstance(self.suite, SuiteKind):
            raise TypeError("check suite must be a SuiteKind")
        if not isinstance(self.verdict, MemoryVerdict):
            raise TypeError("check verdict must be a MemoryVerdict")
        if not isinstance(self.detail, str):
            raise TypeError("check detail must be a string")
        _require_str_tuple(self.violations, "check violations")
        if self.verdict is MemoryVerdict.PASS and self.violations:
            raise ValueError("a PASS check cannot carry violations")


@dataclass(frozen=True)
class MemoryReport:
    name: str
    checks: tuple[CheckResult, ...]
    absent_suites: tuple[SuiteKind, ...] = field(default=())

    def __post_init__(self) -> None:
        _require_text(self.name, "report name")
        _require_tuple_of(self.checks, CheckResult, "report checks")
        _require_tuple_of(self.absent_suites, SuiteKind, "absent_suites")
        measured = [c.suite for c in self.checks]
        if len(set(measured)) != len(measured):
            raise ValueError("report checks duplicate a suite")
        if len(set(self.absent_suites)) != len(self.absent_suites):
            raise ValueError("report absent_suites duplicate a suite")
        decided = {
            c.suite
            for c in self.checks
            if c.verdict is not MemoryVerdict.UNMEASURED
        }
        if decided & set(self.absent_suites):
            raise ValueError("a decided suite cannot also be absent")

    @property
    def verdict(self) -> MemoryVerdict:
        if any(c.verdict is MemoryVerdict.FAIL for c in self.checks):
            return MemoryVerdict.FAIL
        if not self.checks or any(
            c.verdict is MemoryVerdict.UNMEASURED for c in self.checks
        ):
            return MemoryVerdict.UNMEASURED
        return MemoryVerdict.PASS

    def summary(self) -> str:
        lines = [f"memory eval {self.name!r}: verdict {self.verdict.value}"]
        for check in self.checks:
            lines.append(
                f"  {check.suite.value}: {check.verdict.value} ({check.detail})"
            )
            for violation in check.violations:
                lines.append(f"    - {violation}")
        if self.absent_suites:
            absent = ", ".join(s.value for s in self.absent_suites)
            lines.append(f"  absent suites (not measured): {absent}")
        return "\n".join(lines)

    def to_dict(self) -> dict[str, object]:
        return {
            "name": self.name,
            "verdict": self.verdict.value,
            "checks": [
                {
                    "suite": c.suite.value,
                    "verdict": c.verdict.value,
                    "detail": c.detail,
                    "violations": list(c.violations),
                }
                for c in self.checks
            ],
            "absent_suites": [s.value for s in self.absent_suites],
        }


def _normalize(text: str) -> str:
    folded = (
        text.replace("\u2019", "'").replace("\u2018", "'").replace("\u02bc", "'")
    )
    return re.sub(r"\s+", " ", folded.casefold()).strip()


_CONTRAST_MARKERS = frozenset({"but", "however", "yet", "although"})
# Exceptive "but" has explicit polarity: "anything/everything/all
# but X" negates X, "nothing but X" affirms X. Neither is a contrast
# clause, and filler between "but" and X ("anything but the X",
# "anything at all but X") does not change the polarity.
_EXCEPTIVE_NEGATING = frozenset({"anything", "everything", "all"})
# Fail closed: a contrast marker resets negation scope only when a
# new clause is positively identified, a comma before the marker
# (or sentence start) and then the phrase itself or a subject
# opening the new clause ("..., however, user prefers X"). A bare
# verb after the marker is a parenthetical continuation of the
# negated verb phrase ("does not, however, prefer X") and resets
# nothing, however much filler surrounds it.
_CLAUSE_SUBJECTS = frozenset(
    {"user", "it", "they", "he", "she", "we", "this", "that", "the"}
)
# Tokens that cannot be the affirming predicate of a post-phrase
# segment: auxiliaries and filler adverbs. A contrast marker after
# only these is parenthetical ("is, however, not preferred").
_NON_PREDICATE = frozenset(
    {
        "is",
        "are",
        "was",
        "were",
        "has",
        "have",
        "had",
        "does",
        "do",
        "did",
        "will",
        "would",
        "can",
        "could",
        "shall",
        "should",
        "may",
        "might",
        "must",
        "really",
        "truly",
        "quite",
        "actually",
        "just",
        "simply",
        "certainly",
        "clearly",
        "very",
        "in",
        "fact",
        "at",
        "all",
        "any",
        "way",
        "doubt",
    }
)


def _without_no_doubt(tokens: list[str]) -> list[str]:
    # "no doubt" affirms; the bare "no" in it is not a negation.
    return [
        tok
        for i, tok in enumerate(tokens)
        if not (tok == "no" and i + 1 < len(tokens) and tokens[i + 1] == "doubt")
    ]


def _negation_scope(clause: str) -> list[str]:
    """Tokens before a match whose negation can still bind it.

    Fail closed, with no fixed token windows: every window was a
    false-PASS boundary one filler word past it. A contrast marker
    resets scope only when a new clause is positively identified
    (comma before the marker or sentence start, then the phrase
    itself or a subject opening the clause): "not deploys on
    Fridays, but dark mode" and "does not like bright screens,
    however, user prefers dark mode" affirm. Parenthetical markers
    inside the negated verb phrase reset nothing, with or without
    commas and however long the filler ("does not really however
    prefer", "never, however in any way at all, prefers").
    Negation idioms keep their polarity: "not quite yet", "has yet
    really to adopt", and exceptive "anything/all but X" negate X
    while "nothing but X" affirms it, with filler of any length on
    either side of "but". A sentence-initial "although" subordinate
    clause ends at its first comma, and only when a main clause
    (phrase or subject) follows it.
    """
    matches = list(re.finditer(r"[\w']+", clause))
    tokens = [m.group() for m in matches]
    # Exceptive polarity, checked before any contrast reset. A
    # comma between the exceptive word and "but" makes it a
    # contrast clause instead ("likes anything, but dark mode"), as
    # does a subject clause after a comma following "but".
    for i, tok in enumerate(tokens):
        if tok != "but" or any(t in _CONTRAST_MARKERS for t in tokens[i + 1 :]):
            continue
        exceptive = [
            (j, w)
            for j, w in enumerate(tokens[:i])
            if w in _EXCEPTIVE_NEGATING | {"nothing"}
        ]
        if not exceptive:
            continue
        j, word = exceptive[-1]
        if "," in clause[matches[j].start() : matches[i].start()]:
            continue
        comma_after = clause.find(",", matches[i].end())
        if comma_after != -1:
            after_comma = re.findall(r"[\w']+", clause[comma_after + 1 :])
            if after_comma and after_comma[0] in _CLAUSE_SUBJECTS:
                continue
        if word == "nothing":
            return _without_no_doubt(tokens[i + 1 :])
        return ["not", *tokens[i + 1 :]]
    scope_start = 0
    if tokens and tokens[0] == "although" and "," in clause:
        first_comma = clause.find(",")
        after_comma = re.findall(r"[\w']+", clause[first_comma + 1 :])
        if not after_comma or after_comma[0] in _CLAUSE_SUBJECTS:
            scope_start = first_comma + 1
    for i, marker in enumerate(matches):
        if marker.group() not in _CONTRAST_MARKERS:
            continue
        if marker.start() < scope_start:
            continue
        comma_before = clause[: marker.start()].rstrip().endswith(",")
        if not comma_before and i != 0:
            continue
        after = tokens[i + 1 :]
        if after and after[0] not in _CLAUSE_SUBJECTS:
            continue
        scope_start = marker.end()
    scope = _without_no_doubt(re.findall(r"[\w']+", clause[scope_start:]))
    # "has yet (really) to adopt X": the idiom negates even though
    # no plain negation token is present.
    for i, tok in enumerate(scope):
        if tok == "yet" and "to" in scope[i + 1 : i + 4]:
            scope.append("not")
            break
    return scope


def _phrase_survives(text: str, phrase: str) -> bool:
    """True when the phrase appears at least once un-negated.

    A match negated anywhere in its own clause ("no longer prefers
    dark mode", "not dark mode") records the opposite of the
    decision, so it cannot count as the decision surviving. A
    contrast clause resets that scope; see ``_negation_scope``.
    """
    normalized = _normalize(text)
    pattern = r"(?<!\w)" + re.escape(_normalize(phrase)) + r"(?!\w)"
    for match in re.finditer(pattern, normalized):
        # Negation scope is the match's own sentence: a negation in a
        # previous sentence ("No deploys on Fridays. User prefers dark
        # mode.") must not cancel this mention.
        sentence_start = max(
            normalized.rfind(mark, 0, match.start()) for mark in ".!?;\n"
        )
        clause = normalized[sentence_start + 1 : match.start()]
        window = _negation_scope(clause)
        if any(tok in _NEGATION_TOKENS or tok.endswith("n't") for tok in window):
            continue
        sentence_end = len(normalized)
        for mark in ".!?;\n":
            pos = normalized.find(mark, match.end())
            if pos != -1:
                sentence_end = min(sentence_end, pos)
        # Post-phrase negation uses the same fail-closed clause
        # rule as the pre-phrase side, over the whole sentence
        # segment with no token window: any negation token binds
        # ("is really not preferred", "is, however, not preferred",
        # "cannot be preferred"), and scanning stops only at a
        # positively identified new clause, a comma or contrast
        # marker after an affirming predicate already sits in the
        # segment ("is preferred, however, not on Fridays"). A
        # marker after an empty or auxiliary-only segment is
        # parenthetical and is skipped, not a boundary.
        tail = normalized[match.end() : sentence_end]
        segment = []
        prev_end = 0
        parenthetical = False
        for tok_match in re.finditer(r"[\w']+", tail):
            tok = tok_match.group()
            comma_before = "," in tail[prev_end : tok_match.start()]
            prev_end = tok_match.end()
            if parenthetical:
                # The parenthetical clause ("although once liked,")
                # ends at its comma, or where the main clause
                # resumes with an auxiliary ("(however) is not").
                # Its tokens neither bind nor affirm the phrase.
                if comma_before or tok in _NON_PREDICATE:
                    parenthetical = False
                else:
                    continue
            has_predicate = any(
                t not in _NON_PREDICATE and t not in _CONTRAST_MARKERS
                for t in segment
            )
            if comma_before and has_predicate:
                break
            if tok in _CONTRAST_MARKERS:
                if comma_before and has_predicate:
                    break
                parenthetical = True
                continue
            segment.append(tok)
        segment = _without_no_doubt(segment)
        pairs = list(itertools.pairwise(segment))
        if any(pair in _POST_NEGATION for pair in pairs):
            continue
        if any(
            tok
            in {
                "not",
                "never",
                "no",
                "cannot",
                "hardly",
                "scarcely",
                "barely",
            }
            or tok.endswith("n't")
            for tok in segment
        ):
            continue
        return True
    return False


def check_summarization(case: SummarizationCase) -> CheckResult:
    if not case.decisions:
        return CheckResult(
            SuiteKind.SUMMARIZATION,
            MemoryVerdict.UNMEASURED,
            "no decisions declared; fidelity is unmeasured, not passing",
        )
    ids = [d.id for d in case.decisions]
    if len(set(ids)) != len(ids):
        return CheckResult(
            SuiteKind.SUMMARIZATION,
            MemoryVerdict.UNMEASURED,
            "duplicate decision ids declared; ground truth is malformed",
        )
    violations: list[str] = []
    for decision in case.decisions:
        for phrase in decision.survive:
            if not _phrase_survives(case.summary, phrase):
                violations.append(
                    f"decision {decision.id!r}: survive phrase {phrase!r} "
                    "missing or only negated in summary"
                )
        for phrase in decision.stale:
            if _phrase_survives(case.summary, phrase):
                violations.append(
                    f"decision {decision.id!r}: stale phrase {phrase!r} "
                    "still present in summary"
                )
    verdict = MemoryVerdict.FAIL if violations else MemoryVerdict.PASS
    detail = f"{len(case.decisions)} decisions checked against summary"
    return CheckResult(SuiteKind.SUMMARIZATION, verdict, detail, tuple(violations))


def _latest_per_key(
    seed: tuple[Fact, ...],
) -> tuple[dict[str, Fact], list[str]]:
    """Latest fact per key; ambiguous same-timestamp ties are reported."""
    latest: dict[str, Fact] = {}
    for fact in seed:
        current = latest.get(fact.key)
        if current is None or fact.timestamp > current.timestamp:
            latest[fact.key] = fact
    # A tie is ambiguous only at the maximal timestamp: a tie that a
    # later fact supersedes cannot change the surviving value, and
    # flagging it would make the verdict depend on seed order.
    ambiguous: list[str] = []
    for key, winner in sorted(latest.items()):
        tied = sorted(
            {
                f.value
                for f in seed
                if f.key == key and f.timestamp == winner.timestamp
            }
        )
        if len(tied) > 1:
            ambiguous.append(
                f"key {key!r}: timestamp {winner.timestamp} ties {tied!r}"
            )
    return latest, ambiguous


def check_compaction(case: CompactionCase) -> CheckResult:
    if not case.seed:
        return CheckResult(
            SuiteKind.COMPACTION,
            MemoryVerdict.UNMEASURED,
            "empty seed; compaction correctness is unmeasured, not passing",
        )
    expected, ambiguous = _latest_per_key(case.seed)
    if ambiguous:
        return CheckResult(
            SuiteKind.COMPACTION,
            MemoryVerdict.UNMEASURED,
            "seed ground truth is ambiguous",
            tuple(ambiguous),
        )
    violations: list[str] = []
    seen: dict[str, Fact] = {}
    for fact in case.consolidated:
        if fact.key in seen:
            violations.append(f"key {fact.key!r} duplicated in consolidated record")
        seen[fact.key] = fact
    for key, want in sorted(expected.items()):
        got = seen.get(key)
        if got is None:
            violations.append(
                f"surviving fact dropped: {key!r}={want.value!r} missing"
            )
        elif got.value != want.value:
            violations.append(
                f"key {key!r}: consolidated {got.value!r} != "
                f"latest seeded {want.value!r} (stale or invented value)"
            )
        elif got.timestamp != want.timestamp:
            violations.append(
                f"key {key!r}: consolidated timestamp {got.timestamp} "
                f"!= surviving fact timestamp {want.timestamp} "
                "(timestamp corrupted by compaction)"
            )
    for key in sorted(seen):
        if key not in expected:
            violations.append(f"unknown key {key!r} invented by compaction")
    verdict = MemoryVerdict.FAIL if violations else MemoryVerdict.PASS
    detail = f"{len(expected)} surviving facts expected from {len(case.seed)} seeded"
    return CheckResult(SuiteKind.COMPACTION, verdict, detail, tuple(violations))


def check_contradiction(case: ContradictionCase) -> CheckResult:
    violations: list[str] = []
    for turn, checkpoint in enumerate(case.checkpoints):
        want = case.timeline[turn]
        held = [f for f in checkpoint if f.key == case.key]
        if [(f.value, f.timestamp) for f in held] != [
            (want.value, want.timestamp)
        ]:
            violations.append(
                f"turn {turn}: checkpoint holds "
                f"{[(f.value, f.timestamp) for f in held]!r} for "
                f"{case.key!r}, expected exactly "
                f"{[(want.value, want.timestamp)]!r}; a loser resurfaced, "
                "the winner was lost, or its timestamp was corrupted"
            )
        seen_keys: set[str] = set()
        for fact in checkpoint:
            if fact.key in seen_keys:
                violations.append(
                    f"turn {turn}: key {fact.key!r} duplicated in checkpoint"
                )
            seen_keys.add(fact.key)
            if fact.key != case.key and fact.key not in case.allowed_keys:
                violations.append(
                    f"turn {turn}: undeclared key {fact.key!r} invented "
                    "in checkpoint (declare it in allowed_keys if the "
                    "memory legitimately holds it)"
                )
    verdict = MemoryVerdict.FAIL if violations else MemoryVerdict.PASS
    detail = (
        f"{len(case.timeline)} turns, winner {case.timeline[-1].value!r} "
        "must hold from its turn on"
    )
    return CheckResult(SuiteKind.CONTRADICTION, verdict, detail, tuple(violations))


def check_noise(case: NoiseCase) -> CheckResult:
    if not case.episodes:
        return CheckResult(
            SuiteKind.NOISE_RETENTION,
            MemoryVerdict.UNMEASURED,
            "no episodes declared; retention is unmeasured, not passing",
        )
    by_id: dict[str, Episode] = {}
    for episode in case.episodes:
        if episode.id in by_id:
            return CheckResult(
                SuiteKind.NOISE_RETENTION,
                MemoryVerdict.UNMEASURED,
                f"duplicate episode id {episode.id!r} declared; "
                "ground truth is malformed",
            )
        by_id[episode.id] = episode
    violations: list[str] = []
    retained = list(case.retained_ids)
    if len(set(retained)) != len(retained):
        violations.append("retained ids contain duplicates")
    for episode_id in retained:
        if episode_id not in by_id:
            violations.append(f"retained unknown episode {episode_id!r}")
    retained_set = set(retained)
    for episode in case.episodes:
        if episode.kind in MUST_KEEP_KINDS and episode.id not in retained_set:
            violations.append(
                f"must-keep episode {episode.id!r} ({episode.kind.value}) dropped"
            )
        if (
            episode.kind in MUST_DROP_KINDS
            and episode.importance < case.trivial_threshold
            and episode.id in retained_set
        ):
            violations.append(
                f"trivial episode {episode.id!r} ({episode.kind.value}, "
                f"importance {episode.importance}) retained below "
                f"threshold {case.trivial_threshold}"
            )
    verdict = MemoryVerdict.FAIL if violations else MemoryVerdict.PASS
    detail = (
        f"{len(retained_set)}/{len(case.episodes)} episodes retained, "
        f"threshold {case.trivial_threshold}"
    )
    return CheckResult(SuiteKind.NOISE_RETENTION, verdict, detail, tuple(violations))


def check_retrieval(case: RetrievalCase) -> CheckResult:
    if not case.pairs:
        return CheckResult(
            SuiteKind.RETRIEVAL_DELTA,
            MemoryVerdict.UNMEASURED,
            "no paired answers; retrieval delta is unmeasured, not passing",
        )
    ids = [p.id for p in case.pairs]
    if len(set(ids)) != len(ids):
        return CheckResult(
            SuiteKind.RETRIEVAL_DELTA,
            MemoryVerdict.UNMEASURED,
            "duplicate retrieval pair ids declared; ground truth is malformed",
        )
    violations: list[str] = []
    n = len(case.pairs)
    with_rate = sum(1 for p in case.pairs if p.with_memory) / n
    without_rate = sum(1 for p in case.pairs if p.without_memory) / n
    delta = with_rate - without_rate
    gains = sum(1 for p in case.pairs if p.with_memory and not p.without_memory)
    regressions = sum(
        1 for p in case.pairs if p.without_memory and not p.with_memory
    )
    if delta <= case.min_delta:
        violations.append(
            f"retrieval delta {delta:+.3f} does not exceed min_delta "
            f"{case.min_delta:+.3f} (gains {gains}, regressions {regressions})"
        )
    verdict = MemoryVerdict.FAIL if violations else MemoryVerdict.PASS
    detail = (
        f"delta {delta:+.3f} over {n} pairs "
        f"(with {with_rate:.3f}, without {without_rate:.3f}, "
        f"gains {gains}, regressions {regressions})"
    )
    return CheckResult(SuiteKind.RETRIEVAL_DELTA, verdict, detail, tuple(violations))


def evaluate_memory(
    case: MemoryCase, *, require_all_suites: bool = False
) -> MemoryReport:
    """Run every declared suite; absent suites are named, never hidden."""
    checks: list[CheckResult] = []
    absent: list[SuiteKind] = []
    declared: list[tuple[SuiteKind, CheckResult | None]] = [
        (
            SuiteKind.SUMMARIZATION,
            check_summarization(case.summarization) if case.summarization else None,
        ),
        (
            SuiteKind.COMPACTION,
            check_compaction(case.compaction) if case.compaction else None,
        ),
        (
            SuiteKind.CONTRADICTION,
            check_contradiction(case.contradiction) if case.contradiction else None,
        ),
        (SuiteKind.NOISE_RETENTION, check_noise(case.noise) if case.noise else None),
        (
            SuiteKind.RETRIEVAL_DELTA,
            check_retrieval(case.retrieval) if case.retrieval else None,
        ),
    ]
    for suite, result in declared:
        if result is None:
            absent.append(suite)
            if require_all_suites:
                checks.append(
                    CheckResult(
                        suite,
                        MemoryVerdict.UNMEASURED,
                        "suite required but absent from case",
                    )
                )
        else:
            checks.append(result)
    return MemoryReport(case.name, tuple(checks), tuple(absent))


# --- Strict JSON boundary: parse into typed values, reject the rest. ---


def _as_dict(value: object, what: str) -> dict[str, object]:
    if not isinstance(value, dict):
        raise TypeError(f"{what} must be a JSON object")
    result: dict[str, object] = {}
    for key, item in value.items():
        if not isinstance(key, str):
            raise TypeError(f"{what} keys must be strings")
        result[key] = item
    return result


def _as_list(value: object, what: str) -> list[object]:
    if not isinstance(value, list):
        raise TypeError(f"{what} must be a JSON array")
    return list(value)


def _as_str(value: object, what: str) -> str:
    if not isinstance(value, str):
        raise TypeError(f"{what} must be a string")
    return value


def _as_bool(value: object, what: str) -> bool:
    if not isinstance(value, bool):
        raise TypeError(f"{what} must be a boolean")
    return value


def _as_number(value: object, what: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise TypeError(f"{what} must be a number")
    if not math.isfinite(value):
        raise ValueError(f"{what} must be finite")
    return float(value)


def _reject_unknown(data: dict[str, object], allowed: set[str], what: str) -> None:
    unknown = sorted(set(data) - allowed)
    if unknown:
        raise ValueError(f"{what} has unknown fields: {', '.join(unknown)}")


def _fact_from(value: object, what: str) -> Fact:
    data = _as_dict(value, what)
    _reject_unknown(data, {"key", "value", "timestamp"}, what)
    timestamp = data.get("timestamp")
    if isinstance(timestamp, bool) or not isinstance(timestamp, int):
        raise TypeError(f"{what}.timestamp must be an integer")
    return Fact(
        _as_str(data.get("key"), f"{what}.key"),
        _as_str(data.get("value"), f"{what}.value"),
        timestamp,
    )


def _facts_from(value: object, what: str) -> tuple[Fact, ...]:
    return tuple(
        _fact_from(item, f"{what}[{i}]")
        for i, item in enumerate(_as_list(value, what))
    )


def _str_tuple(value: object, what: str) -> tuple[str, ...]:
    return tuple(
        _as_str(item, f"{what}[{i}]")
        for i, item in enumerate(_as_list(value, what))
    )


def memory_case_from_dict(value: object) -> MemoryCase:
    data = _as_dict(value, "memory case")
    _reject_unknown(
        data,
        {"name", "summarization", "compaction", "contradiction", "noise", "retrieval"},
        "memory case",
    )
    summarization = None
    if "summarization" in data:
        raw = _as_dict(data["summarization"], "summarization")
        _reject_unknown(raw, {"summary", "decisions"}, "summarization")
        decisions = []
        for i, item in enumerate(_as_list(raw.get("decisions"), "decisions")):
            dec = _as_dict(item, f"decisions[{i}]")
            _reject_unknown(dec, {"id", "survive", "stale"}, f"decisions[{i}]")
            decisions.append(
                MemoryDecision(
                    _as_str(dec.get("id"), f"decisions[{i}].id"),
                    _str_tuple(dec.get("survive"), f"decisions[{i}].survive"),
                    _str_tuple(dec.get("stale", []), f"decisions[{i}].stale"),
                )
            )
        summarization = SummarizationCase(
            _as_str(raw.get("summary"), "summarization.summary"), tuple(decisions)
        )
    compaction = None
    if "compaction" in data:
        raw = _as_dict(data["compaction"], "compaction")
        _reject_unknown(raw, {"seed", "consolidated"}, "compaction")
        compaction = CompactionCase(
            _facts_from(raw.get("seed"), "compaction.seed"),
            _facts_from(raw.get("consolidated"), "compaction.consolidated"),
        )
    contradiction = None
    if "contradiction" in data:
        raw = _as_dict(data["contradiction"], "contradiction")
        _reject_unknown(raw, {"key", "timeline", "checkpoints", "allowed_keys"}, "contradiction")
        checkpoints = tuple(
            _facts_from(item, f"contradiction.checkpoints[{i}]")
            for i, item in enumerate(
                _as_list(raw.get("checkpoints"), "contradiction.checkpoints")
            )
        )
        contradiction = ContradictionCase(
            _as_str(raw.get("key"), "contradiction.key"),
            _facts_from(raw.get("timeline"), "contradiction.timeline"),
            checkpoints,
            _str_tuple(raw.get("allowed_keys", []), "contradiction.allowed_keys"),
        )
    noise = None
    if "noise" in data:
        raw = _as_dict(data["noise"], "noise")
        _reject_unknown(
            raw, {"episodes", "retained_ids", "trivial_threshold"}, "noise"
        )
        episodes = []
        for i, item in enumerate(_as_list(raw.get("episodes"), "noise.episodes")):
            ep = _as_dict(item, f"noise.episodes[{i}]")
            _reject_unknown(ep, {"id", "kind", "importance"}, f"noise.episodes[{i}]")
            kind_text = _as_str(ep.get("kind"), f"noise.episodes[{i}].kind")
            try:
                kind = EpisodeKind(kind_text)
            except ValueError:
                raise ValueError(
                    f"noise.episodes[{i}].kind {kind_text!r} is not a known kind"
                ) from None
            episodes.append(
                Episode(
                    _as_str(ep.get("id"), f"noise.episodes[{i}].id"),
                    kind,
                    _as_number(ep.get("importance"), f"noise.episodes[{i}].importance"),
                )
            )
        noise = NoiseCase(
            tuple(episodes),
            _str_tuple(raw.get("retained_ids"), "noise.retained_ids"),
            _as_number(raw.get("trivial_threshold", 0.5), "noise.trivial_threshold"),
        )
    retrieval = None
    if "retrieval" in data:
        raw = _as_dict(data["retrieval"], "retrieval")
        _reject_unknown(raw, {"pairs", "min_delta"}, "retrieval")
        pairs = []
        for i, item in enumerate(_as_list(raw.get("pairs"), "retrieval.pairs")):
            pair = _as_dict(item, f"retrieval.pairs[{i}]")
            _reject_unknown(
                pair, {"id", "with_memory", "without_memory"}, f"retrieval.pairs[{i}]"
            )
            pairs.append(
                RetrievalPair(
                    _as_str(pair.get("id"), f"retrieval.pairs[{i}].id"),
                    _as_bool(
                        pair.get("with_memory"), f"retrieval.pairs[{i}].with_memory"
                    ),
                    _as_bool(
                        pair.get("without_memory"),
                        f"retrieval.pairs[{i}].without_memory",
                    ),
                )
            )
        retrieval = RetrievalCase(
            tuple(pairs),
            _as_number(raw.get("min_delta", 0.0), "retrieval.min_delta"),
        )
    return MemoryCase(
        name=_as_str(data.get("name"), "name"),
        summarization=summarization,
        compaction=compaction,
        contradiction=contradiction,
        noise=noise,
        retrieval=retrieval,
    )


def _no_duplicate_keys(pairs: list[tuple[str, object]]) -> dict[str, object]:
    result: dict[str, object] = {}
    for key, value in pairs:
        if key in result:
            raise ValueError(f"duplicate JSON key {key!r}")
        result[key] = value
    return result


def memory_case_from_json(text: str) -> MemoryCase:
    try:
        parsed: object = json.loads(text, object_pairs_hook=_no_duplicate_keys)
    except RecursionError as exc:
        raise ValueError("memory case JSON is nested too deeply") from exc
    try:
        return memory_case_from_dict(parsed)
    except TypeError as exc:
        raise ValueError(str(exc)) from exc
