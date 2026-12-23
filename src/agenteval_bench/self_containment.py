"""Retrieval-unit self-containment pre-gate (arena#97).

Adaptation of *GraphRAG: The Definitive Guide* ch. 10 extraction
guidelines: a description that will be used as a standalone retrieval
unit must be interpretable in isolation, with full entity names and
no pronoun or bare definite description ("the company", "the CEO")
standing in for a named entity. A unit that only makes sense next to
its source document corrupts coverage and citation-correctness
scoring downstream, because the eval then measures retrieval luck
against unanswerable references.

The gate is deterministic and token-based. It scans word tokens
(hand-written scanner, no pattern matching on content) sentence by
sentence and applies the strict rule from the issue acceptance test:

* a pronoun needs a named antecedent earlier in the same sentence;
  an antecedent in a previous sentence does not rescue it;
* a bare definite description ("the" plus a role/organization/event
  noun, allowing up to six intervening modifiers of any case, stopped
  by clause-boundary words) needs a named entity somewhere in the
  same sentence; demonstrative determiners ("that company") count
  too, and sentence-initial demonstrative "that" before a verb
  counts as a pronoun;
* a named entity is a capitalized name token that is not
  sentence-initial, a sentence-initial name corroborated by a
  capitalized non-initial use elsewhere in the unit or by a following
  capitalized token, a mixed-case name token, or a caller-declared
  entity matched as an exact token sequence.

Verdicts are three-state. PASS means assessed with no violation.
FAIL means at least one violation (an empty unit fails: it carries
no interpretable content). UNKNOWN means the gate could not assess
the unit: no alphabetic tokens, or text that is mostly non-Latin
script, because the pronoun and description lexicons are English.
UNKNOWN never admits a unit into a corpus.

Stated limits, rendered with every summary: English only; all-caps
acronyms (NASA, IBM) are not treated as named entities unless the
caller declares them; relative pronouns (which, who, and
non-initial that) are not flagged; a capitalized common noun mid-sentence can be mistaken for
a name; title-case-everything text makes capitalization
uninformative, so name detection from case is switched off there and
only declared entities count. The gate checks referential
self-containment, not truth, relevance, or completeness.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from enum import Enum

__all__ = [
    "AdmissionResult",
    "CorpusCase",
    "CorpusReport",
    "RetrievalUnit",
    "SelfContainmentError",
    "UnitReport",
    "Verdict",
    "Violation",
    "ViolationKind",
    "case_from_json",
    "evaluate_corpus",
    "evaluate_unit",
    "partition_admissible",
    "render_summary",
]

MAX_UNIT_CHARS = 20_000
MAX_UNIT_ID_CHARS = 128
MAX_UNITS = 10_000
MAX_DECLARED_ENTITIES = 256
MAX_DECLARED_ENTITY_CHARS = 128
MAX_CASE_CHARS = 2_000_000
MAX_SURFACE_CHARS = 64
MAX_NAMED_ENTITIES = 128

_PRONOUNS = frozenset(
    {
        "it", "its", "itself",
        "they", "them", "their", "theirs", "themselves",
        "he", "him", "his", "himself",
        "she", "her", "hers", "herself",
        "this", "these", "those",
        "i", "me", "my", "mine", "myself",
        "we", "us", "our", "ours", "ourselves",
        "you", "your", "yours", "yourself", "yourselves",
    }
)

_BARE_NOUNS = frozenset(
    {
        "acquisition", "acquisitions", "agency", "agencies",
        "agreement", "agreements", "board", "business", "businesses",
        "chairman", "chairwoman", "chief", "client", "clients",
        "company", "companies", "corporation", "corporations",
        "deal", "deals", "director", "directors", "division",
        "divisions", "executive", "executives", "firm", "firms",
        "founder", "founders", "leadership", "management", "manager",
        "managers", "merger", "mergers", "officer", "officers",
        "organization", "organizations", "organisation", "organisations",
        "parent", "partnership", "partnerships", "president",
        "presidents", "project", "projects", "spokesman",
        "spokesperson", "spokeswoman", "subsidiary", "subsidiaries",
        "takeover", "takeovers", "ceo", "ceos", "cfo", "cfos",
        "cto", "ctos", "coo", "coos", "boards", "chiefs",
        "chairmen", "chairwomen", "spokesmen", "spokeswomen",
        "spokespersons", "leaderships", "managements",
    }
)

# Words that cannot intervene between "the" and a bare noun: without
# this, "the report said the company ..." style scans would glue a
# determiner to a noun across a clause boundary. Common reporting and
# change verbs are here for the same reason: in "the results show
# company growth" the bare noun is a modifier after a verb, not the
# head of the definite description.
_NON_MODIFIERS = frozenset(
    {
        "and", "announced", "announces", "are", "as", "at", "by",
        "fell", "for", "from", "grew", "grows", "in", "into", "is",
        "of", "on", "or", "reported", "reports", "rose", "said",
        "says", "show", "showed", "shows", "that", "the", "to",
        "was", "were", "which", "who", "with",
    }
)

# Verb followers after sentence-initial "that" mark the
# demonstrative pronoun ("That was a turning point.", "That will
# change."), as opposed to relative or complementizer "that"
# ("That Microsoft grew surprised analysts."), which is not flagged.
# A past-tense verb form (lowered ending "ed") counts too: "That
# changed everything."
_THAT_VERB_FOLLOWERS = frozenset(
    {
        "is", "was", "are", "were", "seems", "seemed", "remains",
        "remained", "became", "becomes", "will", "would", "can",
        "could", "may", "might", "must", "shall", "should", "has",
        "have", "had", "does", "did", "do",
    }
)

# Determiners that can head a bare definite description. "this
# company" and "that company" are as unanswerable as "the company".
_BARE_DETERMINERS = frozenset({"the", "that", "this", "these", "those"})

# Intervening modifiers allowed between "the" and a bare noun. The
# bound exists so a determiner cannot glue to a noun across a whole
# clause; six covers stacked adjectives ("the very large legacy
# software company") without reaching across a verb phrase, which
# _NON_MODIFIERS stops earlier.
_MAX_BARE_MODIFIERS = 6

_ABBREVIATIONS = frozenset(
    {
        "approx", "co", "corp", "dept", "dr", "est", "etc", "fig",
        "inc", "jr", "ltd", "mr", "mrs", "ms", "no", "prof", "sr",
        "st", "vs",
    }
)


class SelfContainmentError(ValueError):
    """Malformed retrieval unit, corpus case, or report input."""


class Verdict(Enum):
    PASS = "pass"
    FAIL = "fail"
    UNKNOWN = "unknown"


class ViolationKind(Enum):
    EMPTY_UNIT = "empty_unit"
    DANGLING_PRONOUN = "dangling_pronoun"
    BARE_DEFINITE_DESCRIPTION = "bare_definite_description"


def _exact_str(value: object, field: str, *, max_chars: int) -> str:
    if type(value) is not str:
        raise SelfContainmentError(
            f"{field} must be a str, got {type(value).__name__}"
        )
    if len(value) > max_chars:
        raise SelfContainmentError(
            f"{field} exceeds {max_chars} characters ({len(value)})"
        )
    try:
        value.encode("utf-8")
    except UnicodeEncodeError as exc:
        raise SelfContainmentError(f"{field} is not valid UTF-8 text") from exc
    return value


def _exact_int(value: object, field: str) -> int:
    if type(value) is not int:
        raise SelfContainmentError(
            f"{field} must be an int, got {type(value).__name__}"
        )
    return value


@dataclass(frozen=True)
class Violation:
    """One self-containment violation, located by sentence and token."""

    kind: ViolationKind
    sentence_index: int
    token_index: int
    surface: str

    def __post_init__(self) -> None:
        if type(self.kind) is not ViolationKind:
            raise SelfContainmentError("kind must be a ViolationKind")
        _exact_int(self.sentence_index, "sentence_index")
        _exact_int(self.token_index, "token_index")
        if self.sentence_index < 0 or self.token_index < 0:
            raise SelfContainmentError("violation indices must be >= 0")
        _exact_str(self.surface, "surface", max_chars=MAX_SURFACE_CHARS)

    def to_dict(self) -> dict[str, object]:
        return {
            "kind": self.kind.value,
            "sentence_index": self.sentence_index,
            "token_index": self.token_index,
            "surface": self.surface,
        }


@dataclass(frozen=True)
class RetrievalUnit:
    """One retrieval unit: text plus optional declared named entities.

    Declared entities are the caller's explicit statement of which
    names the unit contains; they are matched as exact token
    sequences (case-insensitive) and are the supported path for
    all-caps names and lowercase-styled names. A declaration cannot
    launder a bare description: an entity made only of "the", a
    pronoun, or a bare-description noun is refused.
    """

    unit_id: str
    text: str
    declared_entities: tuple[str, ...] = ()

    def __post_init__(self) -> None:
        _exact_str(self.unit_id, "unit_id", max_chars=MAX_UNIT_ID_CHARS)
        if not self.unit_id.strip():
            raise SelfContainmentError("unit_id must be non-empty")
        if self.unit_id != self.unit_id.strip():
            raise SelfContainmentError(
                "unit_id must not carry leading or trailing whitespace"
            )
        _exact_str(self.text, "text", max_chars=MAX_UNIT_CHARS)
        for ch in self.text:
            if ord(ch) < 0x20 and ch not in "\n\t\r":
                raise SelfContainmentError(
                    "text contains a control character"
                )
        if type(self.declared_entities) is not tuple:
            raise SelfContainmentError("declared_entities must be a tuple")
        if len(self.declared_entities) > MAX_DECLARED_ENTITIES:
            raise SelfContainmentError(
                f"declared_entities exceeds {MAX_DECLARED_ENTITIES} entries"
            )
        seen: set[str] = set()
        for entity in self.declared_entities:
            _exact_str(
                entity,
                "declared entity",
                max_chars=MAX_DECLARED_ENTITY_CHARS,
            )
            tokens = _word_tokens(entity)
            if not tokens:
                raise SelfContainmentError(
                    "declared entity must contain a word token"
                )
            lowered = [t.casefold() for t in tokens]
            if all(
                t == "the" or t in _PRONOUNS or t in _BARE_NOUNS
                for t in lowered
            ):
                raise SelfContainmentError(
                    "declared entity cannot be only a pronoun or bare "
                    f"description: {entity[:MAX_SURFACE_CHARS]!r}"
                )
            if any(t in _BARE_NOUNS for t in lowered):
                # A bare noun inside a declaration is only identified
                # by a name-like token beside it ("Microsoft company",
                # "NASA board"). A plain adjective ("big company")
                # identifies nothing, so the declaration would launder
                # the bare description it claims to name.
                def _name_like(surface: str) -> bool:
                    return (
                        _is_titlecase(surface)
                        or _is_mixed_case_name(surface)
                        or (len(surface) >= 2 and surface.isupper())
                    )

                others = [
                    surface
                    for surface, low in zip(tokens, lowered, strict=True)
                    if low not in _BARE_NOUNS
                ]
                if not others or not all(
                    _name_like(surface) for surface in others
                ):
                    raise SelfContainmentError(
                        "declared entity containing a bare-description "
                        "noun needs a name-like token beside it: "
                        f"{entity[:MAX_SURFACE_CHARS]!r}"
                    )
            key = " ".join(lowered)
            if key in seen:
                raise SelfContainmentError(
                    f"duplicate declared entity: {entity[:MAX_SURFACE_CHARS]!r}"
                )
            seen.add(key)


@dataclass(frozen=True)
class _Token:
    surface: str
    lowered: str
    sentence_index: int
    index_in_sentence: int
    is_alpha: bool


def _word_tokens(text: str) -> list[str]:
    """Word surfaces in text, via the same scanner the gate uses."""
    return [t.surface for t in _scan(text) if t.is_alpha]


def _scan(text: str) -> list[_Token]:
    """Scan word/number tokens and assign sentence indices.

    A token is a run of letters (with internal apostrophes or
    hyphens between letters) or a run of digits with internal
    decimal points between digits. Sentence terminators are . ! ?
    except after a known abbreviation, after a single-letter initial,
    or inside a decimal number (handled by the number scan).
    """
    tokens: list[_Token] = []
    sentence = 0
    index_in_sentence = 0
    i = 0
    n = len(text)
    while i < n:
        ch = text[i]
        if ch.isalpha():
            j = i
            while j < n:
                c = text[j]
                if c.isalpha() or (
                    c in "'’-"
                    and j > i
                    and j + 1 < n
                    and text[j + 1].isalpha()
                ):
                    j += 1
                else:
                    break
            surface = text[i:j]
            lowered = surface.casefold()
            # Contraction suffixes do not change the referring
            # expression: "they'll" is "they", "it'll" is "it",
            # "Microsoft's" is "microsoft".
            for suffix in ("'ll", "’ll", "'re", "’re", "'ve", "’ve",
                           "'d", "’d", "'m", "’m", "'s", "’s"):
                if lowered.endswith(suffix) and len(lowered) > len(suffix):
                    lowered = lowered[: -len(suffix)]
                    break
            tokens.append(
                _Token(surface, lowered, sentence, index_in_sentence, True)
            )
            index_in_sentence += 1
            i = j
        elif ch.isdigit():
            j = i
            while j < n and (
                text[j].isdigit()
                or (
                    text[j] == "."
                    and j + 1 < n
                    and text[j + 1].isdigit()
                )
            ):
                j += 1
            surface = text[i:j]
            tokens.append(
                _Token(surface, surface, sentence, index_in_sentence, False)
            )
            index_in_sentence += 1
            i = j
        elif ch in ".!?":
            last = tokens[-1] if tokens else None
            abbreviation = (
                ch == "."
                and last is not None
                and last.sentence_index == sentence
                and (
                    last.lowered in _ABBREVIATIONS
                    or (len(last.surface) == 1 and last.is_alpha)
                )
            )
            if not abbreviation and index_in_sentence > 0:
                sentence += 1
                index_in_sentence = 0
            i += 1
        else:
            i += 1
    return tokens


def _is_titlecase(surface: str) -> bool:
    # "Microsoft", "Nadella", "O'Brien": one leading capital, the
    # rest lowercase apart from a capital right after an apostrophe
    # or hyphen. "CEOs" is not titlecase: a plural acronym must not
    # manufacture a named entity that rescues its own bare noun.
    if len(surface) < 2 or not surface[0].isupper():
        return False
    if not any(c.islower() for c in surface):
        return False
    for i in range(1, len(surface)):
        if surface[i].isupper() and surface[i - 1] not in "'’-":
            return False
    return True


def _is_mixed_case_name(surface: str) -> bool:
    # McDonald, DeVos, iPhone, eBay: an uppercase letter after a
    # lowercase letter inside one token is a name signal that
    # sentence position cannot explain.
    seen_lower = False
    for c in surface:
        if c.islower():
            seen_lower = True
        elif c.isupper() and seen_lower:
            return True
    return False


@dataclass(frozen=True)
class _Assessment:
    verdict: Verdict
    violations: tuple[Violation, ...]
    sentence_count: int
    named_entities: tuple[str, ...]
    assessed: bool
    capitalization_informative: bool


def _assess(unit: RetrievalUnit) -> _Assessment:
    if not unit.text.strip():
        return _Assessment(
            verdict=Verdict.FAIL,
            violations=(
                Violation(ViolationKind.EMPTY_UNIT, 0, 0, ""),
            ),
            sentence_count=0,
            named_entities=(),
            assessed=True,
            capitalization_informative=True,
        )
    tokens = _scan(unit.text)
    alpha = [t for t in tokens if t.is_alpha]
    sentence_count = (
        max(t.sentence_index for t in tokens) + 1 if tokens else 0
    )
    if not alpha:
        return _Assessment(
            Verdict.UNKNOWN, (), sentence_count, (), False, True
        )
    latin = sum(
        1 for t in alpha if all(ord(c) < 0x250 for c in t.surface if c.isalpha())
    )
    if latin * 2 < len(alpha):
        return _Assessment(
            Verdict.UNKNOWN, (), sentence_count, (), False, True
        )

    titlecase_count = sum(1 for t in alpha if _is_titlecase(t.surface))
    capitalization_informative = not (
        len(alpha) >= 5 and titlecase_count * 5 > len(alpha) * 3
    )

    # Declared entities: exact token-sequence matches, case-insensitive.
    declared_spans: list[tuple[int, int]] = []  # (start, end) token pos
    lowered_seq = [t.lowered for t in tokens]
    for entity in unit.declared_entities:
        pattern = [t.casefold() for t in _word_tokens(entity)]
        if pattern and pattern[-1].endswith("'s"):
            pattern[-1] = pattern[-1][:-2]
        width = len(pattern)
        for start in range(len(tokens) - width + 1):
            if lowered_seq[start : start + width] == pattern and all(
                tokens[start + k].sentence_index
                == tokens[start].sentence_index
                for k in range(width)
            ):
                declared_spans.append((start, start + width))

    # Name tokens from capitalization.
    non_initial_titlecase = {
        t.lowered
        for t in alpha
        if t.index_in_sentence > 0 and _is_titlecase(t.surface)
    }
    name_positions: set[int] = set()
    for pos, token in enumerate(tokens):
        if not token.is_alpha or not capitalization_informative:
            continue
        corroborated = (
            token.index_in_sentence > 0
            or token.lowered in non_initial_titlecase
            or (
                pos + 1 < len(tokens)
                and tokens[pos + 1].sentence_index == token.sentence_index
                and _is_titlecase(tokens[pos + 1].surface)
            )
        )
        if _is_mixed_case_name(token.surface) or (
            _is_titlecase(token.surface) and corroborated
        ):
            name_positions.add(pos)
    for start, end in declared_spans:
        name_positions.update(range(start, end))

    # Named entity surfaces: maximal runs of adjacent name tokens in
    # one sentence, plus declared entities that matched.
    named: list[str] = []
    pos = 0
    while pos < len(tokens):
        if pos in name_positions:
            end = pos
            while (
                end + 1 < len(tokens)
                and end + 1 in name_positions
                and tokens[end + 1].sentence_index
                == tokens[pos].sentence_index
            ):
                end += 1
            surface = " ".join(t.surface for t in tokens[pos : end + 1])
            if surface not in named:
                named.append(surface[:MAX_DECLARED_ENTITY_CHARS])
            pos = end + 1
        else:
            pos += 1
    named_entities = tuple(named[:MAX_NAMED_ENTITIES])

    # Per-sentence name presence, and earliest name position.
    sentence_has_name: dict[int, bool] = {}
    for p in name_positions:
        sentence_has_name[tokens[p].sentence_index] = True

    violations: list[Violation] = []
    for pos, token in enumerate(tokens):
        if not token.is_alpha:
            continue
        demonstrative_that = (
            token.lowered == "that"
            and token.index_in_sentence == 0
            and pos + 1 < len(tokens)
            and tokens[pos + 1].sentence_index == token.sentence_index
            and (
                tokens[pos + 1].lowered in _THAT_VERB_FOLLOWERS
                or (
                    len(tokens[pos + 1].lowered) > 3
                    and tokens[pos + 1].lowered.endswith("ed")
                )
            )
        )
        if token.lowered in _PRONOUNS or demonstrative_that:
            antecedent = any(
                p < pos
                and tokens[p].sentence_index == token.sentence_index
                for p in name_positions
            )
            if not antecedent:
                violations.append(
                    Violation(
                        ViolationKind.DANGLING_PRONOUN,
                        token.sentence_index,
                        token.index_in_sentence,
                        token.surface[:MAX_SURFACE_CHARS],
                    )
                )
        if token.lowered in _BARE_DETERMINERS:
            for offset in range(1, _MAX_BARE_MODIFIERS + 2):
                nxt = pos + offset
                if nxt >= len(tokens):
                    break
                candidate = tokens[nxt]
                if candidate.sentence_index != token.sentence_index:
                    break
                if offset > 1:
                    # Intervening modifiers may carry any case: an
                    # acronym ("the U.S. CEO") or title-case text
                    # ("The Large Company ...") must not make the
                    # bare noun unreachable. Only clause-boundary
                    # words stop the scan.
                    between = tokens[nxt - 1]
                    if (
                        # A numeric modifier ("the 2024 CEO") is a
                        # modifier like any other; it must not make
                        # the bare noun unreachable.
                        not (between.is_alpha or between.surface[:1].isdigit())
                        or between.lowered in _NON_MODIFIERS
                        or between.lowered in _PRONOUNS
                    ):
                        break
                if candidate.lowered in _BARE_NOUNS:
                    if not sentence_has_name.get(token.sentence_index):
                        surface = " ".join(
                            t.surface for t in tokens[pos : nxt + 1]
                        )
                        violations.append(
                            Violation(
                                ViolationKind.BARE_DEFINITE_DESCRIPTION,
                                token.sentence_index,
                                token.index_in_sentence,
                                surface[:MAX_SURFACE_CHARS],
                            )
                        )
                    break

    verdict = Verdict.FAIL if violations else Verdict.PASS
    return _Assessment(
        verdict=verdict,
        violations=tuple(violations),
        sentence_count=sentence_count,
        named_entities=named_entities,
        assessed=True,
        capitalization_informative=capitalization_informative,
    )


@dataclass(frozen=True)
class UnitReport:
    """Gate verdict for one unit, bound to the unit it assessed.

    Construction recomputes the assessment from the unit and refuses
    a verdict, violation list, or named-entity list that does not
    match, so a passing report cannot be assembled by hand or by
    dataclasses.replace over a failing unit.
    """

    unit: RetrievalUnit
    verdict: Verdict
    violations: tuple[Violation, ...]
    sentence_count: int
    named_entities: tuple[str, ...]
    assessed: bool
    capitalization_informative: bool

    def __post_init__(self) -> None:
        if type(self.unit) is not RetrievalUnit:
            raise SelfContainmentError("unit must be a RetrievalUnit")
        if type(self.verdict) is not Verdict:
            raise SelfContainmentError("verdict must be a Verdict")
        if type(self.violations) is not tuple or any(
            type(v) is not Violation for v in self.violations
        ):
            raise SelfContainmentError("violations must be a tuple of Violation")
        _exact_int(self.sentence_count, "sentence_count")
        if type(self.named_entities) is not tuple or any(
            type(e) is not str for e in self.named_entities
        ):
            raise SelfContainmentError("named_entities must be a tuple of str")
        if type(self.assessed) is not bool:
            raise SelfContainmentError("assessed must be a bool")
        if type(self.capitalization_informative) is not bool:
            raise SelfContainmentError(
                "capitalization_informative must be a bool"
            )
        expected = _assess(self.unit)
        if (
            self.verdict is not expected.verdict
            or self.violations != expected.violations
            or self.sentence_count != expected.sentence_count
            or self.named_entities != expected.named_entities
            or self.assessed is not expected.assessed
            or self.capitalization_informative
            is not expected.capitalization_informative
        ):
            raise SelfContainmentError(
                "report does not match the assessment of its unit"
            )

    @property
    def unit_id(self) -> str:
        return self.unit.unit_id

    def to_dict(self) -> dict[str, object]:
        return {
            "unit_id": self.unit.unit_id,
            "verdict": self.verdict.value,
            "assessed": self.assessed,
            "sentence_count": self.sentence_count,
            "named_entities": list(self.named_entities),
            "capitalization_informative": self.capitalization_informative,
            "violations": [v.to_dict() for v in self.violations],
        }


def evaluate_unit(unit: RetrievalUnit) -> UnitReport:
    if type(unit) is not RetrievalUnit:
        raise SelfContainmentError("unit must be a RetrievalUnit")
    result = _assess(unit)
    return UnitReport(
        unit=unit,
        verdict=result.verdict,
        violations=result.violations,
        sentence_count=result.sentence_count,
        named_entities=result.named_entities,
        assessed=result.assessed,
        capitalization_informative=result.capitalization_informative,
    )


@dataclass(frozen=True)
class CorpusReport:
    """Aggregate gate verdict over a corpus of retrieval units."""

    reports: tuple[UnitReport, ...]
    verdict: Verdict
    pass_count: int
    fail_count: int
    unknown_count: int

    def __post_init__(self) -> None:
        if type(self.reports) is not tuple or any(
            type(r) is not UnitReport for r in self.reports
        ):
            raise SelfContainmentError("reports must be a tuple of UnitReport")
        if len(self.reports) > MAX_UNITS:
            raise SelfContainmentError(f"corpus exceeds {MAX_UNITS} units")
        ids = [r.unit_id for r in self.reports]
        if len(set(ids)) != len(ids):
            raise SelfContainmentError("duplicate unit_id in corpus")
        if type(self.verdict) is not Verdict:
            raise SelfContainmentError("verdict must be a Verdict")
        for field in ("pass_count", "fail_count", "unknown_count"):
            _exact_int(getattr(self, field), field)
        expected_pass = sum(
            1 for r in self.reports if r.verdict is Verdict.PASS
        )
        expected_fail = sum(
            1 for r in self.reports if r.verdict is Verdict.FAIL
        )
        expected_unknown = sum(
            1 for r in self.reports if r.verdict is Verdict.UNKNOWN
        )
        if (
            self.pass_count != expected_pass
            or self.fail_count != expected_fail
            or self.unknown_count != expected_unknown
        ):
            raise SelfContainmentError("corpus counts do not match reports")
        if expected_fail:
            expected_verdict = Verdict.FAIL
        elif expected_unknown or not self.reports:
            expected_verdict = Verdict.UNKNOWN
        else:
            expected_verdict = Verdict.PASS
        if self.verdict is not expected_verdict:
            raise SelfContainmentError("corpus verdict does not match reports")

    @property
    def total(self) -> int:
        return len(self.reports)

    @property
    def pass_rate(self) -> float | None:
        if not self.reports:
            return None
        return self.pass_count / len(self.reports)

    @property
    def unknown_rate(self) -> float | None:
        if not self.reports:
            return None
        return self.unknown_count / len(self.reports)

    def to_dict(self) -> dict[str, object]:
        return {
            "verdict": self.verdict.value,
            "total": self.total,
            "pass_count": self.pass_count,
            "fail_count": self.fail_count,
            "unknown_count": self.unknown_count,
            "pass_rate": self.pass_rate,
            "unknown_rate": self.unknown_rate,
            "units": [r.to_dict() for r in self.reports],
        }


def evaluate_corpus(units: tuple[RetrievalUnit, ...]) -> CorpusReport:
    if type(units) is not tuple:
        raise SelfContainmentError("units must be a tuple of RetrievalUnit")
    if len(units) > MAX_UNITS:
        raise SelfContainmentError(f"corpus exceeds {MAX_UNITS} units")
    reports = tuple(evaluate_unit(unit) for unit in units)
    return CorpusReport(
        reports=reports,
        verdict=(
            Verdict.FAIL
            if any(r.verdict is Verdict.FAIL for r in reports)
            else Verdict.UNKNOWN
            if any(r.verdict is Verdict.UNKNOWN for r in reports)
            or not reports
            else Verdict.PASS
        ),
        pass_count=sum(1 for r in reports if r.verdict is Verdict.PASS),
        fail_count=sum(1 for r in reports if r.verdict is Verdict.FAIL),
        unknown_count=sum(
            1 for r in reports if r.verdict is Verdict.UNKNOWN
        ),
    )


@dataclass(frozen=True)
class AdmissionResult:
    """Corpus-build admission: only PASS units are admitted.

    FAIL and UNKNOWN units are both rejected; the reports carry the
    reason per unit so the corpus builder can fix or drop them at
    build time instead of scoring around them at eval time.
    """

    admitted: tuple[RetrievalUnit, ...]
    reports: tuple[UnitReport, ...]

    def __post_init__(self) -> None:
        if type(self.admitted) is not tuple or any(
            type(u) is not RetrievalUnit for u in self.admitted
        ):
            raise SelfContainmentError(
                "admitted must be a tuple of RetrievalUnit"
            )
        if type(self.reports) is not tuple or any(
            type(r) is not UnitReport for r in self.reports
        ):
            raise SelfContainmentError("reports must be a tuple of UnitReport")
        ids = [r.unit_id for r in self.reports]
        if len(set(ids)) != len(ids):
            raise SelfContainmentError(
                "duplicate unit_id in admission reports"
            )
        expected = tuple(
            r.unit for r in self.reports if r.verdict is Verdict.PASS
        )
        if self.admitted != expected:
            raise SelfContainmentError(
                "admitted units do not match the PASS reports"
            )

    @property
    def rejected_ids(self) -> tuple[str, ...]:
        return tuple(
            r.unit_id for r in self.reports if r.verdict is not Verdict.PASS
        )


def partition_admissible(
    units: tuple[RetrievalUnit, ...],
) -> AdmissionResult:
    corpus = evaluate_corpus(units)
    return AdmissionResult(
        admitted=tuple(
            r.unit for r in corpus.reports if r.verdict is Verdict.PASS
        ),
        reports=corpus.reports,
    )


@dataclass(frozen=True)
class CorpusCase:
    units: tuple[RetrievalUnit, ...]

    def __post_init__(self) -> None:
        if type(self.units) is not tuple or any(
            type(u) is not RetrievalUnit for u in self.units
        ):
            raise SelfContainmentError("units must be a tuple of RetrievalUnit")
        if not self.units:
            raise SelfContainmentError("corpus case needs at least one unit")
        if len(self.units) > MAX_UNITS:
            raise SelfContainmentError(f"corpus exceeds {MAX_UNITS} units")
        ids = [u.unit_id for u in self.units]
        if len(set(ids)) != len(ids):
            raise SelfContainmentError("duplicate unit_id in corpus case")


def _reject_duplicate_keys(
    pairs: list[tuple[str, object]],
) -> dict[str, object]:
    result: dict[str, object] = {}
    for key, value in pairs:
        if key in result:
            raise SelfContainmentError(f"duplicate JSON key: {key[:64]!r}")
        result[key] = value
    return result


def case_from_json(payload: str) -> CorpusCase:
    """Parse a corpus case: {"units": [{"unit_id", "text",
    "declared_entities"?}, ...]}. Strict keys, exact types, bounded.
    """
    _exact_str(payload, "payload", max_chars=MAX_CASE_CHARS)
    try:
        data: object = json.loads(
            payload, object_pairs_hook=_reject_duplicate_keys
        )
    except SelfContainmentError:
        raise
    except (json.JSONDecodeError, RecursionError) as exc:
        raise SelfContainmentError(f"invalid JSON: {exc}") from exc
    if type(data) is not dict:
        raise SelfContainmentError("case must be a JSON object")
    if set(data) != {"units"}:
        raise SelfContainmentError("case must have exactly the 'units' key")
    raw_units = data["units"]
    if type(raw_units) is not list:
        raise SelfContainmentError("'units' must be a list")
    if not raw_units:
        raise SelfContainmentError("'units' must be non-empty")
    if len(raw_units) > MAX_UNITS:
        raise SelfContainmentError(f"corpus exceeds {MAX_UNITS} units")
    units: list[RetrievalUnit] = []
    for entry in raw_units:
        if type(entry) is not dict:
            raise SelfContainmentError("each unit must be a JSON object")
        if not {"unit_id", "text"} <= set(entry) <= {
            "unit_id",
            "text",
            "declared_entities",
        }:
            raise SelfContainmentError(
                "unit keys must be unit_id, text, and optionally "
                "declared_entities"
            )
        declared = entry.get("declared_entities", [])
        if type(declared) is not list or any(
            type(e) is not str for e in declared
        ):
            raise SelfContainmentError(
                "declared_entities must be a list of strings"
            )
        units.append(
            RetrievalUnit(
                unit_id=entry["unit_id"],
                text=entry["text"],
                declared_entities=tuple(declared),
            )
        )
    return CorpusCase(units=tuple(units))


def render_summary(report: CorpusReport) -> str:
    if type(report) is not CorpusReport:
        raise SelfContainmentError("report must be a CorpusReport")
    lines = [
        "Retrieval-unit self-containment pre-gate (arena#97)",
        (
            f"verdict: {report.verdict.value} "
            f"(pass {report.pass_count}, fail {report.fail_count}, "
            f"unknown {report.unknown_count}, total {report.total})"
        ),
        (
            "self_containment_pass_rate: "
            + (
                "unmeasured (empty corpus)"
                if report.pass_rate is None
                else f"{report.pass_rate:.4f}"
            )
        ),
        (
            "self_containment_unknown_rate: "
            + (
                "unmeasured (empty corpus)"
                if report.unknown_rate is None
                else f"{report.unknown_rate:.4f}"
            )
        ),
        (
            "assumptions: English lexicons; pronoun needs a named "
            "antecedent earlier in the same sentence; bare definite "
            "description needs a named entity in the same sentence; "
            "all-caps acronyms count as names only when declared; "
            "UNKNOWN units are not admitted"
        ),
    ]
    shown = 0
    for unit_report in report.reports:
        if unit_report.verdict is Verdict.PASS:
            continue
        if shown >= 50:
            lines.append(
                f"  ... and {report.fail_count + report.unknown_count - shown} "
                "more non-passing units"
            )
            break
        shown += 1
        if unit_report.verdict is Verdict.UNKNOWN:
            lines.append(
                f"  UNKNOWN {unit_report.unit_id}: not assessable "
                "(no alphabetic text or mostly non-Latin script)"
            )
        for violation in unit_report.violations[:20]:
            lines.append(
                f"  FAIL {unit_report.unit_id}: {violation.kind.value} "
                f"{violation.surface!r} at sentence "
                f"{violation.sentence_index}, token "
                f"{violation.token_index}"
            )
        if len(unit_report.violations) > 20:
            lines.append(
                f"  FAIL {unit_report.unit_id}: ... and "
                f"{len(unit_report.violations) - 20} more violations"
            )
    return "\n".join(lines)
