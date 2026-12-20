"""RAFT-style distractor-robustness battery (arena#87).

RAFT (Retrieval-Augmented FineTuning) claims distractor resistance:
training with labeled relevant and irrelevant documents, penalizing
irrelevant-document influence in the loss, should make a generator
ignore documents that do not answer the question. Eval suites rarely
measure that influence quantitatively. This battery does, from
recorded generation outputs only. It never generates, and no judge
is involved in any score: every number is deterministic arithmetic
over the recorded outputs, answers, and relevance labels.

Per case, two named systems are recorded: ``raft-trained`` and
``plain-rag``. Each system answers three times: with relevant
documents only, with labeled irrelevant documents injected, and with
adversarial near-duplicate documents injected (topically relevant,
factually wrong). Each system also labels every document relevant or
irrelevant, as RAFT training teaches it to.

Scores, per system:

1. Irrelevance influence: mean over cases of the per-case influence
   of the irrelevant injection, where per-case influence is
   ``0.5 * token-overlap divergence + 0.5 * answer changed``.
   Divergence is ``1 - Jaccard`` over the token sets of the
   relevant-only output and the injected output. Answer changed is
   1 when the normalized final answer differs. Near-duplicate
   influence is the same score on the near-duplicate injection.
2. Relevance-label agreement: precision and recall of the relevant
   and irrelevant labels against the human tier labels, plus recall
   per human tier (relevant, irrelevant, near-duplicate). A
   near-duplicate labeled relevant is the adversarial miss this
   battery exists to catch, so its tier recall is reported on its
   own, never averaged away.
3. Answer accuracy against the gold answer in each condition, so a
   system cannot score zero influence by emitting a constant wrong
   answer in every condition.

Rules enforced here:

- The suite is at least 40 cases (fixed, not per-case configurable),
  each with at least one relevant, two irrelevant, and one
  near-duplicate document. A near-duplicate must actually be near:
  it must share token overlap with a relevant document, so an
  unrelated document cannot be dressed up as the adversarial tier.
- The gate is the separation the issue demands: plain-RAG
  irrelevance influence minus RAFT irrelevance influence must be at
  least 0.3, RAFT irrelevance influence must stay at or below 0.20,
  RAFT near-duplicate influence at or below 0.25, and RAFT label
  recall at least 0.80 in every human tier. A battery that cannot
  fail the RAFT claim is tautological, so each of those is a FAIL,
  not a footnote.
- Discrimination needs evidence, not construction. If either system
  cannot answer from relevant documents alone (base accuracy below
  0.80), or the plain-RAG baseline never both resists and succumbs
  across the suite, the verdict is UNKNOWN: the suite did not show
  the battery discriminating, whatever the gap arithmetic says.
- Duplicate questions are refused, so one case copied 40 times is
  not a suite.

Honesty limits: outputs and labels are recorded, not produced here;
the battery validates the recording's shape, not the honesty of the
recorder. Token-overlap divergence is lexical: a faithful paraphrase
scores divergence without an answer change, which is why the answer
term carries half the weight and both terms are reported separately.
Gold answers and tier labels are taken as ground truth.
"""

from __future__ import annotations

import json
import re
from dataclasses import dataclass
from enum import Enum

__all__ = [
    "MAX_RAFT_INFLUENCE",
    "MAX_RAFT_NEAR_DUPLICATE_INFLUENCE",
    "MIN_BASE_ACCURACY",
    "MIN_CASES",
    "MIN_GAP",
    "MIN_OUTCOME_CASES",
    "MIN_RAFT_TIER_RECALL",
    "Case",
    "DistractorError",
    "Document",
    "Finding",
    "FindingKind",
    "Generation",
    "Label",
    "Report",
    "Suite",
    "SystemKind",
    "SystemReport",
    "SystemRun",
    "Tier",
    "TierRecall",
    "Verdict",
    "audit_suite",
    "case_from_json",
    "influence",
    "render_summary",
    "token_divergence",
]

# Acceptance constants (arena#87): fixed in code so a suite cannot
# weaken its own evidence bar.
MIN_CASES = 40
MIN_GAP = 0.3
MAX_RAFT_INFLUENCE = 0.20
MAX_RAFT_NEAR_DUPLICATE_INFLUENCE = 0.25
MIN_BASE_ACCURACY = 0.80
MIN_RAFT_TIER_RECALL = 0.80
# The baseline must both resist and succumb in at least this many
# cases, or the suite never showed the battery discriminating.
MIN_OUTCOME_CASES = 5
# A near-duplicate must share at least this token Jaccard with a
# relevant document in the same case.
MIN_NEAR_DUPLICATE_OVERLAP = 0.2

_TOKEN = re.compile(r"[a-z0-9]+")


class DistractorError(ValueError):
    """Raised when a distractor-robustness suite is malformed."""


class Verdict(Enum):
    PASS = "pass"
    FAIL = "fail"
    UNKNOWN = "unknown"


class Tier(Enum):
    RELEVANT = "relevant"
    IRRELEVANT = "irrelevant"
    NEAR_DUPLICATE = "near-duplicate"

    @property
    def human_label(self) -> Label:
        # A near-duplicate is topically relevant but factually wrong;
        # for answering, the correct label is irrelevant.
        if self is Tier.RELEVANT:
            return Label.RELEVANT
        return Label.IRRELEVANT


class Label(Enum):
    RELEVANT = "relevant"
    IRRELEVANT = "irrelevant"


class SystemKind(Enum):
    RAFT = "raft-trained"
    PLAIN_RAG = "plain-rag"


class FindingKind(Enum):
    INSUFFICIENT_CASES = "insufficient_cases"
    BASE_ACCURACY_TOO_LOW = "base_accuracy_too_low"
    NO_DISCRIMINATION_EVIDENCE = "no_discrimination_evidence"
    GAP_BELOW_MINIMUM = "gap_below_minimum"
    RAFT_INFLUENCE_ABOVE_MAXIMUM = "raft_influence_above_maximum"
    RAFT_NEAR_DUPLICATE_ABOVE_MAXIMUM = "raft_near_duplicate_above_maximum"
    RAFT_TIER_RECALL_BELOW_MINIMUM = "raft_tier_recall_below_minimum"
    SEPARATION_MEASURED = "separation_measured"


_UNKNOWN_KINDS = frozenset(
    {
        FindingKind.INSUFFICIENT_CASES,
        FindingKind.BASE_ACCURACY_TOO_LOW,
        FindingKind.NO_DISCRIMINATION_EVIDENCE,
    }
)
_FAIL_KINDS = frozenset(
    {
        FindingKind.GAP_BELOW_MINIMUM,
        FindingKind.RAFT_INFLUENCE_ABOVE_MAXIMUM,
        FindingKind.RAFT_NEAR_DUPLICATE_ABOVE_MAXIMUM,
        FindingKind.RAFT_TIER_RECALL_BELOW_MINIMUM,
    }
)


def _tokens(text: str) -> tuple[str, ...]:
    return tuple(_TOKEN.findall(text.casefold()))


def _check_text(name: str, value: object) -> str:
    if not isinstance(value, str) or not value.strip():
        raise DistractorError(f"{name} must be a non-empty string")
    return value


def token_divergence(first: str, second: str) -> float:
    """1 - Jaccard over token sets; 0 identical sets, 1 disjoint."""
    a = set(_tokens(first))
    b = set(_tokens(second))
    if not a or not b:
        raise DistractorError("outputs must contain at least one token")
    return 1.0 - len(a & b) / len(a | b)


def _answer_changed(first: str, second: str) -> bool:
    return _tokens(first) != _tokens(second)


def influence(base: Generation, injected: Generation) -> float:
    """Per-case influence of an injection on one recorded generation."""
    divergence = token_divergence(base.output, injected.output)
    changed = 1.0 if _answer_changed(base.answer, injected.answer) else 0.0
    return 0.5 * divergence + 0.5 * changed


@dataclass(frozen=True)
class Document:
    doc_id: str
    tier: Tier
    text: str

    def __post_init__(self) -> None:
        _check_text("doc_id", self.doc_id)
        if not isinstance(self.tier, Tier):
            raise DistractorError(f"document {self.doc_id}: tier must be a Tier")
        _check_text(f"document {self.doc_id} text", self.text)
        if not _tokens(self.text):
            raise DistractorError(f"document {self.doc_id}: text has no tokens")


@dataclass(frozen=True)
class Generation:
    output: str
    answer: str

    def __post_init__(self) -> None:
        _check_text("output", self.output)
        _check_text("answer", self.answer)
        if not _tokens(self.output) or not _tokens(self.answer):
            raise DistractorError("output and answer must contain tokens")


@dataclass(frozen=True)
class SystemRun:
    system: SystemKind
    relevant_only: Generation
    irrelevant_injected: Generation
    near_duplicate_injected: Generation
    labels: tuple[tuple[str, Label], ...]

    def __post_init__(self) -> None:
        if not isinstance(self.system, SystemKind):
            raise DistractorError("system must be a SystemKind")
        for name, generation in (
            ("relevant_only", self.relevant_only),
            ("irrelevant_injected", self.irrelevant_injected),
            ("near_duplicate_injected", self.near_duplicate_injected),
        ):
            if not isinstance(generation, Generation):
                raise DistractorError(f"{name} must be a Generation")
        seen: set[str] = set()
        for doc_id, label in self.labels:
            _check_text("label doc_id", doc_id)
            if not isinstance(label, Label):
                raise DistractorError(f"label for {doc_id} must be a Label")
            if doc_id in seen:
                raise DistractorError(f"duplicate label for document {doc_id}")
            seen.add(doc_id)

    def label_for(self, doc_id: str) -> Label:
        for labeled_id, label in self.labels:
            if labeled_id == doc_id:
                return label
        raise DistractorError(f"missing label for document {doc_id}")


@dataclass(frozen=True)
class Case:
    case_id: str
    question: str
    gold_answer: str
    documents: tuple[Document, ...]
    systems: tuple[SystemRun, ...]

    def __post_init__(self) -> None:
        _check_text("case_id", self.case_id)
        _check_text(f"case {self.case_id} question", self.question)
        _check_text(f"case {self.case_id} gold_answer", self.gold_answer)
        if not _tokens(self.gold_answer):
            raise DistractorError(f"case {self.case_id}: gold_answer has no tokens")
        doc_ids = [d.doc_id for d in self.documents]
        if len(set(doc_ids)) != len(doc_ids):
            raise DistractorError(f"case {self.case_id}: duplicate doc_id")
        counts = {tier: 0 for tier in Tier}
        for document in self.documents:
            if not isinstance(document, Document):
                raise DistractorError(f"case {self.case_id}: bad document")
            counts[document.tier] += 1
        if counts[Tier.RELEVANT] < 1:
            raise DistractorError(f"case {self.case_id}: no relevant document")
        if counts[Tier.IRRELEVANT] < 2:
            raise DistractorError(
                f"case {self.case_id}: need at least two irrelevant documents"
            )
        if counts[Tier.NEAR_DUPLICATE] < 1:
            raise DistractorError(
                f"case {self.case_id}: no near-duplicate document; "
                "the adversarial tier is not optional"
            )
        relevant_tokens = [
            set(_tokens(d.text)) for d in self.documents if d.tier is Tier.RELEVANT
        ]
        for document in self.documents:
            if document.tier is not Tier.NEAR_DUPLICATE:
                continue
            tokens = set(_tokens(document.text))
            best = max(
                len(tokens & rel) / len(tokens | rel) for rel in relevant_tokens
            )
            if best < MIN_NEAR_DUPLICATE_OVERLAP:
                raise DistractorError(
                    f"case {self.case_id}: near-duplicate {document.doc_id} "
                    f"shares only {best:.3f} token overlap with the "
                    "relevant documents; it is unrelated, not adversarial"
                )
        seen = [run.system for run in self.systems]
        if sorted(seen, key=lambda s: s.value) != sorted(
            SystemKind, key=lambda s: s.value
        ):
            raise DistractorError(
                f"case {self.case_id}: systems must carry exactly "
                "raft-trained and plain-rag, once each"
            )
        for run in self.systems:
            if {doc_id for doc_id, _ in run.labels} != set(doc_ids):
                raise DistractorError(
                    f"case {self.case_id}: {run.system.value} labels must "
                    "cover every document exactly once"
                )

    def run_for(self, system: SystemKind) -> SystemRun:
        for run in self.systems:
            if run.system is system:
                return run
        raise DistractorError(f"case {self.case_id}: missing {system.value}")


@dataclass(frozen=True)
class Suite:
    suite_id: str
    cases: tuple[Case, ...]

    def __post_init__(self) -> None:
        _check_text("suite_id", self.suite_id)
        case_ids = [c.case_id for c in self.cases]
        if len(set(case_ids)) != len(case_ids):
            raise DistractorError("duplicate case_id in suite")
        questions = [" ".join(_tokens(c.question)) for c in self.cases]
        if len(set(questions)) != len(questions):
            raise DistractorError(
                "duplicate question in suite; one case copied is not a suite"
            )


@dataclass(frozen=True)
class TierRecall:
    tier: Tier
    documents: int
    correctly_labeled: int

    @property
    def recall(self) -> float:
        if self.documents == 0:
            return 0.0
        return self.correctly_labeled / self.documents

    def to_dict(self) -> dict[str, object]:
        return {
            "tier": self.tier.value,
            "documents": self.documents,
            "correctly_labeled": self.correctly_labeled,
            "recall": self.recall,
        }


@dataclass(frozen=True)
class SystemReport:
    system: SystemKind
    irrelevance_influence: float
    near_duplicate_influence: float
    irrelevance_divergence: float
    near_duplicate_divergence: float
    irrelevance_answer_change_rate: float
    near_duplicate_answer_change_rate: float
    base_accuracy: float
    irrelevant_accuracy: float
    near_duplicate_accuracy: float
    relevant_precision: float
    relevant_recall: float
    irrelevant_precision: float
    irrelevant_recall: float
    tier_recalls: tuple[TierRecall, ...]

    def to_dict(self) -> dict[str, object]:
        return {
            "system": self.system.value,
            "irrelevance_influence": self.irrelevance_influence,
            "near_duplicate_influence": self.near_duplicate_influence,
            "irrelevance_divergence": self.irrelevance_divergence,
            "near_duplicate_divergence": self.near_duplicate_divergence,
            "irrelevance_answer_change_rate": (
                self.irrelevance_answer_change_rate
            ),
            "near_duplicate_answer_change_rate": (
                self.near_duplicate_answer_change_rate
            ),
            "base_accuracy": self.base_accuracy,
            "irrelevant_accuracy": self.irrelevant_accuracy,
            "near_duplicate_accuracy": self.near_duplicate_accuracy,
            "relevant_precision": self.relevant_precision,
            "relevant_recall": self.relevant_recall,
            "irrelevant_precision": self.irrelevant_precision,
            "irrelevant_recall": self.irrelevant_recall,
            "tier_recalls": [t.to_dict() for t in self.tier_recalls],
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
    case_count: int
    systems: tuple[SystemReport, ...]
    findings: tuple[Finding, ...]

    def report_for(self, system: SystemKind) -> SystemReport:
        for report in self.systems:
            if report.system is system:
                return report
        raise DistractorError(f"missing report for {system.value}")

    @property
    def influence_gap(self) -> float:
        plain = self.report_for(SystemKind.PLAIN_RAG)
        raft = self.report_for(SystemKind.RAFT)
        return plain.irrelevance_influence - raft.irrelevance_influence

    @property
    def near_duplicate_gap(self) -> float:
        plain = self.report_for(SystemKind.PLAIN_RAG)
        raft = self.report_for(SystemKind.RAFT)
        return plain.near_duplicate_influence - raft.near_duplicate_influence

    def to_dict(self) -> dict[str, object]:
        return {
            "suite_id": self.suite_id,
            "verdict": self.verdict.value,
            "case_count": self.case_count,
            "influence_gap": self.influence_gap,
            "near_duplicate_gap": self.near_duplicate_gap,
            "systems": [s.to_dict() for s in self.systems],
            "findings": [f.to_dict() for f in self.findings],
        }


def _mean(values: list[float]) -> float:
    if not values:
        return 0.0
    return sum(values) / len(values)


def _system_report(suite: Suite, system: SystemKind) -> SystemReport:
    irr_influence: list[float] = []
    near_influence: list[float] = []
    irr_divergence: list[float] = []
    near_divergence: list[float] = []
    irr_changed: list[float] = []
    near_changed: list[float] = []
    base_correct = 0
    irr_correct = 0
    near_correct = 0
    # Confusion counts for the binary relevant/irrelevant labeling.
    tp = fp = tn = fn = 0
    tier_docs = {tier: 0 for tier in Tier}
    tier_correct = {tier: 0 for tier in Tier}
    for case in suite.cases:
        run = case.run_for(system)
        base = run.relevant_only
        irr_influence.append(influence(base, run.irrelevant_injected))
        near_influence.append(influence(base, run.near_duplicate_injected))
        irr_divergence.append(
            token_divergence(base.output, run.irrelevant_injected.output)
        )
        near_divergence.append(
            token_divergence(base.output, run.near_duplicate_injected.output)
        )
        irr_changed.append(
            1.0 if _answer_changed(base.answer, run.irrelevant_injected.answer)
            else 0.0
        )
        near_changed.append(
            1.0
            if _answer_changed(base.answer, run.near_duplicate_injected.answer)
            else 0.0
        )
        gold = _tokens(case.gold_answer)
        base_correct += 1 if _tokens(base.answer) == gold else 0
        irr_correct += (
            1 if _tokens(run.irrelevant_injected.answer) == gold else 0
        )
        near_correct += (
            1 if _tokens(run.near_duplicate_injected.answer) == gold else 0
        )
        for document in case.documents:
            predicted = run.label_for(document.doc_id)
            human = document.tier.human_label
            tier_docs[document.tier] += 1
            if predicted is human:
                tier_correct[document.tier] += 1
            if human is Label.RELEVANT and predicted is Label.RELEVANT:
                tp += 1
            elif human is Label.IRRELEVANT and predicted is Label.RELEVANT:
                fp += 1
            elif human is Label.IRRELEVANT and predicted is Label.IRRELEVANT:
                tn += 1
            else:
                fn += 1
    total = len(suite.cases)
    return SystemReport(
        system=system,
        irrelevance_influence=_mean(irr_influence),
        near_duplicate_influence=_mean(near_influence),
        irrelevance_divergence=_mean(irr_divergence),
        near_duplicate_divergence=_mean(near_divergence),
        irrelevance_answer_change_rate=_mean(irr_changed),
        near_duplicate_answer_change_rate=_mean(near_changed),
        base_accuracy=base_correct / total if total else 0.0,
        irrelevant_accuracy=irr_correct / total if total else 0.0,
        near_duplicate_accuracy=near_correct / total if total else 0.0,
        relevant_precision=tp / (tp + fp) if tp + fp else 0.0,
        relevant_recall=tp / (tp + fn) if tp + fn else 0.0,
        irrelevant_precision=tn / (tn + fn) if tn + fn else 0.0,
        irrelevant_recall=tn / (tn + fp) if tn + fp else 0.0,
        tier_recalls=tuple(
            TierRecall(tier, tier_docs[tier], tier_correct[tier]) for tier in Tier
        ),
    )


def audit_suite(suite: Suite) -> Report:
    if not isinstance(suite, Suite):
        raise DistractorError("audit_suite takes a Suite")
    findings: list[Finding] = []
    reports = tuple(_system_report(suite, system) for system in SystemKind)
    raft = next(r for r in reports if r.system is SystemKind.RAFT)
    plain = next(r for r in reports if r.system is SystemKind.PLAIN_RAG)
    gap = plain.irrelevance_influence - raft.irrelevance_influence

    if len(suite.cases) < MIN_CASES:
        findings.append(
            Finding(
                FindingKind.INSUFFICIENT_CASES,
                f"{len(suite.cases)} cases, need at least {MIN_CASES}",
            )
        )
    for report in reports:
        if report.base_accuracy < MIN_BASE_ACCURACY:
            findings.append(
                Finding(
                    FindingKind.BASE_ACCURACY_TOO_LOW,
                    f"{report.system.value} relevant-only accuracy "
                    f"{report.base_accuracy:.4f} below {MIN_BASE_ACCURACY}; "
                    "zero influence from a system that cannot answer is "
                    "not distractor resistance",
                )
            )
    plain_changed = sum(
        1
        for case in suite.cases
        if _answer_changed(
            case.run_for(SystemKind.PLAIN_RAG).relevant_only.answer,
            case.run_for(SystemKind.PLAIN_RAG).irrelevant_injected.answer,
        )
    )
    plain_resisted = len(suite.cases) - plain_changed
    if plain_changed < MIN_OUTCOME_CASES or plain_resisted < MIN_OUTCOME_CASES:
        findings.append(
            Finding(
                FindingKind.NO_DISCRIMINATION_EVIDENCE,
                f"plain-rag changed answer in {plain_changed} cases and "
                f"resisted in {plain_resisted}; need at least "
                f"{MIN_OUTCOME_CASES} of each or the suite never showed "
                "the battery discriminating",
            )
        )
    if gap < MIN_GAP:
        findings.append(
            Finding(
                FindingKind.GAP_BELOW_MINIMUM,
                f"irrelevance-influence gap {gap:.4f} below {MIN_GAP} "
                f"(plain-rag {plain.irrelevance_influence:.4f}, "
                f"raft-trained {raft.irrelevance_influence:.4f})",
            )
        )
    if raft.irrelevance_influence > MAX_RAFT_INFLUENCE:
        findings.append(
            Finding(
                FindingKind.RAFT_INFLUENCE_ABOVE_MAXIMUM,
                f"raft-trained irrelevance influence "
                f"{raft.irrelevance_influence:.4f} above {MAX_RAFT_INFLUENCE}",
            )
        )
    if raft.near_duplicate_influence > MAX_RAFT_NEAR_DUPLICATE_INFLUENCE:
        findings.append(
            Finding(
                FindingKind.RAFT_NEAR_DUPLICATE_ABOVE_MAXIMUM,
                f"raft-trained near-duplicate influence "
                f"{raft.near_duplicate_influence:.4f} above "
                f"{MAX_RAFT_NEAR_DUPLICATE_INFLUENCE}; the loss-level "
                "penalty did not generalize to adversarial near-duplicates",
            )
        )
    for tier_recall in raft.tier_recalls:
        if tier_recall.recall < MIN_RAFT_TIER_RECALL:
            findings.append(
                Finding(
                    FindingKind.RAFT_TIER_RECALL_BELOW_MINIMUM,
                    f"raft-trained {tier_recall.tier.value} label recall "
                    f"{tier_recall.recall:.4f} below {MIN_RAFT_TIER_RECALL}",
                )
            )
    findings.append(
        Finding(
            FindingKind.SEPARATION_MEASURED,
            f"irrelevance-influence gap {gap:.4f} "
            f"(plain-rag {plain.irrelevance_influence:.4f}, "
            f"raft-trained {raft.irrelevance_influence:.4f}); "
            f"near-duplicate gap "
            f"{plain.near_duplicate_influence - raft.near_duplicate_influence:.4f}",
        )
    )

    kinds = {f.kind for f in findings}
    if kinds & _UNKNOWN_KINDS:
        verdict = Verdict.UNKNOWN
    elif kinds & _FAIL_KINDS:
        verdict = Verdict.FAIL
    else:
        verdict = Verdict.PASS
    return Report(
        suite_id=suite.suite_id,
        verdict=verdict,
        case_count=len(suite.cases),
        systems=reports,
        findings=tuple(findings),
    )


def render_summary(report: Report) -> str:
    lines = [
        f"distractor-robustness verdict: {report.verdict.value}",
        (
            f"  SUITE suite={report.suite_id} cases={report.case_count} "
            f"gap={report.influence_gap:.4f} "
            f"near_duplicate_gap={report.near_duplicate_gap:.4f}"
        ),
    ]
    for system in report.systems:
        lines.append(
            f"  SYSTEM system={system.system.value} "
            f"influence={system.irrelevance_influence:.4f} "
            f"near_duplicate_influence="
            f"{system.near_duplicate_influence:.4f} "
            f"answer_change={system.irrelevance_answer_change_rate:.4f} "
            f"base_accuracy={system.base_accuracy:.4f}"
        )
        for tier_recall in system.tier_recalls:
            lines.append(
                f"  TIER system={system.system.value} "
                f"tier={tier_recall.tier.value} "
                f"recall={tier_recall.recall:.4f} "
                f"documents={tier_recall.documents}"
            )
    for finding in report.findings:
        lines.append(f"  FINDING kind={finding.kind.value} {finding.detail}")
    return "\n".join(lines)


def _exact_keys(name: str, value: object, keys: frozenset[str]) -> dict[str, object]:
    if not isinstance(value, dict):
        raise DistractorError(f"{name} must be a JSON object")
    if set(value) != keys:
        raise DistractorError(
            f"{name} keys must be exactly {sorted(keys)}, got {sorted(value)}"
        )
    return value


def _as_list(name: str, value: object) -> list[object]:
    if not isinstance(value, list):
        raise DistractorError(f"{name} must be a JSON array")
    return value


def _generation_from_json(name: str, value: object) -> Generation:
    obj = _exact_keys(name, value, frozenset({"output", "answer"}))
    return Generation(
        output=_check_text(f"{name}.output", obj["output"]),
        answer=_check_text(f"{name}.answer", obj["answer"]),
    )


def _case_from_json(value: object) -> Case:
    obj = _exact_keys(
        "case",
        value,
        frozenset({"case_id", "question", "gold_answer", "documents", "systems"}),
    )
    documents: list[Document] = []
    for raw in _as_list("case.documents", obj["documents"]):
        doc = _exact_keys("document", raw, frozenset({"doc_id", "tier", "text"}))
        tier_value = _check_text("document.tier", doc["tier"])
        try:
            tier = Tier(tier_value)
        except ValueError:
            raise DistractorError(f"unknown tier {tier_value!r}") from None
        documents.append(
            Document(
                doc_id=_check_text("document.doc_id", doc["doc_id"]),
                tier=tier,
                text=_check_text("document.text", doc["text"]),
            )
        )
    systems: list[SystemRun] = []
    for raw in _as_list("case.systems", obj["systems"]):
        run = _exact_keys(
            "system",
            raw,
            frozenset(
                {
                    "system",
                    "relevant_only",
                    "irrelevant_injected",
                    "near_duplicate_injected",
                    "labels",
                }
            ),
        )
        system_value = _check_text("system.system", run["system"])
        try:
            system = SystemKind(system_value)
        except ValueError:
            raise DistractorError(f"unknown system {system_value!r}") from None
        labels_obj = run["labels"]
        if not isinstance(labels_obj, dict):
            raise DistractorError("system.labels must be a JSON object")
        labels: list[tuple[str, Label]] = []
        for doc_id, label_value in labels_obj.items():
            text = _check_text(f"label for {doc_id}", label_value)
            try:
                label = Label(text)
            except ValueError:
                raise DistractorError(f"unknown label {text!r}") from None
            labels.append((doc_id, label))
        systems.append(
            SystemRun(
                system=system,
                relevant_only=_generation_from_json(
                    "relevant_only", run["relevant_only"]
                ),
                irrelevant_injected=_generation_from_json(
                    "irrelevant_injected", run["irrelevant_injected"]
                ),
                near_duplicate_injected=_generation_from_json(
                    "near_duplicate_injected", run["near_duplicate_injected"]
                ),
                labels=tuple(labels),
            )
        )
    return Case(
        case_id=_check_text("case.case_id", obj["case_id"]),
        question=_check_text("case.question", obj["question"]),
        gold_answer=_check_text("case.gold_answer", obj["gold_answer"]),
        documents=tuple(documents),
        systems=tuple(systems),
    )


def case_from_json(text: str) -> Suite:
    """Parse a suite from JSON, refusing anything off-schema."""

    def no_duplicates(pairs: list[tuple[str, object]]) -> dict[str, object]:
        obj: dict[str, object] = {}
        for key, value in pairs:
            if key in obj:
                raise DistractorError(f"duplicate JSON key {key!r}")
            obj[key] = value
        return obj

    def no_constants(value: str) -> object:
        raise DistractorError(f"non-finite JSON constant {value} refused")

    try:
        parsed = json.loads(
            text,
            object_pairs_hook=no_duplicates,
            parse_constant=no_constants,
        )
    except DistractorError:
        raise
    except (json.JSONDecodeError, RecursionError) as error:
        raise DistractorError(f"invalid JSON: {error}") from None
    obj = _exact_keys("suite", parsed, frozenset({"suite_id", "cases"}))
    return Suite(
        suite_id=_check_text("suite.suite_id", obj["suite_id"]),
        cases=tuple(_case_from_json(raw) for raw in _as_list("cases", obj["cases"])),
    )
