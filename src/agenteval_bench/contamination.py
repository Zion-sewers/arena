"""Contamination triage pipeline for gate-driving eval suites (arena#74).

Leakage is a spectrum, not a boolean, and it is a property of a slice,
not of a dataset. This module runs three detection tiers over a
training corpus and an eval corpus and emits a versioned report that
gates progression:

1. Exact overlap: content-hash match at document/example level.
   Severity high, always. Response: remove the overlap, regenerate
   the impacted eval slices, rerun gates.
2. Near-duplicate overlap: fuzzy match on normalized text (lowercase,
   punctuation and whitespace normalized, caller-declared boilerplate
   stripped) to catch template reuse with different token values.
   The similarity threshold is calibrated on a reviewed sample for
   the dataset at hand, never a global constant. Without a
   calibration the tier does not run and the report is UNKNOWN:
   an uncalibrated pipeline must not mint a clean verdict.
3. Paraphrase overlap: embedding similarity, run only on high-risk
   slices and gate-driving suites (embeddings over-flag short texts,
   so running them everywhere buys noise). The embedder is injected
   by the caller; this module bundles no model. If high-risk or
   gate-driving items exist and no embedder is supplied, the report
   is UNKNOWN, not PASS.

Blocking rule: any exact overlap blocks progression. Near-duplicate
and paraphrase overlap block when they touch a high-risk slice or a
gate-driving suite; small near-duplicate overlap confined to low-risk
non-gate slices is reported, with its mandatory response, but does
not block. UNKNOWN always blocks: absence of measurement is not
evidence of absence of leakage.

Gate-driving suites additionally require a versioned holdout split
(:class:`HoldoutRegistry`): holdout items are never used for training
decisions, a refresh requires a recorded justification and a strictly
increasing version, and training material that intersects a holdout
(by id or content hash) is a blocking violation.

The report is a versioned release artifact: schema version, dataset
id, corpus digests, the calibration it used, per-slice summaries, and
a deterministic report digest over its inputs and findings, so two
runs over the same inputs produce the same artifact identity.

Pairwise comparison is O(len(train) * len(eval)) per tier. That is
the honest cost of exact pairwise triage at bench scale; callers with
large corpora should shard by slice before calling.
"""

from __future__ import annotations

import hashlib
import json
import math
import re
from collections.abc import Callable, Iterable, Mapping, Sequence
from dataclasses import dataclass
from enum import Enum

SCHEMA_VERSION = "1.0"

Embedder = Callable[[str], Sequence[float]]


class ContaminationError(ValueError):
    """Raised when contamination inputs are malformed or unusable."""


class SliceRisk(Enum):
    LOW = "low"
    HIGH = "high"


class OverlapTier(Enum):
    EXACT = "exact"
    NEAR_DUPLICATE = "near_duplicate"
    PARAPHRASE = "paraphrase"


class Severity(Enum):
    MEDIUM = "medium"
    HIGH = "high"


class RequiredResponse(Enum):
    REMOVE_AND_RERUN = "remove_overlap_regenerate_slice_rerun_gates"
    DEDUPE_OR_REWEIGHT_AND_RERUN = "dedupe_or_reweight_refresh_slice_rerun_gates"
    STRENGTHEN_AND_RERUN = "new_paraphrases_or_holdouts_robustness_gates_rerun"


class ReportStatus(Enum):
    PASS = "pass"
    BLOCKED = "blocked"
    UNKNOWN = "unknown"


@dataclass(frozen=True)
class TrainDoc:
    doc_id: str
    text: str


@dataclass(frozen=True)
class EvalDoc:
    doc_id: str
    text: str
    slice_name: str
    risk: SliceRisk
    suite: str
    gate_driving: bool = False


@dataclass(frozen=True)
class ReviewedPair:
    """One human-reviewed pair used to calibrate the near-duplicate tier."""

    left_text: str
    right_text: str
    is_duplicate: bool


@dataclass(frozen=True)
class ThresholdCalibration:
    """Near-duplicate threshold calibrated on a reviewed sample.

    Carries its provenance (dataset, sample size, class balance, the
    F1 achieved on the reviewed sample) so a report can show why this
    threshold, for this dataset, instead of quoting a universal
    constant.
    """

    dataset_id: str
    threshold: float
    sample_size: int
    positives: int
    negatives: int
    f1: float
    boilerplate: tuple[str, ...] = ()

    def __post_init__(self) -> None:
        # A calibration object is evidence, not a bare number: refuse
        # shapes no reviewed sample could have produced, so a forged
        # threshold (out of range, empty sample, one class) cannot
        # mint a clean verdict through the library boundary.
        if not self.dataset_id.strip():
            raise ContaminationError("calibration dataset_id must be non-empty")
        if not (math.isfinite(self.threshold) and 0.0 <= self.threshold <= 1.0):
            raise ContaminationError("calibration threshold must be in [0, 1]")
        if self.positives < 1 or self.negatives < 1:
            raise ContaminationError(
                "calibration must rest on both duplicate and "
                "non-duplicate reviewed pairs"
            )
        if self.sample_size != self.positives + self.negatives:
            raise ContaminationError(
                "calibration sample_size must equal positives + negatives"
            )
        if not (math.isfinite(self.f1) and 0.0 <= self.f1 <= 1.0):
            raise ContaminationError("calibration f1 must be in [0, 1]")

    def to_dict(self) -> dict[str, object]:
        return {
            "dataset_id": self.dataset_id,
            "threshold": self.threshold,
            "sample_size": self.sample_size,
            "positives": self.positives,
            "negatives": self.negatives,
            "f1": self.f1,
            "boilerplate": list(self.boilerplate),
        }


@dataclass(frozen=True)
class Finding:
    tier: OverlapTier
    train_id: str
    eval_id: str
    slice_name: str
    risk: SliceRisk
    suite: str
    gate_driving: bool
    similarity: float
    severity: Severity
    response: RequiredResponse
    blocking: bool

    def to_dict(self) -> dict[str, object]:
        return {
            "tier": self.tier.value,
            "train_id": self.train_id,
            "eval_id": self.eval_id,
            "slice": self.slice_name,
            "risk": self.risk.value,
            "suite": self.suite,
            "gate_driving": self.gate_driving,
            "similarity": self.similarity,
            "severity": self.severity.value,
            "response": self.response.value,
            "blocking": self.blocking,
        }


@dataclass(frozen=True)
class SliceSummary:
    slice_name: str
    risk: SliceRisk
    eval_docs: int
    findings: int
    blocking_findings: int

    def to_dict(self) -> dict[str, object]:
        return {
            "slice": self.slice_name,
            "risk": self.risk.value,
            "eval_docs": self.eval_docs,
            "findings": self.findings,
            "blocking_findings": self.blocking_findings,
        }


@dataclass(frozen=True)
class HoldoutSplit:
    suite: str
    version: int
    item_ids: tuple[str, ...]
    content_hashes: tuple[str, ...]
    justification: str

    @property
    def digest(self) -> str:
        payload = json.dumps(
            {
                "suite": self.suite,
                "version": self.version,
                "item_ids": list(self.item_ids),
                "content_hashes": list(self.content_hashes),
            },
            sort_keys=True,
        )
        return hashlib.sha256(payload.encode("utf-8")).hexdigest()

    def to_dict(self) -> dict[str, object]:
        return {
            "suite": self.suite,
            "version": self.version,
            "item_ids": list(self.item_ids),
            "content_hashes": list(self.content_hashes),
            "justification": self.justification,
            "digest": self.digest,
        }


class HoldoutRegistry:
    """Versioned holdout splits for gate-driving suites.

    A holdout is refreshed only when new behavioral requirements
    justify it: registering version N+1 requires a non-empty
    justification, versions increase strictly, and every registered
    version stays auditable. Holdout items must never be used for
    training decisions; :meth:`audit_training_use` flags training
    material that intersects any current holdout by id or content.
    """

    def __init__(self) -> None:
        self._splits: dict[str, list[HoldoutSplit]] = {}

    def register(
        self,
        suite: str,
        version: int,
        items: Sequence[EvalDoc],
        justification: str,
    ) -> HoldoutSplit:
        if not suite.strip():
            raise ContaminationError("holdout suite must be non-empty")
        if version < 1:
            raise ContaminationError("holdout version must be >= 1")
        if not items:
            raise ContaminationError("holdout split must contain at least one item")
        if not justification.strip():
            raise ContaminationError(
                "holdout registration requires a justification; "
                "refresh only when new behavioral requirements justify it"
            )
        for item in items:
            if item.suite != suite or not item.gate_driving:
                raise ContaminationError(
                    f"holdout item {item.doc_id!r} does not belong to "
                    f"gate-driving suite {suite!r}; a holdout protects "
                    "the suite its items actually gate"
                )
        ids = [item.doc_id for item in items]
        if len(set(ids)) != len(ids):
            raise ContaminationError("holdout item ids must be unique")
        for item in items:
            _require_text(item.doc_id, item.text)
        existing = self._splits.get(suite, [])
        if existing and version <= existing[-1].version:
            raise ContaminationError(
                f"holdout version for {suite!r} must increase strictly "
                f"(current {existing[-1].version}, got {version})"
            )
        split = HoldoutSplit(
            suite=suite,
            version=version,
            item_ids=tuple(sorted(ids)),
            content_hashes=tuple(sorted(content_hash(item.text) for item in items)),
            justification=justification,
        )
        self._splits.setdefault(suite, []).append(split)
        return split

    def latest(self, suite: str) -> HoldoutSplit | None:
        splits = self._splits.get(suite)
        return splits[-1] if splits else None

    def history(self, suite: str) -> tuple[HoldoutSplit, ...]:
        return tuple(self._splits.get(suite, ()))

    def audit_training_use(self, train: Sequence[TrainDoc]) -> tuple[str, ...]:
        """Return violations where training material touches a holdout."""
        # Every version, not only the latest: refreshing a holdout
        # must not make the previous version's items trainable.
        # "Never used for training decisions" has no expiry.
        violations: list[str] = []
        for suite in sorted(self._splits):
            for split in self._splits[suite]:
                holdout_ids = set(split.item_ids)
                holdout_hashes = set(split.content_hashes)
                for doc in train:
                    if doc.doc_id in holdout_ids:
                        violations.append(
                            f"train doc {doc.doc_id!r} is a holdout item of "
                            f"suite {suite!r} v{split.version} used for training"
                        )
                    elif content_hash(doc.text) in holdout_hashes:
                        violations.append(
                            f"train doc {doc.doc_id!r} content matches a "
                            f"holdout item of suite {suite!r} v{split.version}"
                        )
        return tuple(violations)

    def manifest(self) -> tuple[HoldoutSplit, ...]:
        """Full version history, so the report artifact shows every
        holdout version that training was audited against."""
        return tuple(
            split
            for suite in sorted(self._splits)
            for split in self._splits[suite]
        )


@dataclass(frozen=True)
class ContaminationReport:
    dataset_id: str
    status: ReportStatus
    findings: tuple[Finding, ...]
    slices: tuple[SliceSummary, ...]
    calibration: ThresholdCalibration | None
    holdouts: tuple[HoldoutSplit, ...]
    holdout_violations: tuple[str, ...]
    unknown_reasons: tuple[str, ...]
    train_docs: int
    eval_docs: int
    train_digest: str
    eval_digest: str
    paraphrase_threshold: float | None = None
    embedder_id: str | None = None
    boilerplate: tuple[str, ...] = ()
    schema_version: str = SCHEMA_VERSION

    @property
    def progression_blocked(self) -> bool:
        return self.status is not ReportStatus.PASS

    @property
    def blocking_findings(self) -> tuple[Finding, ...]:
        return tuple(f for f in self.findings if f.blocking)

    @property
    def blocking_overlap_rate(self) -> float | None:
        """Eval docs with a blocking finding, per eval doc."""
        if self.eval_docs == 0 or self.status is ReportStatus.UNKNOWN:
            # No measured-looking zero for a tier that never ran.
            return None
        blocked_ids = {f.eval_id for f in self.blocking_findings}
        return len(blocked_ids) / self.eval_docs

    def tier_counts(self) -> dict[str, int]:
        counts = {tier.value: 0 for tier in OverlapTier}
        for finding in self.findings:
            counts[finding.tier.value] += 1
        return counts

    @property
    def digest(self) -> str:
        payload = json.dumps(self._digest_payload(), sort_keys=True)
        return hashlib.sha256(payload.encode("utf-8")).hexdigest()

    def _digest_payload(self) -> dict[str, object]:
        return {
            "schema_version": self.schema_version,
            "dataset_id": self.dataset_id,
            "status": self.status.value,
            "train_digest": self.train_digest,
            "eval_digest": self.eval_digest,
            "calibration": self.calibration.to_dict() if self.calibration else None,
            "findings": [f.to_dict() for f in self.findings],
            "holdouts": [
                {"suite": h.suite, "version": h.version, "digest": h.digest}
                for h in self.holdouts
            ],
            "holdout_violations": list(self.holdout_violations),
            "unknown_reasons": list(self.unknown_reasons),
            "paraphrase_threshold": self.paraphrase_threshold,
            "embedder_id": self.embedder_id,
            "boilerplate": list(self.boilerplate),
            "slices": [s.to_dict() for s in self.slices],
        }

    def to_dict(self) -> dict[str, object]:
        return {
            "schema_version": self.schema_version,
            "report_digest": self.digest,
            "dataset_id": self.dataset_id,
            "status": self.status.value,
            "progression_blocked": self.progression_blocked,
            "train_docs": self.train_docs,
            "eval_docs": self.eval_docs,
            "train_digest": self.train_digest,
            "eval_digest": self.eval_digest,
            "calibration": self.calibration.to_dict() if self.calibration else None,
            "tier_counts": self.tier_counts(),
            "blocking_overlap_rate": self.blocking_overlap_rate,
            "findings": [f.to_dict() for f in self.findings],
            "slices": [s.to_dict() for s in self.slices],
            "holdouts": [h.to_dict() for h in self.holdouts],
            "holdout_violations": list(self.holdout_violations),
            "unknown_reasons": list(self.unknown_reasons),
            "paraphrase_threshold": self.paraphrase_threshold,
            "embedder_id": self.embedder_id,
            "boilerplate": list(self.boilerplate),
        }


def content_hash(text: str) -> str:
    """Exact-overlap hash: line endings normalized, nothing else.

    Case or whitespace differences are not exact overlap; they belong
    to the near-duplicate tier.
    """
    normalized = text.replace("\r\n", "\n").replace("\r", "\n")
    return hashlib.sha256(normalized.encode("utf-8")).hexdigest()


# Unicode letters/digits: non-Latin corpora tokenize too.
_TOKEN_RE = re.compile(r"[^\W_]+", re.UNICODE)


def normalize_tokens(text: str, boilerplate: Iterable[str] = ()) -> tuple[str, ...]:
    """Lowercase token stream with declared boilerplate phrases stripped."""
    tokens = _TOKEN_RE.findall(text.lower())
    phrases = [
        tuple(_TOKEN_RE.findall(phrase.lower()))
        for phrase in boilerplate
    ]
    phrases = [p for p in phrases if p]
    if not phrases:
        return tuple(tokens)
    stripped: list[str] = []
    i = 0
    while i < len(tokens):
        matched = 0
        for phrase in phrases:
            if tuple(tokens[i : i + len(phrase)]) == phrase:
                matched = max(matched, len(phrase))
        if matched:
            i += matched
        else:
            stripped.append(tokens[i])
            i += 1
    return tuple(stripped)


def normalized_similarity(
    left: str, right: str, boilerplate: Iterable[str] = ()
) -> float:
    """Token-set Jaccard similarity on normalized text, in [0, 1]."""
    left_set = set(normalize_tokens(left, boilerplate))
    right_set = set(normalize_tokens(right, boilerplate))
    if not left_set and not right_set:
        # No tokens on either side is no evidence of duplication;
        # identical texts are the exact tier's job.
        return 0.0
    if not left_set or not right_set:
        return 0.0
    return len(left_set & right_set) / len(left_set | right_set)


def calibrate_threshold(
    reviewed: Sequence[ReviewedPair],
    dataset_id: str,
    boilerplate: Iterable[str] = (),
) -> ThresholdCalibration:
    """Calibrate the near-duplicate threshold on a reviewed sample.

    Chooses the threshold maximizing F1 on the reviewed pairs; ties
    break toward the lower threshold (more detection, fail-closed).
    Both classes must be present: a sample with no reviewed
    duplicates or no reviewed non-duplicates cannot calibrate
    anything, and pretending otherwise would mint a constant.
    """
    if not dataset_id.strip():
        raise ContaminationError("calibration dataset_id must be non-empty")
    boiler = tuple(boilerplate)
    scored: list[tuple[float, bool]] = [
        (normalized_similarity(p.left_text, p.right_text, boiler), p.is_duplicate)
        for p in reviewed
    ]
    positives = sum(1 for _, label in scored if label)
    negatives = len(scored) - positives
    if positives == 0 or negatives == 0:
        raise ContaminationError(
            "reviewed sample must contain both duplicate and "
            f"non-duplicate pairs (got {positives} positive, "
            f"{negatives} negative); threshold cannot be calibrated"
        )
    candidates = sorted({score for score, _ in scored})
    # A threshold just above the highest score (predict nothing) is
    # never F1-optimal with positives present, so candidates suffice.
    best_threshold = candidates[0]
    best_f1 = -1.0
    for threshold in candidates:
        tp = sum(1 for s, label in scored if label and s >= threshold)
        fp = sum(1 for s, label in scored if not label and s >= threshold)
        fn = positives - tp
        precision = tp / (tp + fp) if tp + fp else 0.0
        recall = tp / (tp + fn) if tp + fn else 0.0
        f1 = (
            2 * precision * recall / (precision + recall)
            if precision + recall
            else 0.0
        )
        if f1 > best_f1:
            best_f1 = f1
            best_threshold = threshold
    return ThresholdCalibration(
        dataset_id=dataset_id,
        threshold=best_threshold,
        sample_size=len(scored),
        positives=positives,
        negatives=negatives,
        f1=best_f1,
        boilerplate=boiler,
    )


def _require_text(doc_id: str, text: str) -> None:
    if not doc_id.strip():
        raise ContaminationError("doc_id must be non-empty")
    if not text.strip():
        raise ContaminationError(f"doc {doc_id!r} has empty text")


def _validate_corpus(
    train: Sequence[TrainDoc], eval_docs: Sequence[EvalDoc]
) -> None:
    if not train:
        raise ContaminationError("training corpus must be non-empty")
    if not eval_docs:
        raise ContaminationError("eval corpus must be non-empty")
    for docs, name in ((train, "train"), (eval_docs, "eval")):
        ids = [d.doc_id for d in docs]
        if len(set(ids)) != len(ids):
            raise ContaminationError(f"{name} doc ids must be unique")
        for doc in docs:
            _require_text(doc.doc_id, doc.text)
    for doc in eval_docs:
        if not doc.slice_name.strip() or not doc.suite.strip():
            raise ContaminationError(
                f"eval doc {doc.doc_id!r} needs a slice and a suite; "
                "leakage is a property of a slice"
            )


def _corpus_digest(entries: Iterable[tuple[str, ...]]) -> str:
    payload = json.dumps(sorted(entries), sort_keys=True)
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


def _cosine(left: Sequence[float], right: Sequence[float]) -> float:
    if len(left) != len(right) or not left:
        raise ContaminationError(
            "embedder returned vectors of mismatched or zero dimension"
        )
    dot = 0.0
    left_norm = 0.0
    right_norm = 0.0
    for a, b in zip(left, right, strict=True):
        if not (math.isfinite(a) and math.isfinite(b)):
            raise ContaminationError("embedder returned non-finite values")
        dot += a * b
        left_norm += a * a
        right_norm += b * b
    if left_norm == 0.0 or right_norm == 0.0:
        raise ContaminationError("embedder returned a zero vector")
    return dot / (math.sqrt(left_norm) * math.sqrt(right_norm))


def run_contamination_pipeline(
    train: Sequence[TrainDoc],
    eval_docs: Sequence[EvalDoc],
    dataset_id: str,
    calibration: ThresholdCalibration | None = None,
    boilerplate: Iterable[str] = (),
    embedder: Embedder | None = None,
    paraphrase_threshold: float | None = None,
    embedder_id: str | None = None,
    holdouts: HoldoutRegistry | None = None,
) -> ContaminationReport:
    """Run the 3-tier pipeline and emit the versioned report.

    Fail-closed throughout: no calibration means the near-duplicate
    tier did not run (UNKNOWN); high-risk or gate-driving items with
    no embedder means the paraphrase tier did not run (UNKNOWN); a
    gate-driving suite with no registered holdout is UNKNOWN. Any
    UNKNOWN blocks progression exactly like a blocking finding.
    """
    if not dataset_id.strip():
        raise ContaminationError("dataset_id must be non-empty")
    _validate_corpus(train, eval_docs)
    boiler = tuple(boilerplate)
    if embedder is not None and paraphrase_threshold is None:
        raise ContaminationError(
            "paraphrase_threshold must be supplied explicitly with an "
            "embedder; there is no universal constant"
        )
    if paraphrase_threshold is not None and not (
        math.isfinite(paraphrase_threshold) and -1.0 <= paraphrase_threshold <= 1.0
    ):
        raise ContaminationError("paraphrase_threshold must be in [-1, 1]")

    unknown_reasons: list[str] = []
    if calibration is None:
        unknown_reasons.append(
            "near-duplicate tier not run: no threshold calibrated on a "
            "reviewed sample for this dataset"
        )
    elif calibration.dataset_id != dataset_id:
        unknown_reasons.append(
            f"calibration was made for dataset {calibration.dataset_id!r}, "
            f"not {dataset_id!r}; thresholds do not transfer silently"
        )
        calibration = None
    elif tuple(calibration.boilerplate) != boiler:
        unknown_reasons.append(
            "calibration was made under different boilerplate stripping "
            "than this run; similarities are not comparable"
        )
        calibration = None

    needs_paraphrase = any(
        d.risk is SliceRisk.HIGH or d.gate_driving for d in eval_docs
    )
    if needs_paraphrase and embedder is None:
        unknown_reasons.append(
            "paraphrase tier not run: high-risk or gate-driving items "
            "present but no embedder supplied"
        )

    registry = holdouts if holdouts is not None else HoldoutRegistry()
    gate_suites = sorted({d.suite for d in eval_docs if d.gate_driving})
    for suite in gate_suites:
        if registry.latest(suite) is None:
            unknown_reasons.append(
                f"gate-driving suite {suite!r} has no versioned holdout split"
            )
    holdout_violations = registry.audit_training_use(train)

    findings: list[Finding] = []
    # Exact tier: hash match. Multiple train docs may share a hash;
    # report against each so removal targets are complete.
    train_by_hash: dict[str, list[TrainDoc]] = {}
    for doc in train:
        train_by_hash.setdefault(content_hash(doc.text), []).append(doc)
    exact_pairs: set[tuple[str, str]] = set()
    for eval_doc in eval_docs:
        for train_doc in train_by_hash.get(content_hash(eval_doc.text), []):
            exact_pairs.add((train_doc.doc_id, eval_doc.doc_id))
            findings.append(
                _finding(
                    OverlapTier.EXACT, train_doc, eval_doc, 1.0,
                    Severity.HIGH, RequiredResponse.REMOVE_AND_RERUN,
                    blocking=True,
                )
            )

    if calibration is not None:
        train_tokens = {
            d.doc_id: set(normalize_tokens(d.text, boiler)) for d in train
        }
        for eval_doc in eval_docs:
            eval_tokens = set(normalize_tokens(eval_doc.text, boiler))
            for train_doc in train:
                if (train_doc.doc_id, eval_doc.doc_id) in exact_pairs:
                    continue
                left = train_tokens[train_doc.doc_id]
                union = left | eval_tokens
                similarity = (
                    len(left & eval_tokens) / len(union) if union else 0.0
                )
                if similarity >= calibration.threshold:
                    blocking = (
                        eval_doc.risk is SliceRisk.HIGH or eval_doc.gate_driving
                    )
                    findings.append(
                        _finding(
                            OverlapTier.NEAR_DUPLICATE, train_doc, eval_doc,
                            similarity,
                            Severity.HIGH if blocking else Severity.MEDIUM,
                            RequiredResponse.DEDUPE_OR_REWEIGHT_AND_RERUN,
                            blocking=blocking,
                        )
                    )

    if embedder is not None and paraphrase_threshold is not None:
        flagged = {
            (f.train_id, f.eval_id) for f in findings
        }
        train_vectors = {d.doc_id: embedder(d.text) for d in train}
        for eval_doc in eval_docs:
            if not (eval_doc.risk is SliceRisk.HIGH or eval_doc.gate_driving):
                continue
            eval_vector = embedder(eval_doc.text)
            for train_doc in train:
                if (train_doc.doc_id, eval_doc.doc_id) in flagged:
                    continue
                similarity = _cosine(train_vectors[train_doc.doc_id], eval_vector)
                if similarity >= paraphrase_threshold:
                    findings.append(
                        _finding(
                            OverlapTier.PARAPHRASE, train_doc, eval_doc,
                            similarity, Severity.HIGH,
                            RequiredResponse.STRENGTHEN_AND_RERUN,
                            blocking=True,
                        )
                    )

    findings.sort(key=lambda f: (f.tier.value, f.eval_id, f.train_id))
    slices = _slice_summaries(eval_docs, findings)

    # A proven blocking overlap is BLOCKED even if another tier did
    # not run; unknown_reasons still ride along so the missing
    # measurement is visible. UNKNOWN is for "nothing proven, but
    # not everything measured".
    if holdout_violations or any(f.blocking for f in findings):
        status = ReportStatus.BLOCKED
    elif unknown_reasons:
        status = ReportStatus.UNKNOWN
    else:
        status = ReportStatus.PASS

    return ContaminationReport(
        dataset_id=dataset_id,
        status=status,
        findings=tuple(findings),
        slices=slices,
        calibration=calibration,
        holdouts=registry.manifest(),
        holdout_violations=holdout_violations,
        unknown_reasons=tuple(unknown_reasons),
        train_docs=len(train),
        eval_docs=len(eval_docs),
        train_digest=_corpus_digest(
            (d.doc_id, content_hash(d.text)) for d in train
        ),
        eval_digest=_corpus_digest(
            (
                d.doc_id,
                content_hash(d.text),
                d.slice_name,
                d.risk.value,
                d.suite,
                str(d.gate_driving),
            )
            for d in eval_docs
        ),
        paraphrase_threshold=paraphrase_threshold,
        embedder_id=embedder_id,
        boilerplate=boiler,
    )


def _finding(
    tier: OverlapTier,
    train_doc: TrainDoc,
    eval_doc: EvalDoc,
    similarity: float,
    severity: Severity,
    response: RequiredResponse,
    blocking: bool,
) -> Finding:
    return Finding(
        tier=tier,
        train_id=train_doc.doc_id,
        eval_id=eval_doc.doc_id,
        slice_name=eval_doc.slice_name,
        risk=eval_doc.risk,
        suite=eval_doc.suite,
        gate_driving=eval_doc.gate_driving,
        similarity=similarity,
        severity=severity,
        response=response,
        blocking=blocking,
    )


def _slice_summaries(
    eval_docs: Sequence[EvalDoc], findings: Sequence[Finding]
) -> tuple[SliceSummary, ...]:
    by_slice: dict[tuple[str, SliceRisk], list[EvalDoc]] = {}
    for doc in eval_docs:
        by_slice.setdefault((doc.slice_name, doc.risk), []).append(doc)
    summaries: list[SliceSummary] = []
    for (slice_name, risk), docs in sorted(
        by_slice.items(), key=lambda kv: (kv[0][0], kv[0][1].value)
    ):
        slice_findings = [
            f for f in findings
            if f.slice_name == slice_name and f.risk is risk
        ]
        summaries.append(
            SliceSummary(
                slice_name=slice_name,
                risk=risk,
                eval_docs=len(docs),
                findings=len(slice_findings),
                blocking_findings=sum(1 for f in slice_findings if f.blocking),
            )
        )
    return tuple(summaries)


@dataclass(frozen=True)
class ContaminationCase:
    """A parsed pipeline input: corpora plus everything the tiers need."""

    dataset_id: str
    train: tuple[TrainDoc, ...]
    eval_docs: tuple[EvalDoc, ...]
    calibration: ThresholdCalibration | None
    boilerplate: tuple[str, ...]
    embedder: Embedder | None
    paraphrase_threshold: float | None
    holdouts: HoldoutRegistry

    def run(self) -> ContaminationReport:
        return run_contamination_pipeline(
            self.train,
            self.eval_docs,
            self.dataset_id,
            calibration=self.calibration,
            boilerplate=self.boilerplate,
            embedder=self.embedder,
            paraphrase_threshold=self.paraphrase_threshold,
            embedder_id="case-file-embeddings" if self.embedder else None,
            holdouts=self.holdouts,
        )


def _as_mapping(value: object, what: str) -> Mapping[str, object]:
    if not isinstance(value, dict):
        raise ContaminationError(f"{what} must be a JSON object")
    result: dict[str, object] = {}
    for key, item in value.items():
        if not isinstance(key, str):
            raise ContaminationError(f"{what} keys must be strings")
        result[key] = item
    return result


def _as_list(value: object, what: str) -> list[object]:
    if not isinstance(value, list):
        raise ContaminationError(f"{what} must be a JSON array")
    return list(value)


def _as_str(value: object, what: str) -> str:
    if not isinstance(value, str):
        raise ContaminationError(f"{what} must be a string")
    return value


def _as_bool(value: object, what: str) -> bool:
    if not isinstance(value, bool):
        raise ContaminationError(f"{what} must be a boolean")
    return value


def _as_number(value: object, what: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ContaminationError(f"{what} must be a number")
    number = float(value)
    if not math.isfinite(number):
        raise ContaminationError(f"{what} must be finite")
    return number


def _required(mapping: Mapping[str, object], key: str, what: str) -> object:
    if key not in mapping:
        raise ContaminationError(f"{what} is missing required field {key!r}")
    return mapping[key]


def _reject_unknown(
    mapping: Mapping[str, object], allowed: set[str], what: str
) -> None:
    unknown = sorted(set(mapping) - allowed)
    if unknown:
        raise ContaminationError(f"{what} has unknown fields: {unknown}")


def case_from_json(text: str) -> ContaminationCase:
    """Parse a contamination case from JSON, strictly.

    Shape: {dataset_id, train: [{doc_id, text, embedding?}],
    eval: [{doc_id, text, slice, risk, suite, gate_driving?,
    embedding?}], reviewed_pairs?: [{left_text, right_text,
    is_duplicate}], boilerplate?: [str], paraphrase_threshold?:
    number, holdouts?: [{suite, version, justification, item_ids}]}.

    Embeddings are supplied per document by the caller's own model;
    if any document lacks one, no embedder is constructed and the
    paraphrase tier reports UNKNOWN rather than guessing. Holdout
    item_ids must reference eval docs.
    """
    try:
        raw: object = json.loads(text)
    except json.JSONDecodeError as exc:
        raise ContaminationError(f"invalid JSON: {exc}") from exc
    root = _as_mapping(raw, "case")
    _reject_unknown(
        root,
        {
            "dataset_id", "train", "eval", "reviewed_pairs",
            "boilerplate", "paraphrase_threshold", "holdouts",
        },
        "case",
    )
    dataset_id = _as_str(_required(root, "dataset_id", "case"), "dataset_id")
    boilerplate = tuple(
        _as_str(item, "boilerplate entry")
        for item in _as_list(root.get("boilerplate", []), "boilerplate")
    )

    embeddings: dict[str, tuple[float, ...]] = {}

    def parse_embedding(entry: Mapping[str, object], doc_text: str) -> None:
        if "embedding" not in entry:
            return
        vector = tuple(
            _as_number(v, "embedding value")
            for v in _as_list(entry["embedding"], "embedding")
        )
        if not vector:
            raise ContaminationError("embedding must be non-empty")
        existing = embeddings.get(doc_text)
        if existing is not None and existing != vector:
            raise ContaminationError(
                "same text supplied with two different embeddings"
            )
        embeddings[doc_text] = vector

    train: list[TrainDoc] = []
    for item in _as_list(_required(root, "train", "case"), "train"):
        entry = _as_mapping(item, "train doc")
        _reject_unknown(entry, {"doc_id", "text", "embedding"}, "train doc")
        doc = TrainDoc(
            doc_id=_as_str(_required(entry, "doc_id", "train doc"), "doc_id"),
            text=_as_str(_required(entry, "text", "train doc"), "text"),
        )
        parse_embedding(entry, doc.text)
        train.append(doc)

    eval_docs: list[EvalDoc] = []
    for item in _as_list(_required(root, "eval", "case"), "eval"):
        entry = _as_mapping(item, "eval doc")
        _reject_unknown(
            entry,
            {"doc_id", "text", "slice", "risk", "suite",
             "gate_driving", "embedding"},
            "eval doc",
        )
        risk_raw = _as_str(_required(entry, "risk", "eval doc"), "risk")
        try:
            risk = SliceRisk(risk_raw)
        except ValueError as exc:
            raise ContaminationError(
                f"risk must be 'low' or 'high', got {risk_raw!r}"
            ) from exc
        eval_doc = EvalDoc(
            doc_id=_as_str(_required(entry, "doc_id", "eval doc"), "doc_id"),
            text=_as_str(_required(entry, "text", "eval doc"), "text"),
            slice_name=_as_str(_required(entry, "slice", "eval doc"), "slice"),
            risk=risk,
            suite=_as_str(_required(entry, "suite", "eval doc"), "suite"),
            gate_driving=_as_bool(entry.get("gate_driving", False), "gate_driving"),
        )
        parse_embedding(entry, eval_doc.text)
        eval_docs.append(eval_doc)

    calibration: ThresholdCalibration | None = None
    if "reviewed_pairs" in root:
        pairs = []
        for item in _as_list(root["reviewed_pairs"], "reviewed_pairs"):
            entry = _as_mapping(item, "reviewed pair")
            _reject_unknown(
                entry, {"left_text", "right_text", "is_duplicate"},
                "reviewed pair",
            )
            pairs.append(
                ReviewedPair(
                    left_text=_as_str(
                        _required(entry, "left_text", "reviewed pair"),
                        "left_text",
                    ),
                    right_text=_as_str(
                        _required(entry, "right_text", "reviewed pair"),
                        "right_text",
                    ),
                    is_duplicate=_as_bool(
                        _required(entry, "is_duplicate", "reviewed pair"),
                        "is_duplicate",
                    ),
                )
            )
        calibration = calibrate_threshold(pairs, dataset_id, boilerplate)

    registry = HoldoutRegistry()
    eval_by_id = {d.doc_id: d for d in eval_docs}
    for item in _as_list(root.get("holdouts", []), "holdouts"):
        entry = _as_mapping(item, "holdout")
        _reject_unknown(
            entry, {"suite", "version", "justification", "item_ids"}, "holdout"
        )
        version_raw = _required(entry, "version", "holdout")
        if isinstance(version_raw, bool) or not isinstance(version_raw, int):
            raise ContaminationError("holdout version must be an integer")
        item_ids = [
            _as_str(v, "holdout item id")
            for v in _as_list(
                _required(entry, "item_ids", "holdout"), "item_ids"
            )
        ]
        items = []
        for item_id in item_ids:
            if item_id not in eval_by_id:
                raise ContaminationError(
                    f"holdout item {item_id!r} is not an eval doc"
                )
            items.append(eval_by_id[item_id])
        registry.register(
            suite=_as_str(_required(entry, "suite", "holdout"), "suite"),
            version=version_raw,
            items=items,
            justification=_as_str(
                _required(entry, "justification", "holdout"), "justification"
            ),
        )

    paraphrase_threshold: float | None = None
    if "paraphrase_threshold" in root:
        paraphrase_threshold = _as_number(
            root["paraphrase_threshold"], "paraphrase_threshold"
        )

    all_texts = {d.text for d in train} | {d.text for d in eval_docs}
    embedder: Embedder | None = None
    if all_texts <= set(embeddings):
        table = dict(embeddings)

        def embedder(text: str) -> Sequence[float]:
            return table[text]

    return ContaminationCase(
        dataset_id=dataset_id,
        train=tuple(train),
        eval_docs=tuple(eval_docs),
        calibration=calibration,
        boilerplate=boilerplate,
        embedder=embedder,
        paraphrase_threshold=paraphrase_threshold,
        holdouts=registry,
    )


def render_report_summary(report: ContaminationReport) -> str:
    counts = report.tier_counts()
    blocked_word = "BLOCKED" if report.progression_blocked else "allowed"
    lines = [
        (
            f"contamination report {report.digest[:12]} "
            f"(schema {report.schema_version}, dataset {report.dataset_id})"
        ),
        f"status: {report.status.value} (progression {blocked_word})",
        (
            f"train {report.train_docs} docs, eval {report.eval_docs} docs; "
            f"findings exact={counts['exact']} "
            f"near_duplicate={counts['near_duplicate']} "
            f"paraphrase={counts['paraphrase']}"
        ),
    ]
    if report.calibration is not None:
        cal = report.calibration
        lines.append(
            f"near-duplicate threshold {cal.threshold:.4f} calibrated on "
            f"{cal.sample_size} reviewed pairs "
            f"({cal.positives} duplicate, {cal.negatives} not), "
            f"F1 {cal.f1:.4f}"
        )
    for finding in report.findings:
        lines.append(
            f"  {finding.tier.value} train={finding.train_id} "
            f"eval={finding.eval_id} slice={finding.slice_name} "
            f"risk={finding.risk.value} similarity={finding.similarity:.4f} "
            f"severity={finding.severity.value} "
            f"{'BLOCKING' if finding.blocking else 'reported'} "
            f"response={finding.response.value}"
        )
    for violation in report.holdout_violations:
        lines.append(f"  holdout violation: {violation}")
    for reason in report.unknown_reasons:
        lines.append(f"  unknown: {reason}")
    return "\n".join(lines)
