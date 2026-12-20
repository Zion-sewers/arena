"""Label-schema consistency audit as an eval pre-gate (arena#82).

Label confusion (UNIT_PRICE predicted as TOTAL_PRICE, SELLER_NAME as
SHIPPING_PROVIDER) is routinely read as model weakness. Systematic
confusion often means the schema is at fault: sibling labels without
clear definitions, or near-synonyms used inconsistently across
annotations. Fine-tuning a model to memorize an ambiguous schema is
wasted compute and a false fix, so this audit runs before any
model-side remediation:

1. Definition completeness. Every label must carry a written
   definition, a mutual-exclusivity note against its siblings,
   positive examples, negative examples, and annotation rules for
   ambiguous cases. A label missing any of these is incomplete and
   fails the audit.
2. Overlap detection. For label pairs with observed confusion, the
   audit measures whether the definitions overlap (shared content
   tokens, shared positive examples). Confusion concentrated on a
   pair with overlapping definitions, or on an incomplete label, is
   recorded as a schema fault, not a model fault.
3. Remediation routing. Schema fault routes to schema redesign
   (merge, split, or clarify labels) with a measurable rerun target;
   model fault routes to the prompt or fine-tune path. Model-side
   remediation is blocked while a schema fault is open on the same
   label pair (see :func:`check_remediation`).

Honesty limits: overlap is measured with hand-coded rules over
definition tokens and example strings. It can flag definitions that
share domain vocabulary without being ambiguous, and it cannot see
ambiguity that the written definitions hide. Every cluster therefore
carries its measured evidence (overlap score, shared examples,
missing fields) so the routing decision is auditable, and the
thresholds are caller-declared policy, not hidden constants. No
confusion evidence means UNKNOWN, never a vacuous pass.
"""

from __future__ import annotations

import json
import math
import re
from dataclasses import dataclass
from enum import Enum

__all__ = [
    "AuditPolicy",
    "AuditReport",
    "ClusterClassification",
    "ConfusionCluster",
    "ConfusionObservation",
    "FaultKind",
    "LabelFinding",
    "LabelSchemaCase",
    "LabelSchemaError",
    "LabelSpec",
    "RemediationDecision",
    "RemediationKind",
    "RemediationRequest",
    "RerunRequirement",
    "RerunResult",
    "Routing",
    "Verdict",
    "audit_case",
    "case_from_json",
    "check_remediation",
    "definition_overlap",
    "render_summary",
    "verify_rerun",
]


class LabelSchemaError(ValueError):
    """Raised when a label-schema case is malformed."""


class Verdict(Enum):
    PASS = "pass"
    FAIL = "fail"
    UNKNOWN = "unknown"


class FaultKind(Enum):
    SCHEMA_FAULT = "schema_fault"
    MODEL_FAULT = "model_fault"
    UNKNOWN = "unknown"


class Routing(Enum):
    SCHEMA_REDESIGN = "schema_redesign"
    MODEL_REMEDIATION = "model_remediation"
    COLLECT_MORE_EVIDENCE = "collect_more_evidence"


class RemediationKind(Enum):
    PROMPT_TUNING = "prompt_tuning"
    FINE_TUNING = "fine_tuning"
    SCHEMA_REDESIGN = "schema_redesign"

    @property
    def is_model_side(self) -> bool:
        return self in (RemediationKind.PROMPT_TUNING, RemediationKind.FINE_TUNING)


_STOPWORDS = frozenset(
    {
        "a", "an", "and", "are", "as", "at", "be", "by", "for", "from",
        "in", "is", "it", "of", "on", "or", "that", "the", "this", "to",
        "when", "with", "without",
    }
)
_TOKEN = re.compile(r"[a-z0-9]+")


def _tokens(text: str) -> frozenset[str]:
    return frozenset(
        token for token in _TOKEN.findall(text.lower()) if token not in _STOPWORDS
    )


def _normalized(example: str) -> str:
    return " ".join(example.lower().split())


@dataclass(frozen=True)
class LabelSpec:
    """One label in the schema registry.

    Empty fields are representable on purpose: an incomplete label is
    an audit finding, not a parse error, so the report can name
    exactly which parts are missing.
    """

    name: str
    definition: str = ""
    exclusivity_note: str = ""
    positive_examples: tuple[str, ...] = ()
    negative_examples: tuple[str, ...] = ()
    ambiguous_rules: str = ""

    def missing_fields(self) -> tuple[str, ...]:
        missing: list[str] = []
        if not self.definition.strip():
            missing.append("definition")
        if not self.exclusivity_note.strip():
            missing.append("exclusivity_note")
        if not any(example.strip() for example in self.positive_examples):
            missing.append("positive_examples")
        if not any(example.strip() for example in self.negative_examples):
            missing.append("negative_examples")
        if not self.ambiguous_rules.strip():
            missing.append("ambiguous_rules")
        return tuple(missing)

    @property
    def is_complete(self) -> bool:
        return not self.missing_fields()


@dataclass(frozen=True)
class ConfusionObservation:
    """Recorded confusion counts for one directed gold/predicted pair.

    ``gold_label == predicted_label`` rows are correct predictions;
    they count toward the denominator and never form a cluster.
    """

    gold_label: str
    predicted_label: str
    count: int

    def __post_init__(self) -> None:
        if isinstance(self.count, bool) or not isinstance(self.count, int):
            raise LabelSchemaError("confusion count must be an integer")
        if self.count < 0:
            raise LabelSchemaError("confusion count must be non-negative")


@dataclass(frozen=True)
class AuditPolicy:
    """Caller-declared thresholds for the audit.

    ``min_cluster_count`` is the smallest pooled confusion count that
    may be classified at all; below it the cluster is UNKNOWN.
    ``overlap_threshold`` is the definition-token Jaccard at or above
    which two definitions count as overlapping.
    ``rerun_target_fraction`` sets the measured rerun target after a
    schema redesign: pooled confusion for the pair must fall to at
    most this fraction of its baseline count.
    """

    min_cluster_count: int = 3
    overlap_threshold: float = 0.4
    rerun_target_fraction: float = 0.5

    def __post_init__(self) -> None:
        if (
            isinstance(self.min_cluster_count, bool)
            or not isinstance(self.min_cluster_count, int)
            or self.min_cluster_count < 1
        ):
            raise LabelSchemaError("min_cluster_count must be a positive integer")
        for field_name, value in (
            ("overlap_threshold", self.overlap_threshold),
            ("rerun_target_fraction", self.rerun_target_fraction),
        ):
            if (
                isinstance(value, bool)
                or not isinstance(value, (int, float))
                or not math.isfinite(value)
                or not 0.0 < value <= 1.0
            ):
                raise LabelSchemaError(f"{field_name} must be in (0, 1]")


@dataclass(frozen=True)
class LabelSchemaCase:
    labels: tuple[LabelSpec, ...]
    confusions: tuple[ConfusionObservation, ...] = ()
    policy: AuditPolicy = AuditPolicy()
    schema_version: str = ""

    def __post_init__(self) -> None:
        names = [label.name for label in self.labels]
        if len(set(names)) != len(names):
            raise LabelSchemaError("duplicate label names in schema registry")
        for label in self.labels:
            if not label.name.strip():
                raise LabelSchemaError("label name must be non-empty")
        seen_pairs: set[tuple[str, str]] = set()
        for observation in self.confusions:
            pair = (observation.gold_label, observation.predicted_label)
            if pair in seen_pairs:
                raise LabelSchemaError(
                    f"duplicate confusion observation for pair {pair}; "
                    "pool counts before submitting"
                )
            seen_pairs.add(pair)
            if isinstance(observation.count, bool) or observation.count < 0:
                raise LabelSchemaError("confusion count must be a non-negative integer")
            if not observation.gold_label.strip() or not observation.predicted_label.strip():
                raise LabelSchemaError("confusion labels must be non-empty")


@dataclass(frozen=True)
class LabelFinding:
    name: str
    missing_fields: tuple[str, ...]

    @property
    def is_complete(self) -> bool:
        return not self.missing_fields

    def to_dict(self) -> dict[str, object]:
        return {
            "name": self.name,
            "complete": self.is_complete,
            "missing_fields": list(self.missing_fields),
        }


@dataclass(frozen=True)
class ClusterClassification:
    """One unordered label pair with pooled confusion and its routing."""

    label_a: str
    label_b: str
    pooled_count: int
    directed: tuple[tuple[str, str, int], ...]
    fault: FaultKind
    routing: Routing
    definition_overlap: float | None
    shared_positive_examples: tuple[str, ...]
    incomplete_labels: tuple[str, ...]
    unregistered_labels: tuple[str, ...]
    reasons: tuple[str, ...]
    confusion_rate: float = 0.0

    @property
    def pair(self) -> tuple[str, str]:
        return (self.label_a, self.label_b)

    def to_dict(self) -> dict[str, object]:
        return {
            "label_a": self.label_a,
            "label_b": self.label_b,
            "pooled_count": self.pooled_count,
            "directed": [
                {"gold": gold, "predicted": predicted, "count": count}
                for gold, predicted, count in self.directed
            ],
            "fault": self.fault.value,
            "routing": self.routing.value,
            "definition_overlap": self.definition_overlap,
            "shared_positive_examples": list(self.shared_positive_examples),
            "incomplete_labels": list(self.incomplete_labels),
            "unregistered_labels": list(self.unregistered_labels),
            "reasons": list(self.reasons),
            "confusion_rate": self.confusion_rate,
        }


# Backwards-readable alias: a classified cluster is the unit the eval
# report records per confusion cluster.
ConfusionCluster = ClusterClassification


@dataclass(frozen=True)
class RerunRequirement:
    """Measured rerun owed after a schema redesign on one pair."""

    label_a: str
    label_b: str
    baseline_count: int
    target_max_count: float
    baseline_pair_total: int = 0

    @property
    def pair(self) -> tuple[str, str]:
        return (self.label_a, self.label_b)

    def to_dict(self) -> dict[str, object]:
        return {
            "label_a": self.label_a,
            "label_b": self.label_b,
            "baseline_count": self.baseline_count,
            "target_max_count": self.target_max_count,
            "baseline_pair_total": self.baseline_pair_total,
        }


@dataclass(frozen=True)
class AuditReport:
    verdict: Verdict
    schema_version: str
    label_findings: tuple[LabelFinding, ...]
    clusters: tuple[ClusterClassification, ...]
    rerun_requirements: tuple[RerunRequirement, ...]
    total_observations: int

    @property
    def complete_label_rate(self) -> float:
        if not self.label_findings:
            return 0.0
        complete = sum(1 for finding in self.label_findings if finding.is_complete)
        return complete / len(self.label_findings)

    @property
    def open_schema_fault_pairs(self) -> tuple[tuple[str, str], ...]:
        return tuple(
            cluster.pair
            for cluster in self.clusters
            if cluster.fault is FaultKind.SCHEMA_FAULT
        )

    def to_dict(self) -> dict[str, object]:
        return {
            "verdict": self.verdict.value,
            "schema_version": self.schema_version,
            "complete_label_rate": self.complete_label_rate,
            "total_observations": self.total_observations,
            "label_findings": [finding.to_dict() for finding in self.label_findings],
            "clusters": [cluster.to_dict() for cluster in self.clusters],
            "rerun_requirements": [
                requirement.to_dict() for requirement in self.rerun_requirements
            ],
        }


@dataclass(frozen=True)
class RemediationRequest:
    kind: RemediationKind
    label_a: str
    label_b: str

    @property
    def pair(self) -> tuple[str, str]:
        first, second = sorted((self.label_a, self.label_b))
        return (first, second)


@dataclass(frozen=True)
class RemediationDecision:
    allowed: bool
    request: RemediationRequest
    reason: str
    rerun_requirement: RerunRequirement | None = None

    def to_dict(self) -> dict[str, object]:
        return {
            "allowed": self.allowed,
            "kind": self.request.kind.value,
            "label_a": self.request.pair[0],
            "label_b": self.request.pair[1],
            "reason": self.reason,
            "rerun_requirement": (
                self.rerun_requirement.to_dict() if self.rerun_requirement else None
            ),
        }


@dataclass(frozen=True)
class RerunResult:
    verdict: Verdict
    requirement: RerunRequirement
    observed_count: int
    reason: str

    def to_dict(self) -> dict[str, object]:
        return {
            "verdict": self.verdict.value,
            "label_a": self.requirement.label_a,
            "label_b": self.requirement.label_b,
            "baseline_count": self.requirement.baseline_count,
            "target_max_count": self.requirement.target_max_count,
            "observed_count": self.observed_count,
            "reason": self.reason,
        }


def definition_overlap(first: LabelSpec, second: LabelSpec) -> float | None:
    """Jaccard overlap of definition content tokens.

    Returns None when either definition has no content tokens: the
    overlap is unmeasured, and an unmeasured overlap must not be read
    as zero overlap (that would route an undefined label pair to the
    model).
    """
    first_tokens = _tokens(first.definition)
    second_tokens = _tokens(second.definition)
    if not first_tokens or not second_tokens:
        return None
    return len(first_tokens & second_tokens) / len(first_tokens | second_tokens)


def _shared_positive_examples(
    first: LabelSpec, second: LabelSpec
) -> tuple[str, ...]:
    first_examples = {
        _normalized(example)
        for example in first.positive_examples
        if example.strip()
    }
    second_examples = {
        _normalized(example)
        for example in second.positive_examples
        if example.strip()
    }
    return tuple(sorted(first_examples & second_examples))


def _classify_cluster(
    label_a: str,
    label_b: str,
    directed: tuple[tuple[str, str, int], ...],
    registry: dict[str, LabelSpec],
    policy: AuditPolicy,
    total_observations: int = 0,
) -> ClusterClassification:
    pooled = sum(count for _, _, count in directed)
    rate = pooled / total_observations if total_observations else 0.0
    unregistered = tuple(
        name for name in (label_a, label_b) if name not in registry
    )
    incomplete = tuple(
        name
        for name in (label_a, label_b)
        if name in registry and not registry[name].is_complete
    )
    overlap: float | None = None
    shared: tuple[str, ...] = ()
    if not unregistered:
        overlap = definition_overlap(registry[label_a], registry[label_b])
        shared = _shared_positive_examples(registry[label_a], registry[label_b])

    reasons: list[str] = []
    if pooled < policy.min_cluster_count:
        reasons.append(
            f"pooled confusion {pooled} below min_cluster_count "
            f"{policy.min_cluster_count}; not enough evidence to classify"
        )
        return ClusterClassification(
            label_a, label_b, pooled, directed, FaultKind.UNKNOWN,
            Routing.COLLECT_MORE_EVIDENCE, overlap, shared, incomplete,
            unregistered, tuple(reasons), rate,
        )
    if unregistered:
        reasons.append(
            "confusion involves labels absent from the schema registry: "
            + ", ".join(unregistered)
        )
        fault = FaultKind.SCHEMA_FAULT
    elif incomplete:
        reasons.append(
            "confusion involves incomplete labels: " + ", ".join(incomplete)
        )
        fault = FaultKind.SCHEMA_FAULT
    elif shared:
        reasons.append(
            "labels share positive examples: " + "; ".join(shared)
        )
        fault = FaultKind.SCHEMA_FAULT
    elif overlap is not None and overlap >= policy.overlap_threshold:
        reasons.append(
            f"definition overlap {overlap:.3f} at or above threshold "
            f"{policy.overlap_threshold:.3f}"
        )
        fault = FaultKind.SCHEMA_FAULT
    elif overlap is None:
        reasons.append("definition overlap unmeasured; cannot clear the schema")
        return ClusterClassification(
            label_a, label_b, pooled, directed, FaultKind.UNKNOWN,
            Routing.COLLECT_MORE_EVIDENCE, overlap, shared, incomplete,
            unregistered, tuple(reasons), rate,
        )
    else:
        reasons.append(
            f"definitions complete and overlap {overlap:.3f} below "
            f"threshold {policy.overlap_threshold:.3f}; confusion is "
            "not explained by the schema"
        )
        fault = FaultKind.MODEL_FAULT
    routing = (
        Routing.SCHEMA_REDESIGN
        if fault is FaultKind.SCHEMA_FAULT
        else Routing.MODEL_REMEDIATION
    )
    return ClusterClassification(
        label_a, label_b, pooled, directed, fault, routing, overlap,
        shared, incomplete, unregistered, tuple(reasons), rate,
    )


def audit_case(case: LabelSchemaCase) -> AuditReport:
    """Run the pre-gate: completeness, cluster routing, rerun targets.

    FAIL when any label is incomplete or any cluster is a schema
    fault. UNKNOWN when the registry is empty or no confusion
    evidence was recorded (completeness alone cannot clear the
    schema-versus-model question). PASS otherwise, including when
    clusters are model faults routed to model remediation.
    """
    registry = {label.name: label for label in case.labels}
    findings = tuple(
        LabelFinding(label.name, label.missing_fields()) for label in case.labels
    )
    pooled: dict[tuple[str, str], list[tuple[str, str, int]]] = {}
    total = 0
    for observation in case.confusions:
        total += observation.count
        if observation.gold_label == observation.predicted_label:
            continue
        if observation.count == 0:
            continue
        first, second = sorted(
            (observation.gold_label, observation.predicted_label)
        )
        pooled.setdefault((first, second), []).append(
            (observation.gold_label, observation.predicted_label, observation.count)
        )
    clusters = tuple(
        _classify_cluster(
            label_a,
            label_b,
            tuple(sorted(directed)),
            registry,
            case.policy,
            total,
        )
        for (label_a, label_b), directed in sorted(pooled.items())
    )
    rerun_requirements = tuple(
        RerunRequirement(
            cluster.label_a,
            cluster.label_b,
            cluster.pooled_count,
            cluster.pooled_count * case.policy.rerun_target_fraction,
            sum(
                observation.count
                for observation in case.confusions
                if observation.gold_label in cluster.pair
            ),
        )
        for cluster in clusters
        if cluster.fault is FaultKind.SCHEMA_FAULT
    )
    if not case.labels or total == 0:
        verdict = Verdict.UNKNOWN
    elif any(not finding.is_complete for finding in findings) or any(
        cluster.fault is FaultKind.SCHEMA_FAULT for cluster in clusters
    ):
        verdict = Verdict.FAIL
    elif any(cluster.fault is FaultKind.UNKNOWN for cluster in clusters):
        verdict = Verdict.UNKNOWN
    else:
        verdict = Verdict.PASS
    return AuditReport(
        verdict=verdict,
        schema_version=case.schema_version,
        label_findings=findings,
        clusters=clusters,
        rerun_requirements=rerun_requirements,
        total_observations=total,
    )


def check_remediation(
    report: AuditReport, request: RemediationRequest
) -> RemediationDecision:
    """Gate one remediation request against the audit report.

    Model-side remediation (prompt tuning, fine-tuning) is blocked
    while a schema fault is open on the same label pair: tuning a
    model against an ambiguous schema memorizes the ambiguity.
    Schema redesign is always allowed and carries the measured rerun
    requirement for the pair when one is owed.
    """
    requirement = next(
        (r for r in report.rerun_requirements if r.pair == request.pair),
        None,
    )
    if not request.kind.is_model_side:
        return RemediationDecision(
            allowed=True,
            request=request,
            reason=(
                "schema redesign is the routed remediation for this pair"
                if requirement is not None
                else "schema redesign is never blocked by the pre-gate"
            ),
            rerun_requirement=requirement,
        )
    if request.pair in report.open_schema_fault_pairs:
        return RemediationDecision(
            allowed=False,
            request=request,
            reason=(
                "model-side remediation blocked: open schema fault on "
                f"{request.pair[0]}/{request.pair[1]}; redesign the "
                "schema and rerun before tuning the model"
            ),
            rerun_requirement=requirement,
        )
    unknown_pairs = {
        cluster.pair
        for cluster in report.clusters
        if cluster.fault is FaultKind.UNKNOWN
    }
    if request.pair in unknown_pairs:
        return RemediationDecision(
            allowed=False,
            request=request,
            reason=(
                "model-side remediation blocked: confusion on "
                f"{request.pair[0]}/{request.pair[1]} is unclassified; "
                "collect more evidence before choosing a remediation"
            ),
        )
    return RemediationDecision(
        allowed=True,
        request=request,
        reason="no open schema fault on this pair",
    )


def verify_rerun(
    requirement: RerunRequirement,
    confusions: tuple[ConfusionObservation, ...],
) -> RerunResult:
    """Check a post-redesign rerun against its measured target.

    The rerun must exercise the pair at comparable volume: total
    recorded observations with either label as gold must reach the
    baseline pair total, so the target cannot be met by shrinking
    the eval or by recording zero-count rows. Insufficient volume
    is UNKNOWN, never a pass.
    """
    observed = 0
    exercised_total = 0
    for observation in confusions:
        pair = tuple(sorted((observation.gold_label, observation.predicted_label)))
        if observation.gold_label in requirement.pair:
            exercised_total += observation.count
        if pair == requirement.pair and (
            observation.gold_label != observation.predicted_label
        ):
            observed += observation.count
    if exercised_total == 0:
        return RerunResult(
            Verdict.UNKNOWN,
            requirement,
            observed,
            "rerun recorded no observations for either label in the pair",
        )
    if exercised_total < requirement.baseline_pair_total:
        return RerunResult(
            Verdict.UNKNOWN,
            requirement,
            observed,
            f"rerun volume {exercised_total} below baseline pair "
            f"total {requirement.baseline_pair_total}; a smaller eval "
            "cannot prove the confusion fell",
        )
    if observed <= requirement.target_max_count:
        return RerunResult(
            Verdict.PASS,
            requirement,
            observed,
            "pooled confusion at or below the rerun target",
        )
    return RerunResult(
        Verdict.FAIL,
        requirement,
        observed,
        "pooled confusion above the rerun target; the redesign did "
        "not measurably reduce confusion on this pair",
    )


def render_summary(report: AuditReport) -> str:
    lines = [f"label-schema verdict: {report.verdict.value}"]
    for finding in report.label_findings:
        if finding.is_complete:
            lines.append(f"  LABEL {finding.name}: complete")
        else:
            lines.append(
                f"  LABEL {finding.name}: incomplete missing "
                + ",".join(finding.missing_fields)
            )
    for cluster in report.clusters:
        overlap = (
            "unmeasured"
            if cluster.definition_overlap is None
            else f"{cluster.definition_overlap:.3f}"
        )
        lines.append(
            f"  CLUSTER {cluster.label_a}/{cluster.label_b}: "
            f"{cluster.fault.value} routing={cluster.routing.value} "
            f"pooled={cluster.pooled_count} overlap={overlap}"
        )
    for requirement in report.rerun_requirements:
        lines.append(
            f"  RERUN {requirement.label_a}/{requirement.label_b}: "
            f"baseline={requirement.baseline_count} "
            f"target_max={requirement.target_max_count:.1f}"
        )
    return "\n".join(lines)


_CASE_KEYS = {"labels", "confusions", "policy", "schema_version"}
_LABEL_KEYS = {
    "name", "definition", "exclusivity_note", "positive_examples",
    "negative_examples", "ambiguous_rules",
}
_CONFUSION_KEYS = {"gold_label", "predicted_label", "count"}
_POLICY_KEYS = {"min_cluster_count", "overlap_threshold", "rerun_target_fraction"}


def _require_object(value: object, what: str) -> dict[str, object]:
    if not isinstance(value, dict):
        raise LabelSchemaError(f"{what} must be a JSON object")
    return value


def _require_str(value: object, what: str) -> str:
    if not isinstance(value, str):
        raise LabelSchemaError(f"{what} must be a string")
    return value


def _require_str_list(value: object, what: str) -> tuple[str, ...]:
    if not isinstance(value, list) or not all(
        isinstance(item, str) for item in value
    ):
        raise LabelSchemaError(f"{what} must be a list of strings")
    return tuple(value)


def _reject_unknown_keys(
    obj: dict[str, object], allowed: set[str], what: str
) -> None:
    unknown = sorted(set(obj) - allowed)
    if unknown:
        raise LabelSchemaError(f"{what} has unknown keys: {', '.join(unknown)}")


def case_from_json(text: str) -> LabelSchemaCase:
    """Parse a case from strict JSON.

    Unknown keys, wrong types, booleans where counts belong, and
    duplicate labels or directed confusion pairs are refused: a
    pre-gate that silently accepts a malformed registry would clear
    schemas it never actually read.
    """
    try:
        payload = json.loads(text)
    except json.JSONDecodeError as error:
        raise LabelSchemaError(f"invalid JSON: {error}") from error
    root = _require_object(payload, "case")
    _reject_unknown_keys(root, _CASE_KEYS, "case")
    raw_labels = root.get("labels")
    if not isinstance(raw_labels, list):
        raise LabelSchemaError("labels must be a list")
    labels: list[LabelSpec] = []
    for index, raw in enumerate(raw_labels):
        obj = _require_object(raw, f"labels[{index}]")
        _reject_unknown_keys(obj, _LABEL_KEYS, f"labels[{index}]")
        if "name" not in obj:
            raise LabelSchemaError(f"labels[{index}] is missing name")
        labels.append(
            LabelSpec(
                name=_require_str(obj["name"], f"labels[{index}].name"),
                definition=_require_str(
                    obj.get("definition", ""), f"labels[{index}].definition"
                ),
                exclusivity_note=_require_str(
                    obj.get("exclusivity_note", ""),
                    f"labels[{index}].exclusivity_note",
                ),
                positive_examples=_require_str_list(
                    obj.get("positive_examples", []),
                    f"labels[{index}].positive_examples",
                ),
                negative_examples=_require_str_list(
                    obj.get("negative_examples", []),
                    f"labels[{index}].negative_examples",
                ),
                ambiguous_rules=_require_str(
                    obj.get("ambiguous_rules", ""),
                    f"labels[{index}].ambiguous_rules",
                ),
            )
        )
    raw_confusions = root.get("confusions", [])
    if not isinstance(raw_confusions, list):
        raise LabelSchemaError("confusions must be a list")
    confusions: list[ConfusionObservation] = []
    for index, raw in enumerate(raw_confusions):
        obj = _require_object(raw, f"confusions[{index}]")
        _reject_unknown_keys(obj, _CONFUSION_KEYS, f"confusions[{index}]")
        count = obj.get("count")
        if isinstance(count, bool) or not isinstance(count, int):
            raise LabelSchemaError(f"confusions[{index}].count must be an integer")
        confusions.append(
            ConfusionObservation(
                gold_label=_require_str(
                    obj.get("gold_label"), f"confusions[{index}].gold_label"
                ),
                predicted_label=_require_str(
                    obj.get("predicted_label"),
                    f"confusions[{index}].predicted_label",
                ),
                count=count,
            )
        )
    policy = AuditPolicy()
    if "policy" in root:
        obj = _require_object(root["policy"], "policy")
        _reject_unknown_keys(obj, _POLICY_KEYS, "policy")
        kwargs: dict[str, object] = {}
        if "min_cluster_count" in obj:
            value = obj["min_cluster_count"]
            if isinstance(value, bool) or not isinstance(value, int):
                raise LabelSchemaError("policy.min_cluster_count must be an integer")
            kwargs["min_cluster_count"] = value
        for key in ("overlap_threshold", "rerun_target_fraction"):
            if key in obj:
                value = obj[key]
                if isinstance(value, bool) or not isinstance(value, (int, float)):
                    raise LabelSchemaError(f"policy.{key} must be a number")
                kwargs[key] = float(value)
        policy = AuditPolicy(**kwargs)  # type: ignore[arg-type]
    return LabelSchemaCase(
        labels=tuple(labels),
        confusions=tuple(confusions),
        policy=policy,
        schema_version=_require_str(
            root.get("schema_version", ""), "schema_version"
        ),
    )
