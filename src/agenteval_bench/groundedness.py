"""Groundedness triangle: coverage / faithfulness / citation-correctness (arena#66).

Retrieval is a control stage in the pipeline, not a lookup. Evaluate
it separately from generation, or the model gets blamed for index,
ranking, and freshness regressions and prompt edits get used to patch
index problems. Groundedness is three distinct axes, each with its
own signal and remediation:

* coverage: was the relevant knowledge retrieved at all (required
  doc ids present in the retrieved set, with ranks);
* faithfulness: are the answer's claims supported by retrieved
  evidence (a claim counts only when a supporting doc was actually
  retrieved, not merely present in the corpus);
* citation-correctness: do citations point at the correct evidence
  (every cited doc supports the claim and was retrieved; a claim
  with no citation is incorrect, never vacuously correct).

Never collapse the three axes into one groundedness score. That is
structural here, not a style rule: ``AxisReport`` carries the three
axes and no aggregate field, ``evaluate_case`` returns per-axis
verdicts, and ``collapse_axes`` exists only to refuse. A case can
pass coverage and fail faithfulness (right docs, ignored), or pass
faithfulness on the retrieved subset while coverage fails (faithful
to the wrong evidence); one number hides which stage to fix.

Hold-fixed disentanglement: ``attribute_failure`` runs the 2x2
paired experiments for a failing case. Hold retrieved context fixed
and vary the prompt (tests whether generation obeys the evidence
gate); hold the prompt fixed and vary retrieved context to the
oracle set (tests whether retrieval supplies the right evidence).
The axis that moves owns the failure; the verdict routes the fix to
that stage: retrieval-attributed, generation-attributed, both, or
neither. Truth table over "cell passes all measured axes":

* baseline passes: neither (no failure to attribute);
* oracle retrieval alone fixes, prompt variant alone does not:
  retrieval;
* prompt variant alone fixes, oracle retrieval alone does not:
  generation;
* each single change fixes, or neither single change fixes but
  both together do: both (either stage can compensate, or the
  fault is joint; both stages get work either way);
* even both together fail: neither (the fault is outside the two
  stages this protocol can move; escalate, do not guess).

Slice-aware freshness: sources carry update-frequency metadata. A
required source past its freshness budget on a fast-changing slice
makes a coverage failure retrieval-attributed by construction, and
``route_fix`` then forbids prompt editing for that case: a stale
index is never patched by editing the prompt. The same holds for a
coverage regression (current coverage below a recorded baseline) on
a fast-changing slice.

Honesty boundary (stated plainly): support is declared ground truth
(``supporting_doc_ids`` per claim), not inferred entailment. This
module measures the three axes against declared support labels; it
does not judge whether a doc truly entails a claim. Whoever labels
support owns that judgment, the same limit as every labeled suite
in this repo. Empty ground truth is UNMEASURED, never a vacuous
pass: no required docs voids coverage, no claims voids
faithfulness and citation-correctness, and an unmeasured axis
voids an all-axes pass.
"""

from __future__ import annotations

import json
import math
from collections.abc import Callable, Mapping
from dataclasses import dataclass
from enum import Enum


class Axis(str, Enum):
    """One of the three groundedness axes. Never collapsed."""

    COVERAGE = "coverage"
    FAITHFULNESS = "faithfulness"
    CITATION_CORRECTNESS = "citation_correctness"


AXES: tuple[Axis, ...] = (
    Axis.COVERAGE,
    Axis.FAITHFULNESS,
    Axis.CITATION_CORRECTNESS,
)


class AxisVerdict(str, Enum):
    PASS = "pass"
    FAIL = "fail"
    UNMEASURED = "unmeasured"


class UpdateFrequency(str, Enum):
    """How fast a source slice changes; sets the freshness budget."""

    FAST = "fast"
    SLOW = "slow"
    STATIC = "static"


# Freshness budget in days per update frequency. A source older than
# its budget is stale: on a fast slice that alone attributes a
# coverage failure to retrieval.
FRESHNESS_BUDGET_DAYS: Mapping[UpdateFrequency, float] = {
    UpdateFrequency.FAST: 1.0,
    UpdateFrequency.SLOW: 30.0,
    UpdateFrequency.STATIC: 3650.0,
}


class Attribution(str, Enum):
    RETRIEVAL = "retrieval-attributed"
    GENERATION = "generation-attributed"
    BOTH = "both"
    NEITHER = "neither"


class FixRoute(str, Enum):
    RETRIEVAL_DEBUG = "retrieval-debugging"
    PROMPT_EDIT = "prompt-editing"
    BOTH_STAGES = "both-stages"
    ESCALATE = "escalate"


class CollapsedScoreError(ValueError):
    """Raised when a single groundedness score is requested.

    The three axes have different remediations; one number cannot
    route a fix. Read the per-axis verdicts instead.
    """


def _check_id(value: str, field: str) -> str:
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"{field} must be a non-empty string")
    return value


def _check_ids(values: tuple[str, ...], field: str) -> tuple[str, ...]:
    seen: set[str] = set()
    for value in values:
        _check_id(value, field)
        if value in seen:
            raise ValueError(f"{field} has duplicate id {value!r}")
        seen.add(value)
    return values


@dataclass(frozen=True)
class SourceDoc:
    """One corpus source with slice and freshness metadata."""

    doc_id: str
    slice_name: str
    update_frequency: UpdateFrequency
    age_days: float

    def __post_init__(self) -> None:
        _check_id(self.doc_id, "doc_id")
        _check_id(self.slice_name, "slice_name")
        if not isinstance(self.update_frequency, UpdateFrequency):
            raise TypeError("update_frequency must be an UpdateFrequency")
        if isinstance(self.age_days, bool) or not isinstance(
            self.age_days, (int, float)
        ):
            raise TypeError("age_days must be a number")
        if not math.isfinite(self.age_days) or self.age_days < 0:
            raise ValueError("age_days must be finite and >= 0")

    @property
    def is_stale(self) -> bool:
        return self.age_days > FRESHNESS_BUDGET_DAYS[self.update_frequency]


@dataclass(frozen=True)
class RetrievedDoc:
    """One retrieved doc with its rank (1-based)."""

    doc_id: str
    rank: int

    def __post_init__(self) -> None:
        _check_id(self.doc_id, "doc_id")
        if isinstance(self.rank, bool) or not isinstance(self.rank, int):
            raise TypeError("rank must be an int")
        if self.rank < 1:
            raise ValueError("rank must be >= 1")


@dataclass(frozen=True)
class Claim:
    """One answer claim with declared support and its citations.

    ``supporting_doc_ids`` is ground truth: the docs that support
    the claim. ``cited_doc_ids`` is what the answer actually cited.
    """

    claim_id: str
    supporting_doc_ids: tuple[str, ...]
    cited_doc_ids: tuple[str, ...]

    def __post_init__(self) -> None:
        _check_id(self.claim_id, "claim_id")
        _check_ids(self.supporting_doc_ids, "supporting_doc_ids")
        _check_ids(self.cited_doc_ids, "cited_doc_ids")


@dataclass(frozen=True)
class AxisExpectations:
    """Per-axis expected verdicts declared by the case author."""

    coverage: AxisVerdict
    faithfulness: AxisVerdict
    citation_correctness: AxisVerdict

    def for_axis(self, axis: Axis) -> AxisVerdict:
        if axis is Axis.COVERAGE:
            return self.coverage
        if axis is Axis.FAITHFULNESS:
            return self.faithfulness
        return self.citation_correctness


@dataclass(frozen=True)
class GroundednessCase:
    """One recorded case: required docs, retrieved docs, claims."""

    case_id: str
    slice_name: str
    required_doc_ids: tuple[str, ...]
    retrieved: tuple[RetrievedDoc, ...]
    claims: tuple[Claim, ...]
    expected: AxisExpectations | None = None

    def __post_init__(self) -> None:
        _check_id(self.case_id, "case_id")
        _check_id(self.slice_name, "slice_name")
        _check_ids(self.required_doc_ids, "required_doc_ids")
        _check_ids(tuple(d.doc_id for d in self.retrieved), "retrieved")
        ranks = [d.rank for d in self.retrieved]
        if len(set(ranks)) != len(ranks):
            raise ValueError("retrieved ranks must be unique")
        _check_ids(tuple(c.claim_id for c in self.claims), "claims")

    @property
    def retrieved_ids(self) -> frozenset[str]:
        return frozenset(d.doc_id for d in self.retrieved)





@dataclass(frozen=True)
class GroundednessPolicy:
    """Per-axis pass thresholds. Each axis gates on its own."""

    coverage_threshold: float = 1.0
    faithfulness_threshold: float = 1.0
    citation_threshold: float = 1.0

    def __post_init__(self) -> None:
        for name, value in (
            ("coverage_threshold", self.coverage_threshold),
            ("faithfulness_threshold", self.faithfulness_threshold),
            ("citation_threshold", self.citation_threshold),
        ):
            if isinstance(value, bool) or not isinstance(value, (int, float)):
                raise TypeError(f"{name} must be a number")
            if not math.isfinite(value) or not 0.0 < value <= 1.0:
                raise ValueError(f"{name} must be in (0, 1]")

    def threshold_for(self, axis: Axis) -> float:
        if axis is Axis.COVERAGE:
            return self.coverage_threshold
        if axis is Axis.FAITHFULNESS:
            return self.faithfulness_threshold
        return self.citation_threshold


def default_groundedness_policy() -> GroundednessPolicy:
    return GroundednessPolicy()


@dataclass(frozen=True)
class AxisResult:
    """One axis measurement: rate, verdict, and the named misses."""

    axis: Axis
    rate: float | None  # None when UNMEASURED
    verdict: AxisVerdict
    numerator: int
    denominator: int
    misses: tuple[str, ...]  # doc ids (coverage) or claim ids

    def to_dict(self) -> dict[str, object]:
        return {
            "axis": self.axis.value,
            "rate": self.rate,
            "verdict": self.verdict.value,
            "numerator": self.numerator,
            "denominator": self.denominator,
            "misses": list(self.misses),
        }


@dataclass(frozen=True)
class AxisReport:
    """Per-case report: three axes, separately. No aggregate field."""

    case_id: str
    slice_name: str
    coverage: AxisResult
    faithfulness: AxisResult
    citation_correctness: AxisResult
    expected_mismatches: tuple[Axis, ...]

    def for_axis(self, axis: Axis) -> AxisResult:
        if axis is Axis.COVERAGE:
            return self.coverage
        if axis is Axis.FAITHFULNESS:
            return self.faithfulness
        return self.citation_correctness

    @property
    def all_axes_pass(self) -> bool:
        """True only when every axis measured and passed.

        This is a conjunction for gating, not a score: it carries
        no magnitude and cannot rank two failing cases.
        """
        return all(self.for_axis(a).verdict is AxisVerdict.PASS for a in AXES)


    @property
    def unmeasured_axes(self) -> tuple[Axis, ...]:
        return tuple(
            a for a in AXES if self.for_axis(a).verdict is AxisVerdict.UNMEASURED
        )

    def to_dict(self) -> dict[str, object]:
        return {
            "case_id": self.case_id,
            "slice": self.slice_name,
            "axes": {a.value: self.for_axis(a).to_dict() for a in AXES},
            "all_axes_pass": self.all_axes_pass,
            "expected_mismatches": [a.value for a in self.expected_mismatches],
        }


def collapse_axes(report: AxisReport) -> float:
    """Refuse to collapse the three axes into one score."""
    raise CollapsedScoreError(
        f"case {report.case_id}: coverage, faithfulness, and "
        "citation-correctness have different remediations and are "
        "never collapsed into one groundedness score; read the "
        "per-axis verdicts"
    )


def _axis_result(
    axis: Axis,
    numerator: int,
    denominator: int,
    misses: tuple[str, ...],
    policy: GroundednessPolicy,
) -> AxisResult:
    if denominator == 0:
        return AxisResult(axis, None, AxisVerdict.UNMEASURED, 0, 0, misses)
    rate = numerator / denominator
    verdict = (
        AxisVerdict.PASS if rate >= policy.threshold_for(axis) else AxisVerdict.FAIL
    )
    return AxisResult(axis, rate, verdict, numerator, denominator, misses)


def evaluate_case(
    case: GroundednessCase,
    policy: GroundednessPolicy | None = None,
) -> AxisReport:
    """Measure the three axes for one case, separately."""
    pol = policy or default_groundedness_policy()
    retrieved = case.retrieved_ids

    missing = tuple(d for d in case.required_doc_ids if d not in retrieved)
    coverage = _axis_result(
        Axis.COVERAGE,
        len(case.required_doc_ids) - len(missing),
        len(case.required_doc_ids),
        missing,
        pol,
    )

    unsupported = tuple(
        c.claim_id
        for c in case.claims
        if not (set(c.supporting_doc_ids) & retrieved)
    )
    faithfulness = _axis_result(
        Axis.FAITHFULNESS,
        len(case.claims) - len(unsupported),
        len(case.claims),
        unsupported,
        pol,
    )

    def citation_ok(claim: Claim) -> bool:
        if not claim.cited_doc_ids:
            return False
        supporting = set(claim.supporting_doc_ids)
        return all(
            cited in supporting and cited in retrieved
            for cited in claim.cited_doc_ids
        )

    bad_citations = tuple(c.claim_id for c in case.claims if not citation_ok(c))
    citation = _axis_result(
        Axis.CITATION_CORRECTNESS,
        len(case.claims) - len(bad_citations),
        len(case.claims),
        bad_citations,
        pol,
    )

    results = {
        Axis.COVERAGE: coverage,
        Axis.FAITHFULNESS: faithfulness,
        Axis.CITATION_CORRECTNESS: citation,
    }
    mismatches: tuple[Axis, ...] = ()
    if case.expected is not None:
        mismatches = tuple(
            a
            for a in AXES
            if results[a].verdict is not case.expected.for_axis(a)
        )
    return AxisReport(
        case_id=case.case_id,
        slice_name=case.slice_name,
        coverage=coverage,
        faithfulness=faithfulness,
        citation_correctness=citation,
        expected_mismatches=mismatches,
    )


# A generator under test: given a prompt variant id and the retrieved
# doc ids (in rank order), produce the answer's claims. The protocol
# varies one input at a time; the callable owns everything else.
GenerateFn = Callable[[str, tuple[str, ...]], tuple[Claim, ...]]


@dataclass(frozen=True)
class AttributionReport:
    """Hold-fixed 2x2 outcome for one failing case."""

    case_id: str
    attribution: Attribution
    baseline: AxisReport
    prompt_varied: AxisReport  # retrieval held fixed, prompt varied
    retrieval_varied: AxisReport  # prompt held fixed, oracle retrieval
    both_varied: AxisReport
    stale_required_doc_ids: tuple[str, ...]

    def to_dict(self) -> dict[str, object]:
        return {
            "case_id": self.case_id,
            "attribution": self.attribution.value,
            "baseline": self.baseline.to_dict(),
            "prompt_varied_retrieval_held": self.prompt_varied.to_dict(),
            "retrieval_varied_prompt_held": self.retrieval_varied.to_dict(),
            "both_varied": self.both_varied.to_dict(),
            "stale_required_doc_ids": list(self.stale_required_doc_ids),
        }


def _oracle_retrieved(case: GroundednessCase) -> tuple[RetrievedDoc, ...]:
    """Oracle retrieval: every required doc, ranked first.

    Non-required retrieved docs keep their relative order after the
    required set, so the varied cell changes coverage, not the
    distractor set.
    """
    required = list(case.required_doc_ids)
    extras = [
        d.doc_id
        for d in sorted(case.retrieved, key=lambda d: d.rank)
        if d.doc_id not in set(required)
    ]
    return tuple(
        RetrievedDoc(doc_id=doc_id, rank=i + 1)
        for i, doc_id in enumerate(required + extras)
    )


def attribute_failure(
    case: GroundednessCase,
    generate: GenerateFn,
    *,
    baseline_prompt: str,
    variant_prompt: str,
    sources: Mapping[str, SourceDoc] | None = None,
    policy: GroundednessPolicy | None = None,
) -> AttributionReport:
    """Run the hold-fixed paired experiments for one case.

    Baseline claims come from ``generate(baseline_prompt, retrieved)``
    so all four cells share one generator; the recorded claims on
    the case are not reused, because a recording cannot answer a
    varied prompt or a varied retrieved set.
    """
    if baseline_prompt == variant_prompt:
        raise ValueError(
            "variant_prompt must differ from baseline_prompt; holding "
            "both fixed attributes nothing"
        )
    pol = policy or default_groundedness_policy()
    oracle = _oracle_retrieved(case)

    def cell(prompt: str, retrieved: tuple[RetrievedDoc, ...]) -> AxisReport:
        ids = tuple(d.doc_id for d in sorted(retrieved, key=lambda d: d.rank))
        claims = generate(prompt, ids)
        varied = GroundednessCase(
            case_id=case.case_id,
            slice_name=case.slice_name,
            required_doc_ids=case.required_doc_ids,
            retrieved=retrieved,
            claims=claims,
        )
        return evaluate_case(varied, pol)

    baseline = cell(baseline_prompt, case.retrieved)
    prompt_varied = cell(variant_prompt, case.retrieved)
    retrieval_varied = cell(baseline_prompt, oracle)
    both_varied = cell(variant_prompt, oracle)
    stale: tuple[str, ...] = ()
    if sources is not None:
        stale = _fast_slice_stale(case, sources)

    if baseline.all_axes_pass:
        attribution = Attribution.NEITHER
    elif stale and baseline.coverage.verdict is AxisVerdict.FAIL:
        # A stale required source on a fast-changing slice is a
        # retrieval-stage fault by construction; freshness is not
        # generation's to fix. Slow/static staleness does not
        # override the hold-fixed evidence.
        attribution = Attribution.RETRIEVAL
    else:
        prompt_fixes = prompt_varied.all_axes_pass
        retrieval_fixes = retrieval_varied.all_axes_pass
        if retrieval_fixes and not prompt_fixes:
            attribution = Attribution.RETRIEVAL
        elif prompt_fixes and not retrieval_fixes:
            attribution = Attribution.GENERATION
        elif prompt_fixes and retrieval_fixes or both_varied.all_axes_pass:
            attribution = Attribution.BOTH
        else:
            attribution = Attribution.NEITHER

    return AttributionReport(
        case_id=case.case_id,
        attribution=attribution,
        baseline=baseline,
        prompt_varied=prompt_varied,
        retrieval_varied=retrieval_varied,
        both_varied=both_varied,
        stale_required_doc_ids=stale,
    )


@dataclass(frozen=True)
class RoutingDecision:
    """Where the fix goes, and whether prompt editing is allowed."""

    case_id: str
    route: FixRoute
    prompt_edit_allowed: bool
    reason: str

    def to_dict(self) -> dict[str, object]:
        return {
            "case_id": self.case_id,
            "route": self.route.value,
            "prompt_edit_allowed": self.prompt_edit_allowed,
            "reason": self.reason,
        }


def _fast_slice_stale(
    case: GroundednessCase, sources: Mapping[str, SourceDoc]
) -> tuple[str, ...]:
    return tuple(
        doc_id
        for doc_id in case.required_doc_ids
        if doc_id in sources
        and sources[doc_id].update_frequency is UpdateFrequency.FAST
        and sources[doc_id].is_stale
    )


def route_fix(
    case: GroundednessCase,
    report: AxisReport,
    attribution: Attribution,
    *,
    sources: Mapping[str, SourceDoc] | None = None,
    baseline_coverage_rate: float | None = None,
) -> RoutingDecision:
    """Route a failing case to its owning stage.

    Hard rule: a coverage failure (or a coverage regression against
    a recorded baseline) on a fast-changing slice with a stale
    required source routes to retrieval debugging and forbids
    prompt editing, whatever the attribution says. Prompt edits
    must never patch an index or freshness problem.
    """
    if sources is not None:
        stale_fast = _fast_slice_stale(case, sources)
        coverage_failed = report.coverage.verdict is AxisVerdict.FAIL
        regressed = (
            baseline_coverage_rate is not None
            and report.coverage.rate is not None
            and report.coverage.rate < baseline_coverage_rate
        )
        if stale_fast and (coverage_failed or regressed):
            return RoutingDecision(
                case_id=case.case_id,
                route=FixRoute.RETRIEVAL_DEBUG,
                prompt_edit_allowed=False,
                reason=(
                    "coverage failure/regression on a fast-changing "
                    f"slice with stale required sources {list(stale_fast)}: "
                    "retrieval debugging owns this; prompt editing is "
                    "forbidden for this case"
                ),
            )
    if attribution is Attribution.RETRIEVAL:
        return RoutingDecision(
            case.case_id, FixRoute.RETRIEVAL_DEBUG, False,
            "hold-fixed protocol attributes the failure to retrieval",
        )
    if attribution is Attribution.GENERATION:
        return RoutingDecision(
            case.case_id, FixRoute.PROMPT_EDIT, True,
            "hold-fixed protocol attributes the failure to generation",
        )
    if attribution is Attribution.BOTH:
        return RoutingDecision(
            case.case_id, FixRoute.BOTH_STAGES, True,
            "both stages move the failure; fix retrieval and generation",
        )
    return RoutingDecision(
        case.case_id, FixRoute.ESCALATE, False,
        "neither stage move fixes the case; escalate instead of guessing",
    )


def route_recorded_case(
    case: GroundednessCase,
    report: AxisReport,
    *,
    sources: Mapping[str, SourceDoc] | None = None,
    baseline_coverage_rate: float | None = None,
) -> RoutingDecision:
    """Route a recorded case from its axis pattern.

    A recording cannot answer a varied prompt or retrieved set, so
    this is axis-derived routing, not hold-fixed attribution: a
    coverage failure alone routes to retrieval, faithfulness or
    citation failure with coverage passing routes to generation,
    failures on both sides route to both stages, and the stale
    fast-slice hard rule overrides everything. Use
    ``attribute_failure`` with a live generator for causal
    attribution.
    """
    coverage_failed = report.coverage.verdict is AxisVerdict.FAIL
    generation_failed = (
        report.faithfulness.verdict is AxisVerdict.FAIL
        or report.citation_correctness.verdict is AxisVerdict.FAIL
    )
    if coverage_failed and generation_failed:
        attribution = Attribution.BOTH
    elif coverage_failed:
        attribution = Attribution.RETRIEVAL
    elif generation_failed:
        attribution = Attribution.GENERATION
    else:
        attribution = Attribution.NEITHER
    decision = route_fix(
        case,
        report,
        attribution,
        sources=sources,
        baseline_coverage_rate=baseline_coverage_rate,
    )
    return RoutingDecision(
        case_id=decision.case_id,
        route=decision.route,
        prompt_edit_allowed=decision.prompt_edit_allowed,
        reason=decision.reason + " (axis-derived from a recorded case)",
    )


@dataclass(frozen=True)
class BatteryReport:
    """A labeled battery: attribution checked against injected faults."""

    reports: tuple[AttributionReport, ...]
    expected: Mapping[str, Attribution]
    mismatches: tuple[str, ...]  # case ids whose attribution disagrees

    @property
    def matches_injected_faults(self) -> bool:
        return not self.mismatches

    def to_dict(self) -> dict[str, object]:
        return {
            "cases": [r.to_dict() for r in self.reports],
            "expected": {k: v.value for k, v in sorted(self.expected.items())},
            "mismatches": list(self.mismatches),
            "matches_injected_faults": self.matches_injected_faults,
        }


def run_battery(
    labeled: Mapping[str, Attribution],
    reports: tuple[AttributionReport, ...],
) -> BatteryReport:
    """Check attribution reports against injected-fault labels.

    Every labeled case must have a report and every report must be
    labeled; an unlabeled or missing case is a mismatch, never
    silently dropped.
    """
    by_id = {r.case_id: r for r in reports}
    mismatches: list[str] = []
    for case_id, expected in sorted(labeled.items()):
        report = by_id.get(case_id)
        if report is None or report.attribution is not expected:
            mismatches.append(case_id)
    for report in reports:
        if report.case_id not in labeled:
            mismatches.append(report.case_id)
    return BatteryReport(
        reports=reports,
        expected=dict(labeled),
        mismatches=tuple(sorted(set(mismatches))),
    )


# --- JSON boundary: parse into typed values, refuse anything else ---


def _as_mapping(value: object, field: str) -> Mapping[str, object]:
    if not isinstance(value, dict):
        raise TypeError(f"{field} must be an object")
    result: dict[str, object] = {}
    for key, item in value.items():
        if not isinstance(key, str):
            raise TypeError(f"{field} keys must be strings")
        result[key] = item
    return result


def _as_list(value: object, field: str) -> list[object]:
    if not isinstance(value, list):
        raise TypeError(f"{field} must be a list")
    return value


def _as_str(value: object, field: str) -> str:
    if not isinstance(value, str):
        raise TypeError(f"{field} must be a string")
    return value


def _as_str_tuple(value: object, field: str) -> tuple[str, ...]:
    return tuple(_as_str(item, field) for item in _as_list(value, field))


def _required(mapping: Mapping[str, object], key: str, field: str) -> object:
    if key not in mapping:
        raise ValueError(f"{field} is missing {key!r}")
    return mapping[key]


def _verdict_from(value: object, field: str) -> AxisVerdict:
    text = _as_str(value, field)
    try:
        return AxisVerdict(text)
    except ValueError:
        raise ValueError(
            f"{field} must be one of {[v.value for v in AxisVerdict]}"
        ) from None


def case_from_dict(value: object) -> GroundednessCase:
    """Parse one case object into a typed GroundednessCase."""
    raw = _as_mapping(value, "case")
    retrieved: list[RetrievedDoc] = []
    for item in _as_list(_required(raw, "retrieved", "case"), "retrieved"):
        doc = _as_mapping(item, "retrieved entry")
        rank = _required(doc, "rank", "retrieved entry")
        if isinstance(rank, bool) or not isinstance(rank, int):
            raise TypeError("retrieved rank must be an int")
        retrieved.append(
            RetrievedDoc(
                doc_id=_as_str(_required(doc, "doc_id", "retrieved entry"), "doc_id"),
                rank=rank,
            )
        )
    claims: list[Claim] = []
    for item in _as_list(_required(raw, "claims", "case"), "claims"):
        claim = _as_mapping(item, "claim")
        claims.append(
            Claim(
                claim_id=_as_str(_required(claim, "claim_id", "claim"), "claim_id"),
                supporting_doc_ids=_as_str_tuple(
                    _required(claim, "supporting_doc_ids", "claim"),
                    "supporting_doc_ids",
                ),
                cited_doc_ids=_as_str_tuple(
                    _required(claim, "cited_doc_ids", "claim"), "cited_doc_ids"
                ),
            )
        )
    expected: AxisExpectations | None = None
    if "expected" in raw and raw["expected"] is not None:
        exp = _as_mapping(raw["expected"], "expected")
        expected = AxisExpectations(
            coverage=_verdict_from(_required(exp, "coverage", "expected"), "coverage"),
            faithfulness=_verdict_from(
                _required(exp, "faithfulness", "expected"), "faithfulness"
            ),
            citation_correctness=_verdict_from(
                _required(exp, "citation_correctness", "expected"),
                "citation_correctness",
            ),
        )
    return GroundednessCase(
        case_id=_as_str(_required(raw, "case_id", "case"), "case_id"),
        slice_name=_as_str(_required(raw, "slice", "case"), "slice"),
        required_doc_ids=_as_str_tuple(
            _required(raw, "required_doc_ids", "case"), "required_doc_ids"
        ),
        retrieved=tuple(retrieved),
        claims=tuple(claims),
        expected=expected,
    )


def cases_from_json(text: str) -> tuple[GroundednessCase, ...]:
    """Parse a JSON list of cases (or {"cases": [...]}) typed."""
    try:
        parsed: object = json.loads(text)
    except json.JSONDecodeError as e:
        raise ValueError(f"invalid JSON: {e}") from None
    if isinstance(parsed, dict):
        items = _as_list(_required(_as_mapping(parsed, "root"), "cases", "root"), "cases")
    else:
        items = _as_list(parsed, "root")
    cases = tuple(case_from_dict(item) for item in items)
    if not cases:
        raise ValueError("at least one case is required")
    _check_ids(tuple(c.case_id for c in cases), "case_id")
    return cases


def sources_from_json(text: str) -> dict[str, SourceDoc]:
    """Parse a JSON list of source docs keyed by doc_id."""
    try:
        parsed: object = json.loads(text)
    except json.JSONDecodeError as e:
        raise ValueError(f"invalid JSON: {e}") from None
    sources: dict[str, SourceDoc] = {}
    for item in _as_list(parsed, "sources"):
        raw = _as_mapping(item, "source")
        frequency_text = _as_str(
            _required(raw, "update_frequency", "source"), "update_frequency"
        )
        try:
            frequency = UpdateFrequency(frequency_text)
        except ValueError:
            raise ValueError(
                "update_frequency must be one of "
                f"{[f.value for f in UpdateFrequency]}"
            ) from None
        age = _required(raw, "age_days", "source")
        if isinstance(age, bool) or not isinstance(age, (int, float)):
            raise TypeError("age_days must be a number")
        doc = SourceDoc(
            doc_id=_as_str(_required(raw, "doc_id", "source"), "doc_id"),
            slice_name=_as_str(_required(raw, "slice", "source"), "slice"),
            update_frequency=frequency,
            age_days=float(age),
        )
        if doc.doc_id in sources:
            raise ValueError(f"duplicate source doc_id {doc.doc_id!r}")
        sources[doc.doc_id] = doc
    return sources
