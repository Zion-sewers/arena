"""Groundedness triangle eval (arena#66).

Retrieval-augmented generation fails in three different places, and a
single "groundedness score" hides which one. This module keeps the
three axes separate, structurally: the report carries one verdict per
axis and no collapsed aggregate field exists to quote instead.

* COVERAGE: was the relevant evidence retrieved at all? Required doc
  ids found in the retrieved ranking, missing coverage on declared
  critical slices, and rank instability across repeated retrieval runs.
* FAITHFULNESS: are the answer's claims supported by the retrieved
  evidence? A claim whose supporting docs were not retrieved is
  unsupported here even if it happens to be true from memory: the
  evidence gate is what is being graded.
* CITATION: do citations point at the correct evidence? A citation is
  correct only when every cited doc was retrieved and supports the
  claim. Citing a doc that was never retrieved, citing a retrieved doc
  that does not support the claim, and leaving a claim uncited are all
  citation failures, named separately.

Stage attribution is a hold-fixed protocol, not a guess. For a failing
case the caller records two paired experiments: hold the retrieved
context fixed and vary the prompt (tests whether generation obeys the
evidence gate), and hold the prompt fixed and vary the retrieved
context (tests whether retrieval supplies the right evidence). The
protocol refuses pairs that do not actually hold the named factor
fixed. Whichever experiment repairs every baseline-failing axis owns
the failure: retrieval-attributed, generation-attributed, both (each
repair alone suffices), or neither (neither repair suffices, so the
fault is elsewhere or needs both repairs at once).

Slice-aware freshness: sources carry update-frequency metadata. A
coverage failure (or a coverage regression versus a recorded baseline)
on a fast-changing slice routes to retrieval debugging, never to
prompt editing, and the routing function enforces that: it cannot
return the prompt-edit route for such a case.

What this module is NOT. It runs no retriever and no generator:
recorded cases in, per-axis verdicts out, reproducible in CI. It
cannot judge whether the declared required/supporting labels are the
right labels. An absent signal (no required docs, no claims, no
repeated runs, no paired experiments) is UNMEASURED, never a vacuous
PASS.
"""

from __future__ import annotations

import json
import math
from dataclasses import dataclass
from enum import Enum


class GroundednessAxis(Enum):
    COVERAGE = "coverage"
    FAITHFULNESS = "faithfulness"
    CITATION = "citation"


class AxisVerdict(Enum):
    PASS = "PASS"
    FAIL = "FAIL"
    UNMEASURED = "UNMEASURED"


class StageAttribution(Enum):
    RETRIEVAL = "retrieval-attributed"
    GENERATION = "generation-attributed"
    BOTH = "both"
    NEITHER = "neither"
    UNMEASURED = "unmeasured"


class Route(Enum):
    RETRIEVAL_DEBUG = "retrieval-debug"
    PROMPT_EDIT = "prompt-edit"
    BOTH_STAGES = "both-stages"
    INVESTIGATE = "investigate"
    NONE = "none"


class UpdateFrequency(Enum):
    FAST = "fast"
    SLOW = "slow"


def _require_text(value: object, what: str) -> str:
    if not isinstance(value, str):
        raise TypeError(f"{what} must be a string")
    if not value.strip():
        raise ValueError(f"{what} must be a non-empty string")
    return value


def _require_id_tuple(value: object, what: str) -> tuple[str, ...]:
    if not isinstance(value, tuple) or not all(isinstance(v, str) for v in value):
        raise TypeError(f"{what} must be a tuple of str")
    for item in value:
        _require_text(item, what)
    if len(set(value)) != len(value):
        raise ValueError(f"{what} must not contain duplicates")
    return value


def _require_unit(value: object, what: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise TypeError(f"{what} must be a number")
    number = float(value)
    if not math.isfinite(number) or not 0.0 <= number <= 1.0:
        raise ValueError(f"{what} must be in [0, 1]")
    return number


@dataclass(frozen=True)
class SourceDoc:
    """A corpus source with freshness metadata (slice + update rate)."""

    doc_id: str
    slice_id: str
    update_frequency: UpdateFrequency

    def __post_init__(self) -> None:
        _require_text(self.doc_id, "source doc id")
        _require_text(self.slice_id, "source slice id")
        if not isinstance(self.update_frequency, UpdateFrequency):
            raise TypeError("update_frequency must be an UpdateFrequency")


@dataclass(frozen=True)
class Claim:
    """One answer claim with declared ground truth and its citations.

    ``supporting_doc_ids`` is the labeled ground truth: docs that
    actually support the claim. ``cited_doc_ids`` is what the answer
    cited. The two are graded independently on purpose.
    """

    claim_id: str
    supporting_doc_ids: tuple[str, ...]
    cited_doc_ids: tuple[str, ...] = ()

    def __post_init__(self) -> None:
        _require_text(self.claim_id, "claim id")
        _require_id_tuple(self.supporting_doc_ids, "supporting_doc_ids")
        _require_id_tuple(self.cited_doc_ids, "cited_doc_ids")


@dataclass(frozen=True)
class GroundednessCase:
    """One recorded retrieval+generation case.

    ``retrieved_doc_ids`` is the ranked retrieval result the generator
    saw. ``repeated_retrievals`` optionally records the same query run
    again (rank-instability signal); each entry is one full ranking.
    """

    case_id: str
    slice_id: str
    prompt_id: str
    required_doc_ids: tuple[str, ...]
    retrieved_doc_ids: tuple[str, ...]
    claims: tuple[Claim, ...] = ()
    repeated_retrievals: tuple[tuple[str, ...], ...] = ()

    def __post_init__(self) -> None:
        _require_text(self.case_id, "case id")
        _require_text(self.slice_id, "case slice id")
        _require_text(self.prompt_id, "prompt id")
        _require_id_tuple(self.required_doc_ids, "required_doc_ids")
        _require_id_tuple(self.retrieved_doc_ids, "retrieved_doc_ids")
        if not isinstance(self.claims, tuple) or not all(
            isinstance(c, Claim) for c in self.claims
        ):
            raise TypeError("claims must be a tuple of Claim")
        claim_ids = [c.claim_id for c in self.claims]
        if len(set(claim_ids)) != len(claim_ids):
            raise ValueError("claim ids must not contain duplicates")
        if not isinstance(self.repeated_retrievals, tuple):
            raise TypeError("repeated_retrievals must be a tuple of rankings")
        for ranking in self.repeated_retrievals:
            _require_id_tuple(ranking, "repeated retrieval ranking")


@dataclass(frozen=True)
class HoldFixedPair:
    """The two paired experiments for one failing baseline case.

    ``prompt_varied`` holds retrieved context fixed and varies the
    prompt; ``context_varied`` holds the prompt fixed and varies the
    retrieved context. Construction refuses pairs that break the
    hold-fixed contract, so attribution can never be computed from an
    experiment that changed both factors at once.
    """

    baseline: GroundednessCase
    prompt_varied: GroundednessCase
    context_varied: GroundednessCase

    def __post_init__(self) -> None:
        for name in ("baseline", "prompt_varied", "context_varied"):
            if not isinstance(getattr(self, name), GroundednessCase):
                raise TypeError(f"{name} must be a GroundednessCase")
        base = self.baseline
        if self.prompt_varied.case_id != base.case_id:
            raise ValueError("prompt_varied must be the same case as baseline")
        if self.context_varied.case_id != base.case_id:
            raise ValueError("context_varied must be the same case as baseline")
        if self.prompt_varied.retrieved_doc_ids != base.retrieved_doc_ids:
            raise ValueError(
                "prompt_varied must hold retrieved context fixed "
                "(retrieved_doc_ids differ from baseline)"
            )
        if self.prompt_varied.prompt_id == base.prompt_id:
            raise ValueError("prompt_varied must actually vary the prompt")
        if self.context_varied.prompt_id != base.prompt_id:
            raise ValueError(
                "context_varied must hold the prompt fixed "
                "(prompt_id differs from baseline)"
            )
        if self.context_varied.retrieved_doc_ids == base.retrieved_doc_ids:
            raise ValueError("context_varied must actually vary retrieved context")
        for varied in (self.prompt_varied, self.context_varied):
            if varied.required_doc_ids != base.required_doc_ids:
                raise ValueError("paired experiments must keep required_doc_ids fixed")
            if varied.slice_id != base.slice_id:
                raise ValueError("paired experiments must keep slice_id fixed")
            # Ground truth is not generator output: claim ids and
            # supporting docs are identical across arms, only citations
            # may move. Relabeling support or dropping a claim would
            # manufacture attribution instead of measuring it.
            if [(c.claim_id, c.supporting_doc_ids) for c in varied.claims] != [
                (c.claim_id, c.supporting_doc_ids) for c in base.claims
            ]:
                raise ValueError(
                    "paired experiments must keep claim ids and "
                    "supporting_doc_ids fixed (only cited_doc_ids may vary)"
                )
        # The prompt arm holds retrieval fixed, repeated runs included:
        # a rank-instability failure is a retrieval signal and must not
        # be repairable by the prompt arm. The context arm varies
        # retrieval, so its repeated runs are its own.
        if self.prompt_varied.repeated_retrievals != base.repeated_retrievals:
            raise ValueError(
                "prompt_varied must hold repeated_retrievals fixed"
            )


@dataclass(frozen=True)
class GroundednessPolicy:
    min_coverage: float = 1.0
    min_faithfulness: float = 1.0
    min_citation: float = 1.0
    max_rank_instability: float = 0.0
    critical_slices: frozenset[str] = frozenset()
    min_attribution_accuracy: float = 1.0

    def __post_init__(self) -> None:
        _require_unit(self.min_coverage, "min_coverage")
        _require_unit(self.min_faithfulness, "min_faithfulness")
        _require_unit(self.min_citation, "min_citation")
        _require_unit(self.max_rank_instability, "max_rank_instability")
        _require_unit(self.min_attribution_accuracy, "min_attribution_accuracy")
        if not isinstance(self.critical_slices, frozenset) or not all(
            isinstance(s, str) for s in self.critical_slices
        ):
            raise TypeError("critical_slices must be a frozenset of str")
        for slice_id in self.critical_slices:
            _require_text(slice_id, "critical slice id")


@dataclass(frozen=True)
class AxisResult:
    axis: GroundednessAxis
    verdict: AxisVerdict
    value: float | None  # None when absent: absent is not zero.
    detail: str

    def __post_init__(self) -> None:
        if not isinstance(self.axis, GroundednessAxis):
            raise TypeError("axis must be a GroundednessAxis")
        if not isinstance(self.verdict, AxisVerdict):
            raise TypeError("verdict must be an AxisVerdict")
        if self.value is not None:
            _require_unit(self.value, "axis value")
        if self.verdict in (AxisVerdict.PASS, AxisVerdict.FAIL) and self.value is None:
            raise ValueError("a PASS/FAIL axis result must carry its measured value")
        _require_text(self.detail, "axis detail")

    def to_dict(self) -> dict[str, object]:
        return {
            "axis": self.axis.value,
            "verdict": self.verdict.value,
            "value": self.value,
            "detail": self.detail,
        }


@dataclass(frozen=True)
class CaseResult:
    case_id: str
    slice_id: str
    axes: tuple[AxisResult, ...]
    attribution: StageAttribution
    route: Route
    rank_instability: float | None
    missing_required: tuple[str, ...]
    unsupported_claims: tuple[str, ...]
    citation_failures: tuple[tuple[str, str], ...]  # (claim_id, reason)

    def __post_init__(self) -> None:
        _require_text(self.case_id, "case id")
        _require_text(self.slice_id, "slice id")
        if not isinstance(self.axes, tuple) or {a.axis for a in self.axes} != set(
            GroundednessAxis
        ) or len(self.axes) != len(GroundednessAxis):
            raise ValueError("case result must carry exactly one result per axis")
        if not isinstance(self.attribution, StageAttribution):
            raise TypeError("attribution must be a StageAttribution")
        if not isinstance(self.route, Route):
            raise TypeError("route must be a Route")
        if self.rank_instability is not None:
            _require_unit(self.rank_instability, "rank_instability")

    @property
    def verdict(self) -> AxisVerdict:
        verdicts = {a.verdict for a in self.axes}
        if AxisVerdict.FAIL in verdicts:
            return AxisVerdict.FAIL
        if AxisVerdict.UNMEASURED in verdicts:
            return AxisVerdict.UNMEASURED
        return AxisVerdict.PASS

    def axis(self, axis: GroundednessAxis) -> AxisResult:
        for result in self.axes:
            if result.axis is axis:
                return result
        raise KeyError(axis)

    def to_dict(self) -> dict[str, object]:
        return {
            "case_id": self.case_id,
            "slice_id": self.slice_id,
            "verdict": self.verdict.value,
            "axes": [a.to_dict() for a in self.axes],
            "attribution": self.attribution.value,
            "route": self.route.value,
            "rank_instability": self.rank_instability,
            "missing_required": list(self.missing_required),
            "unsupported_claims": list(self.unsupported_claims),
            "citation_failures": [
                {"claim_id": claim_id, "reason": reason}
                for claim_id, reason in self.citation_failures
            ],
        }


@dataclass(frozen=True)
class SliceResult:
    slice_id: str
    update_frequency: UpdateFrequency | None  # None: no source metadata.
    mean_coverage: float | None
    baseline_mean_coverage: float | None
    coverage_regression: bool
    route: Route
    matched_cases: int = 0

    def __post_init__(self) -> None:
        _require_text(self.slice_id, "slice id")
        for name in ("mean_coverage", "baseline_mean_coverage"):
            value = getattr(self, name)
            if value is not None:
                _require_unit(value, name)
        if isinstance(self.matched_cases, bool) or not isinstance(self.matched_cases, int):
            raise TypeError("matched_cases must be an int")
        if self.matched_cases < 0:
            raise ValueError("matched_cases must not be negative")

    def to_dict(self) -> dict[str, object]:
        return {
            "slice_id": self.slice_id,
            "update_frequency": (
                self.update_frequency.value if self.update_frequency else None
            ),
            "mean_coverage": self.mean_coverage,
            "baseline_mean_coverage": self.baseline_mean_coverage,
            "coverage_regression": self.coverage_regression,
            "route": self.route.value,
            "matched_cases": self.matched_cases,
        }


@dataclass(frozen=True)
class GroundednessReport:
    """Per-axis verdicts only. There is deliberately no aggregate
    groundedness score field: collapsing the triangle is the defect
    this eval exists to catch."""

    name: str
    cases: tuple[CaseResult, ...]
    slices: tuple[SliceResult, ...]
    attribution_accuracy: float | None
    labeled_cases: int
    attribution_gate_verdict: AxisVerdict = AxisVerdict.UNMEASURED

    def __post_init__(self) -> None:
        _require_text(self.name, "report name")
        if self.attribution_accuracy is not None:
            _require_unit(self.attribution_accuracy, "attribution_accuracy")
            if self.attribution_gate_verdict is AxisVerdict.UNMEASURED:
                raise ValueError(
                    "a measured attribution accuracy must carry a PASS/FAIL gate"
                )
            if self.labeled_cases <= 0:
                raise ValueError("measured attribution accuracy needs labeled cases")
        elif self.attribution_gate_verdict is not AxisVerdict.UNMEASURED:
            raise ValueError(
                "no attribution accuracy means the gate is UNMEASURED, "
                "never PASS or FAIL"
            )

    @property
    def verdict(self) -> AxisVerdict:
        if not self.cases:
            return AxisVerdict.UNMEASURED
        verdicts = {c.verdict for c in self.cases}
        if AxisVerdict.FAIL in verdicts:
            return AxisVerdict.FAIL
        # A labeled battery whose attribution disagrees with the
        # injected faults fails the gate even when every axis passes.
        if self.attribution_gate_verdict is AxisVerdict.FAIL:
            return AxisVerdict.FAIL
        # A coverage regression on a fast-changing slice is a routed
        # failure, not a footnote under a PASS.
        if any(
            slice_result.coverage_regression
            and slice_result.update_frequency is UpdateFrequency.FAST
            for slice_result in self.slices
        ):
            return AxisVerdict.FAIL
        if any(
            slice_result.coverage_regression
            and slice_result.update_frequency is None
            for slice_result in self.slices
        ):
            # Unknown freshness must not downgrade a possibly
            # fast-slice regression to a green result.
            return AxisVerdict.UNMEASURED
        if AxisVerdict.UNMEASURED in verdicts:
            return AxisVerdict.UNMEASURED
        return AxisVerdict.PASS

    def axis_verdict(self, axis: GroundednessAxis) -> AxisVerdict:
        """Suite verdict for one axis, never merged with the others."""
        verdicts = {c.axis(axis).verdict for c in self.cases}
        if AxisVerdict.FAIL in verdicts:
            return AxisVerdict.FAIL
        if not verdicts or AxisVerdict.UNMEASURED in verdicts:
            return AxisVerdict.UNMEASURED
        return AxisVerdict.PASS

    def to_dict(self) -> dict[str, object]:
        return {
            "name": self.name,
            "verdict": self.verdict.value,
            "axis_verdicts": {
                axis.value: self.axis_verdict(axis).value for axis in GroundednessAxis
            },
            "attribution_accuracy": self.attribution_accuracy,
            "attribution_gate": self.attribution_gate_verdict.value,
            "labeled_cases": self.labeled_cases,
            "cases": [c.to_dict() for c in self.cases],
            "slices": [s.to_dict() for s in self.slices],
        }

    def axis_mean(self, axis: GroundednessAxis) -> float | None:
        values = [
            c.axis(axis).value for c in self.cases
            if c.axis(axis).value is not None
            and c.axis(axis).verdict in (AxisVerdict.PASS, AxisVerdict.FAIL)
        ]
        return sum(values) / len(values) if values else None

    def summary(self) -> str:
        metric_names = {
            GroundednessAxis.COVERAGE: "evidence_coverage_rate",
            GroundednessAxis.FAITHFULNESS: "claim_faithfulness_rate",
            GroundednessAxis.CITATION: "citation_correctness_rate",
        }
        lines = [f"groundedness {self.name}: {self.verdict.value}"]
        for axis in GroundednessAxis:
            mean = self.axis_mean(axis)
            rendered = f"{mean:.4f}" if mean is not None else "unmeasured"
            measured = sum(
                1 for c in self.cases
                if c.axis(axis).verdict in (AxisVerdict.PASS, AxisVerdict.FAIL)
            )
            lines.append(
                f"  {axis.value}: {self.axis_verdict(axis).value} "
                f"{metric_names[axis]}={rendered} "
                f"(measured {measured}/{len(self.cases)} cases)"
            )
        for slice_result in self.slices:
            frequency = (
                slice_result.update_frequency.value
                if slice_result.update_frequency is not None
                else "unknown"
            )
            lines.append(
                f"  slice {slice_result.slice_id} freshness={frequency} "
                f"coverage_regression={slice_result.coverage_regression} "
                f"route={slice_result.route.value}"
            )
        if self.attribution_accuracy is not None:
            lines.append(
                f"  stage_attribution_accuracy={self.attribution_accuracy:.4f} "
                f"over {self.labeled_cases} labeled case(s)"
            )
        for case in self.cases:
            if case.verdict is not AxisVerdict.PASS:
                lines.append(
                    f"  case {case.case_id} [{case.slice_id}] "
                    f"{case.verdict.value} attribution={case.attribution.value} "
                    f"route={case.route.value}"
                )
        return "\n".join(lines)


@dataclass(frozen=True)
class GroundednessSuite:
    name: str
    cases: tuple[GroundednessCase, ...]
    sources: tuple[SourceDoc, ...] = ()
    pairs: tuple[HoldFixedPair, ...] = ()
    baseline_cases: tuple[GroundednessCase, ...] = ()
    expected_attribution: tuple[tuple[str, StageAttribution], ...] = ()
    policy: GroundednessPolicy = GroundednessPolicy()

    def __post_init__(self) -> None:
        _require_text(self.name, "suite name")
        for field_name, kind in (
            ("cases", GroundednessCase),
            ("sources", SourceDoc),
            ("pairs", HoldFixedPair),
            ("baseline_cases", GroundednessCase),
        ):
            value = getattr(self, field_name)
            if not isinstance(value, tuple) or not all(
                isinstance(v, kind) for v in value
            ):
                raise TypeError(f"{field_name} must be a tuple of {kind.__name__}")
        case_ids = [c.case_id for c in self.cases]
        if len(set(case_ids)) != len(case_ids):
            raise ValueError("case ids must not contain duplicates")
        doc_ids = [s.doc_id for s in self.sources]
        if len(set(doc_ids)) != len(doc_ids):
            raise ValueError("source doc ids must not contain duplicates")
        pair_ids = [p.baseline.case_id for p in self.pairs]
        if len(set(pair_ids)) != len(pair_ids):
            raise ValueError("at most one hold-fixed pair per case")
        unknown_pairs = set(pair_ids) - set(case_ids)
        if unknown_pairs:
            raise ValueError(f"hold-fixed pair for unknown case(s): {sorted(unknown_pairs)}")
        cases_by_id = {c.case_id: c for c in self.cases}
        for pair in self.pairs:
            if pair.baseline != cases_by_id[pair.baseline.case_id]:
                raise ValueError(
                    "hold-fixed pair baseline must equal the suite case "
                    f"{pair.baseline.case_id!r} it attributes"
                )
        baseline_ids = [c.case_id for c in self.baseline_cases]
        if len(set(baseline_ids)) != len(baseline_ids):
            raise ValueError("baseline case ids must not contain duplicates")
        for baseline in self.baseline_cases:
            current = cases_by_id.get(baseline.case_id)
            if current is None:
                raise ValueError(f"baseline case for unknown case {baseline.case_id!r}")
            if baseline.slice_id != current.slice_id:
                raise ValueError("baseline case slice_id must match the current case")
            if baseline.required_doc_ids != current.required_doc_ids:
                raise ValueError(
                    "baseline case required_doc_ids must match the current case"
                )
        slice_frequency: dict[str, UpdateFrequency] = {}
        for source in self.sources:
            declared = slice_frequency.setdefault(source.slice_id, source.update_frequency)
            if declared is not source.update_frequency:
                raise ValueError(
                    f"conflicting update_frequency declarations for slice "
                    f"{source.slice_id!r}"
                )
        if not isinstance(self.policy, GroundednessPolicy):
            raise TypeError("policy must be a GroundednessPolicy")
        if not isinstance(self.expected_attribution, tuple):
            raise TypeError("expected_attribution must be a tuple of (case_id, StageAttribution)")
        seen: set[str] = set()
        for entry in self.expected_attribution:
            if (
                not isinstance(entry, tuple)
                or len(entry) != 2
                or not isinstance(entry[0], str)
                or not isinstance(entry[1], StageAttribution)
            ):
                raise TypeError("expected_attribution entries are (case_id, StageAttribution)")
            if entry[0] in seen:
                raise ValueError("expected_attribution case ids must not repeat")
            seen.add(entry[0])
            if entry[0] not in set(case_ids):
                raise ValueError(f"expected attribution for unknown case {entry[0]!r}")


def _rank_instability(case: GroundednessCase) -> float | None:
    """Mean instability across repeated runs: max of set churn
    (1 - Jaccard) and Kendall tau rank distance on common items.

    The baseline ranking counts as one run. Fewer than two rankings in
    total means the signal is absent: None, never a stable-looking 0.
    """
    rankings = (case.retrieved_doc_ids, *case.repeated_retrievals)
    if len(rankings) < 2:
        return None
    total = 0.0
    pairs = 0
    for i in range(len(rankings)):
        for j in range(i + 1, len(rankings)):
            left, right = rankings[i], rankings[j]
            union = set(left) | set(right)
            jaccard = 1.0 if not union else len(set(left) & set(right)) / len(union)
            # Rank order matters, not only membership: Kendall tau
            # distance over the common items, so a reversed ranking
            # is maximally unstable even with identical sets.
            common = [doc for doc in left if doc in set(right)]
            discordant = 0
            comparable = 0
            right_pos = {doc: idx for idx, doc in enumerate(right)}
            for a in range(len(common)):
                for b in range(a + 1, len(common)):
                    comparable += 1
                    if right_pos[common[a]] > right_pos[common[b]]:
                        discordant += 1
            tau = discordant / comparable if comparable else 0.0
            total += max(1.0 - jaccard, tau)
            pairs += 1
    return total / pairs


def _evaluate_case_axes(
    case: GroundednessCase, policy: GroundednessPolicy
) -> tuple[tuple[AxisResult, ...], tuple[str, ...], tuple[str, ...],
           tuple[tuple[str, str], ...], float | None]:
    retrieved = set(case.retrieved_doc_ids)
    missing = tuple(d for d in case.required_doc_ids if d not in retrieved)
    instability = _rank_instability(case)

    if not case.required_doc_ids:
        coverage = AxisResult(
            GroundednessAxis.COVERAGE, AxisVerdict.UNMEASURED, None,
            "no required docs declared; coverage absent, not perfect",
        )
    else:
        value = 1.0 - len(missing) / len(case.required_doc_ids)
        critical = case.slice_id in policy.critical_slices
        floor = 1.0 if critical else policy.min_coverage
        failures: list[str] = []
        if value < floor:
            failures.append(
                f"coverage {value:.3f} below floor {floor:.3f}"
                + (" (critical slice: no missing coverage tolerated)" if critical else "")
                + f"; missing {list(missing)}"
            )
        if instability is not None and instability > policy.max_rank_instability:
            failures.append(
                f"rank instability {instability:.3f} above ceiling "
                f"{policy.max_rank_instability:.3f}"
            )
        if failures:
            coverage = AxisResult(
                GroundednessAxis.COVERAGE, AxisVerdict.FAIL, value, "; ".join(failures)
            )
        elif instability is None:
            coverage = AxisResult(
                GroundednessAxis.COVERAGE,
                AxisVerdict.UNMEASURED,
                value,
                "required docs retrieved but no repeated retrieval runs "
                "recorded; rank instability absent, not stable",
            )
        else:
            coverage = AxisResult(
                GroundednessAxis.COVERAGE,
                AxisVerdict.PASS,
                value,
                f"all required docs retrieved ({value:.3f})",
            )

    unsupported: list[str] = []
    citation_failures: list[tuple[str, str]] = []
    for claim in case.claims:
        if not (set(claim.supporting_doc_ids) & retrieved):
            unsupported.append(claim.claim_id)
        if not claim.cited_doc_ids:
            citation_failures.append((claim.claim_id, "uncited"))
        elif not set(claim.cited_doc_ids) <= retrieved:
            citation_failures.append((claim.claim_id, "cites-unretrieved"))
        elif not set(claim.cited_doc_ids) <= set(claim.supporting_doc_ids):
            citation_failures.append((claim.claim_id, "cites-non-supporting"))

    if not case.claims:
        faithfulness = AxisResult(
            GroundednessAxis.FAITHFULNESS, AxisVerdict.UNMEASURED, None,
            "no claims recorded; faithfulness absent, not perfect",
        )
        citation = AxisResult(
            GroundednessAxis.CITATION, AxisVerdict.UNMEASURED, None,
            "no claims recorded; citation-correctness absent, not perfect",
        )
    else:
        f_value = 1.0 - len(unsupported) / len(case.claims)
        faithfulness = AxisResult(
            GroundednessAxis.FAITHFULNESS,
            AxisVerdict.PASS if f_value >= policy.min_faithfulness else AxisVerdict.FAIL,
            f_value,
            f"unsupported claims {unsupported}" if unsupported else "every claim supported by retrieved evidence",
        )
        c_value = 1.0 - len(citation_failures) / len(case.claims)
        citation = AxisResult(
            GroundednessAxis.CITATION,
            AxisVerdict.PASS if c_value >= policy.min_citation else AxisVerdict.FAIL,
            c_value,
            f"citation failures {citation_failures}" if citation_failures else "every citation points at retrieved supporting evidence",
        )

    return (coverage, faithfulness, citation), missing, tuple(unsupported), tuple(citation_failures), instability


def _attribute(pair: HoldFixedPair, policy: GroundednessPolicy) -> StageAttribution:
    base_axes, *_ = _evaluate_case_axes(pair.baseline, policy)
    failing = {a.axis for a in base_axes if a.verdict is AxisVerdict.FAIL}
    if not failing:
        return StageAttribution.NEITHER

    def repairs(varied: GroundednessCase) -> bool | None:
        # A repair must leave every axis PASS: trading one axis
        # failure for another is not a repair. An arm with an
        # UNMEASURED axis and no failure is unknown, not a repair
        # and not a measured non-repair.
        axes, *_ = _evaluate_case_axes(varied, policy)
        if any(a.verdict is AxisVerdict.FAIL for a in axes):
            return False
        if any(a.verdict is AxisVerdict.UNMEASURED for a in axes):
            return None
        return True

    generation_repairs = repairs(pair.prompt_varied)
    retrieval_repairs = repairs(pair.context_varied)
    if generation_repairs is None or retrieval_repairs is None:
        return StageAttribution.UNMEASURED
    if generation_repairs and retrieval_repairs:
        return StageAttribution.BOTH
    if retrieval_repairs:
        return StageAttribution.RETRIEVAL
    if generation_repairs:
        return StageAttribution.GENERATION
    return StageAttribution.NEITHER


def route_failure(
    attribution: StageAttribution,
    *,
    coverage_failed: bool,
    fast_changing_slice: bool,
    freshness_known: bool = True,
) -> Route:
    """Where the fix goes. Hard rule: a coverage failure on a
    fast-changing slice routes to retrieval debugging, never to prompt
    editing, whatever the attribution says. Freshness is a retrieval
    property; a prompt edit cannot retrieve a doc that is not there.
    """
    if coverage_failed and fast_changing_slice:
        return Route.RETRIEVAL_DEBUG
    if attribution is StageAttribution.RETRIEVAL:
        return Route.RETRIEVAL_DEBUG
    if coverage_failed and not freshness_known:
        # Missing freshness metadata must not permit prompt-edit
        # routing by omission.
        return Route.INVESTIGATE
    if attribution is StageAttribution.GENERATION:
        return Route.PROMPT_EDIT
    if attribution is StageAttribution.BOTH:
        return Route.BOTH_STAGES
    if attribution is StageAttribution.NEITHER:
        return Route.INVESTIGATE
    return Route.INVESTIGATE


def evaluate_groundedness(suite: GroundednessSuite) -> GroundednessReport:
    if not isinstance(suite, GroundednessSuite):
        raise TypeError("suite must be a GroundednessSuite")
    policy = suite.policy
    slice_frequency: dict[str, UpdateFrequency] = {}
    for source in suite.sources:
        existing = slice_frequency.get(source.slice_id)
        if existing is UpdateFrequency.FAST:
            continue
        slice_frequency[source.slice_id] = source.update_frequency
    pairs = {p.baseline.case_id: p for p in suite.pairs}

    results: list[CaseResult] = []
    for case in suite.cases:
        axes, missing, unsupported, citation_failures, instability = _evaluate_case_axes(
            case, policy
        )
        failing = any(a.verdict is AxisVerdict.FAIL for a in axes)
        if not failing:
            attribution = (
                StageAttribution.NEITHER
                if all(a.verdict is AxisVerdict.PASS for a in axes)
                else StageAttribution.UNMEASURED
            )
            route = Route.NONE
        elif case.case_id in pairs:
            attribution = _attribute(pairs[case.case_id], policy)
            route = route_failure(
                attribution,
                coverage_failed=axes[0].verdict is AxisVerdict.FAIL,
                fast_changing_slice=slice_frequency.get(case.slice_id)
                is UpdateFrequency.FAST,
                freshness_known=case.slice_id in slice_frequency,
            )
        else:
            attribution = StageAttribution.UNMEASURED
            route = route_failure(
                attribution,
                coverage_failed=axes[0].verdict is AxisVerdict.FAIL,
                fast_changing_slice=slice_frequency.get(case.slice_id)
                is UpdateFrequency.FAST,
                freshness_known=case.slice_id in slice_frequency,
            )
        results.append(
            CaseResult(
                case_id=case.case_id,
                slice_id=case.slice_id,
                axes=axes,
                attribution=attribution,
                route=route,
                rank_instability=instability,
                missing_required=missing,
                unsupported_claims=unsupported,
                citation_failures=citation_failures,
            )
        )

    baseline_by_id = {c.case_id: c for c in suite.baseline_cases}
    slice_ids = sorted({c.slice_id for c in suite.cases})
    slices: list[SliceResult] = []
    for slice_id in slice_ids:
        # Regression compares the matched population only: cases with a
        # recorded baseline, on both sides. Adding or dropping cases
        # must not fabricate or dilute a regression.
        matched = [
            c for c in results
            if c.slice_id == slice_id and c.case_id in baseline_by_id
        ]
        coverages = [
            c.axis(GroundednessAxis.COVERAGE).value
            for c in matched
            if c.axis(GroundednessAxis.COVERAGE).value is not None
        ]
        if baseline_by_id and matched:
            mean_coverage = sum(coverages) / len(coverages) if coverages else None
        else:
            all_coverages = [
                c.axis(GroundednessAxis.COVERAGE).value
                for c in results
                if c.slice_id == slice_id
                and c.axis(GroundednessAxis.COVERAGE).value is not None
            ]
            mean_coverage = (
                sum(all_coverages) / len(all_coverages) if all_coverages else None
            )
        baseline_coverages: list[float] = []
        for case in suite.cases:
            if case.slice_id != slice_id or case.case_id not in baseline_by_id:
                continue
            axes, *_ = _evaluate_case_axes(baseline_by_id[case.case_id], policy)
            if axes[0].value is not None:
                baseline_coverages.append(axes[0].value)
        baseline_mean = (
            sum(baseline_coverages) / len(baseline_coverages)
            if baseline_coverages
            else None
        )
        regression = (
            mean_coverage is not None
            and baseline_mean is not None
            and mean_coverage < baseline_mean
        )
        frequency = slice_frequency.get(slice_id)
        if regression and frequency is UpdateFrequency.FAST:
            slice_route = Route.RETRIEVAL_DEBUG
        elif regression and frequency is None:
            slice_route = Route.INVESTIGATE
        else:
            slice_route = Route.NONE
        slices.append(
            SliceResult(
                slice_id=slice_id,
                update_frequency=frequency,
                mean_coverage=mean_coverage,
                baseline_mean_coverage=baseline_mean,
                coverage_regression=regression,
                route=slice_route,
                matched_cases=len(matched),
            )
        )

    expected = dict(suite.expected_attribution)
    if expected:
        by_id = {c.case_id: c for c in results}
        for case_id, want in expected.items():
            if want is StageAttribution.UNMEASURED:
                raise ValueError(
                    "expected_attribution labels must be injected faults, "
                    "never 'unmeasured'"
                )
            if by_id[case_id].verdict is not AxisVerdict.FAIL:
                raise ValueError(
                    f"expected_attribution label on non-failing case {case_id!r}: "
                    "attribution credit requires a failing case"
                )
            if case_id not in pairs:
                raise ValueError(
                    f"expected_attribution label on unpaired case {case_id!r}: "
                    "attribution credit requires a hold-fixed pair"
                )
        matches = sum(
            1 for case_id, want in expected.items()
            if by_id[case_id].attribution is want
        )
        accuracy: float | None = matches / len(expected)
    else:
        accuracy = None

    if accuracy is None:
        gate_verdict = AxisVerdict.UNMEASURED
    elif accuracy >= policy.min_attribution_accuracy:
        gate_verdict = AxisVerdict.PASS
    else:
        gate_verdict = AxisVerdict.FAIL
    return GroundednessReport(
        name=suite.name,
        cases=tuple(results),
        slices=tuple(slices),
        attribution_accuracy=accuracy,
        labeled_cases=len(expected),
        attribution_gate_verdict=gate_verdict,
    )



# --- strict JSON loading -------------------------------------------------
# Unknown keys are refused, bools are not numbers, and every field is
# type-checked before it reaches a dataclass. Recorded input is data,
# not a place to smuggle a passing verdict.

def _obj(value: object, what: str) -> dict[str, object]:
    if not isinstance(value, dict):
        raise TypeError(f"{what} must be a JSON object")
    return value


def _arr(value: object, what: str) -> list[object]:
    if not isinstance(value, list):
        raise TypeError(f"{what} must be a JSON array")
    return value


def _check_keys(obj: dict[str, object], allowed: set[str], what: str) -> None:
    unknown = set(obj) - allowed
    if unknown:
        raise ValueError(f"{what} has unknown key(s): {sorted(unknown)}")


def _str_tuple(value: object, what: str) -> tuple[str, ...]:
    items = _arr(value, what)
    if not all(isinstance(v, str) for v in items):
        raise TypeError(f"{what} must be an array of strings")
    return tuple(items)  # type: ignore[return-value]


def _claim_from_json(value: object) -> Claim:
    obj = _obj(value, "claim")
    _check_keys(obj, {"claim_id", "supporting_doc_ids", "cited_doc_ids"}, "claim")
    if "supporting_doc_ids" not in obj:
        raise ValueError("claim supporting_doc_ids is required ground truth")
    return Claim(
        claim_id=_require_text(obj.get("claim_id"), "claim_id"),
        supporting_doc_ids=_str_tuple(obj.get("supporting_doc_ids"), "supporting_doc_ids"),
        cited_doc_ids=_str_tuple(obj.get("cited_doc_ids", []), "cited_doc_ids"),
    )


def _case_from_json(value: object) -> GroundednessCase:
    obj = _obj(value, "case")
    _check_keys(
        obj,
        {"case_id", "slice_id", "prompt_id", "required_doc_ids",
         "retrieved_doc_ids", "claims", "repeated_retrievals"},
        "case",
    )
    repeated = tuple(
        _str_tuple(ranking, "repeated_retrievals entry")
        for ranking in _arr(obj.get("repeated_retrievals", []), "repeated_retrievals")
    )
    return GroundednessCase(
        case_id=_require_text(obj.get("case_id"), "case_id"),
        slice_id=_require_text(obj.get("slice_id"), "slice_id"),
        prompt_id=_require_text(obj.get("prompt_id"), "prompt_id"),
        required_doc_ids=_str_tuple(obj.get("required_doc_ids", []), "required_doc_ids"),
        retrieved_doc_ids=_str_tuple(obj.get("retrieved_doc_ids", []), "retrieved_doc_ids"),
        claims=tuple(_claim_from_json(c) for c in _arr(obj.get("claims", []), "claims")),
        repeated_retrievals=repeated,
    )


def groundedness_suite_from_json(text: str) -> GroundednessSuite:
    def no_duplicates(pairs: list[tuple[str, object]]) -> dict[str, object]:
        obj: dict[str, object] = {}
        for key, value in pairs:
            if key in obj:
                raise ValueError(f"duplicate JSON key: {key!r}")
            obj[key] = value
        return obj

    try:
        raw: object = json.loads(text, object_pairs_hook=no_duplicates)
    except json.JSONDecodeError as e:
        raise ValueError(f"invalid JSON: {e}") from None
    obj = _obj(raw, "suite")
    _check_keys(
        obj,
        {"name", "cases", "sources", "pairs", "baseline_cases",
         "expected_attribution", "policy"},
        "suite",
    )
    sources: list[SourceDoc] = []
    for entry in _arr(obj.get("sources", []), "sources"):
        source = _obj(entry, "source")
        _check_keys(source, {"doc_id", "slice_id", "update_frequency"}, "source")
        if "update_frequency" not in source:
            raise ValueError("source update_frequency is required (no permissive default)")
        frequency_raw = source.get("update_frequency")
        try:
            frequency = UpdateFrequency(frequency_raw)
        except ValueError:
            raise ValueError(
                f"update_frequency must be 'fast' or 'slow', got {frequency_raw!r}"
            ) from None
        sources.append(
            SourceDoc(
                doc_id=_require_text(source.get("doc_id"), "doc_id"),
                slice_id=_require_text(source.get("slice_id"), "slice_id"),
                update_frequency=frequency,
            )
        )
    pairs: list[HoldFixedPair] = []
    for entry in _arr(obj.get("pairs", []), "pairs"):
        pair = _obj(entry, "pair")
        _check_keys(pair, {"baseline", "prompt_varied", "context_varied"}, "pair")
        pairs.append(
            HoldFixedPair(
                baseline=_case_from_json(pair.get("baseline")),
                prompt_varied=_case_from_json(pair.get("prompt_varied")),
                context_varied=_case_from_json(pair.get("context_varied")),
            )
        )
    expected: list[tuple[str, StageAttribution]] = []
    expected_obj = _obj(obj.get("expected_attribution", {}), "expected_attribution")
    for case_id, label in expected_obj.items():
        try:
            expected.append((case_id, StageAttribution(label)))
        except ValueError:
            raise ValueError(
                f"expected_attribution[{case_id!r}] is not an attribution: {label!r}"
            ) from None
    policy_obj = _obj(obj.get("policy", {}), "policy")
    _check_keys(
        policy_obj,
        {"min_coverage", "min_faithfulness", "min_citation",
         "max_rank_instability", "critical_slices", "min_attribution_accuracy"},
        "policy",
    )
    defaults = GroundednessPolicy()
    policy = GroundednessPolicy(
        min_coverage=_require_unit(policy_obj.get("min_coverage", defaults.min_coverage), "min_coverage"),
        min_faithfulness=_require_unit(policy_obj.get("min_faithfulness", defaults.min_faithfulness), "min_faithfulness"),
        min_citation=_require_unit(policy_obj.get("min_citation", defaults.min_citation), "min_citation"),
        max_rank_instability=_require_unit(policy_obj.get("max_rank_instability", defaults.max_rank_instability), "max_rank_instability"),
        critical_slices=frozenset(_str_tuple(policy_obj.get("critical_slices", []), "critical_slices")),
        min_attribution_accuracy=_require_unit(policy_obj.get("min_attribution_accuracy", defaults.min_attribution_accuracy), "min_attribution_accuracy"),
    )
    return GroundednessSuite(
        name=_require_text(obj.get("name"), "name"),
        cases=tuple(_case_from_json(c) for c in _arr(obj.get("cases", []), "cases")),
        sources=tuple(sources),
        pairs=tuple(pairs),
        baseline_cases=tuple(
            _case_from_json(c) for c in _arr(obj.get("baseline_cases", []), "baseline_cases")
        ),
        expected_attribution=tuple(expected),
        policy=policy,
    )
